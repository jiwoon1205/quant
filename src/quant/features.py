from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOOKBACK_DAYS = 126
HORIZON_DAYS = 5


@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    sequence: np.ndarray
    y: float
    symbol: str
    window_end: pd.Timestamp


def _clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    needed = ["open", "high", "low", "close", "volume"]
    cleaned = df.loc[:, needed].copy()
    index = pd.to_datetime(cleaned.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(None)
    cleaned.index = index.normalize()
    cleaned = cleaned.sort_index()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan).dropna()
    return cleaned[cleaned["close"] > 0]


def align_bars(stock: pd.DataFrame, qqq: pd.DataFrame) -> pd.DataFrame:
    stock_clean = _clean_bars(stock).add_prefix("stock_")
    qqq_clean = _clean_bars(qqq).add_prefix("qqq_")
    aligned = stock_clean.join(qqq_clean, how="inner")
    return aligned.replace([np.inf, -np.inf], np.nan).dropna()


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if float(left.std(ddof=0)) == 0.0 or float(right.std(ddof=0)) == 0.0:
        return 0.0
    return float(left.corr(right))


def feature_names(lookback: int = LOOKBACK_DAYS) -> list[str]:
    names: list[str] = []
    for prefix in ("stock", "qqq"):
        names.extend(f"{prefix}_close_path_{i}" for i in range(lookback))
        names.extend(f"{prefix}_return_path_{i}" for i in range(lookback))
        names.extend(f"{prefix}_volume_path_{i}" for i in range(lookback))
        for window in (5, 10, 21, 63, 126):
            names.extend(
                [
                    f"{prefix}_return_{window}",
                    f"{prefix}_volatility_{window}",
                    f"{prefix}_range_mean_{window}",
                    f"{prefix}_volume_change_{window}",
                ]
            )
    for window in (5, 10, 21, 63, 126):
        names.append(f"relative_return_{window}")
    names.extend(["stock_vs_qqq_corr_21", "stock_vs_qqq_corr_63", "stock_beta_63"])
    return names


def make_feature_vector(window: pd.DataFrame, lookback: int = LOOKBACK_DAYS) -> np.ndarray:
    if len(window) < lookback:
        raise ValueError(f"Need at least {lookback} aligned daily bars, got {len(window)}")

    recent = window.tail(lookback)
    values: list[float] = []
    for prefix in ("stock", "qqq"):
        close = recent[f"{prefix}_close"].astype(float)
        volume = recent[f"{prefix}_volume"].astype(float)
        returns = close.pct_change().fillna(0.0)
        range_ratio = (
            (recent[f"{prefix}_high"].astype(float) - recent[f"{prefix}_low"].astype(float))
            / close
        )

        close_path = close / close.iloc[0] - 1.0
        volume_path = np.log1p(volume) - np.log1p(volume.iloc[0])
        values.extend(close_path.to_numpy(dtype=float))
        values.extend(returns.to_numpy(dtype=float))
        values.extend(volume_path.to_numpy(dtype=float))

        for days in (5, 10, 21, 63, 126):
            slice_returns = returns.tail(days)
            values.append(close.iloc[-1] / close.iloc[-days] - 1.0)
            values.append(float(slice_returns.std(ddof=0)))
            values.append(float(range_ratio.tail(days).mean()))
            values.append(float(np.log1p(volume.iloc[-1]) - np.log1p(volume.tail(days).mean())))

    stock_close = recent["stock_close"].astype(float)
    qqq_close = recent["qqq_close"].astype(float)
    stock_returns = stock_close.pct_change().fillna(0.0)
    qqq_returns = qqq_close.pct_change().fillna(0.0)
    for days in (5, 10, 21, 63, 126):
        stock_return = stock_close.iloc[-1] / stock_close.iloc[-days] - 1.0
        qqq_return = qqq_close.iloc[-1] / qqq_close.iloc[-days] - 1.0
        values.append(float(stock_return - qqq_return))

    values.append(_safe_corr(stock_returns.tail(21), qqq_returns.tail(21)))
    values.append(_safe_corr(stock_returns.tail(63), qqq_returns.tail(63)))
    qqq_var = float(qqq_returns.tail(63).var(ddof=0))
    if qqq_var == 0:
        beta = 0.0
    else:
        beta = float(stock_returns.tail(63).cov(qqq_returns.tail(63)) / qqq_var)
    values.append(beta)

    arr = np.array(values, dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def sequence_feature_names() -> list[str]:
    return [
        "stock_return",
        "stock_range",
        "stock_volume_change",
        "qqq_return",
        "qqq_range",
        "qqq_volume_change",
        "relative_return",
        "stock_close_vs_5d",
        "qqq_close_vs_5d",
    ]


def make_sequence_matrix(window: pd.DataFrame, lookback: int = LOOKBACK_DAYS) -> np.ndarray:
    if len(window) < lookback:
        raise ValueError(f"Need at least {lookback} aligned daily bars, got {len(window)}")

    recent = window.tail(lookback)
    values = {}
    for prefix in ("stock", "qqq"):
        close = recent[f"{prefix}_close"].astype(float)
        volume = recent[f"{prefix}_volume"].astype(float)
        values[f"{prefix}_return"] = close.pct_change().fillna(0.0)
        values[f"{prefix}_range"] = (
            (recent[f"{prefix}_high"].astype(float) - recent[f"{prefix}_low"].astype(float))
            / close
        )
        values[f"{prefix}_volume_change"] = np.log1p(volume).diff().fillna(0.0)
        values[f"{prefix}_close_vs_5d"] = close / close.shift(5) - 1.0

    values["relative_return"] = values["stock_return"] - values["qqq_return"]
    matrix = np.column_stack(
        [
            values[name].to_numpy(dtype=float)
            for name in sequence_feature_names()
        ]
    )
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def build_sample(
    symbol: str,
    stock: pd.DataFrame,
    qqq: pd.DataFrame,
    end_position: int,
    lookback: int = LOOKBACK_DAYS,
    horizon: int = HORIZON_DAYS,
) -> Sample:
    aligned = align_bars(stock, qqq)
    if end_position < lookback - 1:
        raise ValueError("end_position does not leave enough lookback history")
    if end_position + horizon >= len(aligned):
        raise ValueError("end_position does not leave enough future label history")

    window = aligned.iloc[end_position - lookback + 1 : end_position + 1]
    today_close = float(aligned["stock_close"].iloc[end_position])
    future_close = float(aligned["stock_close"].iloc[end_position + horizon])
    y = future_close / today_close - 1.0
    return Sample(
        x=make_feature_vector(window, lookback=lookback),
        sequence=make_sequence_matrix(window, lookback=lookback),
        y=y,
        symbol=symbol.upper(),
        window_end=pd.Timestamp(aligned.index[end_position]),
    )


def build_prediction_features(
    stock: pd.DataFrame,
    qqq: pd.DataFrame,
    lookback: int = LOOKBACK_DAYS,
) -> np.ndarray:
    aligned = align_bars(stock, qqq)
    return make_feature_vector(aligned.tail(lookback), lookback=lookback)


def build_prediction_sequence(
    stock: pd.DataFrame,
    qqq: pd.DataFrame,
    lookback: int = LOOKBACK_DAYS,
) -> np.ndarray:
    aligned = align_bars(stock, qqq)
    return make_sequence_matrix(aligned.tail(lookback), lookback=lookback)
