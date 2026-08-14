from __future__ import annotations

from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import AlpacaSettings


def _to_utc_datetime(value: date | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.combine(value, time.min, tzinfo=timezone.utc)


def _normalize_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    normalized = df.copy()
    if isinstance(normalized.index, pd.MultiIndex):
        normalized.index = normalized.index.get_level_values(-1)
    index = pd.to_datetime(normalized.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(None)
    normalized.index = index.normalize()
    normalized = normalized.sort_index()
    return normalized[~normalized.index.duplicated(keep="last")]


def _enum_value(enum_cls, requested: str):
    wanted = requested.replace("-", "_").upper()
    for item in enum_cls:
        if item.name.upper() == wanted or str(item.value).replace("-", "_").upper() == wanted:
            return item
    valid = ", ".join(str(item.value) for item in enum_cls)
    raise ValueError(f"Unsupported value '{requested}'. Valid values: {valid}")


class AlpacaDailyBarClient:
    def __init__(self, settings: AlpacaSettings):
        try:
            from alpaca.data.enums import Adjustment, DataFeed
            from alpaca.data.historical import StockHistoricalDataClient
        except ImportError as exc:  # pragma: no cover - exercised in real setup
            raise RuntimeError("Install dependencies with: pip install -r requirements.txt") from exc

        self._adjustment = _enum_value(Adjustment, settings.adjustment)
        self._feed = _enum_value(DataFeed, settings.data_feed)
        self._client = StockHistoricalDataClient(settings.api_key, settings.secret_key)

    def fetch_daily_bars(
        self,
        symbol: str,
        start: date | datetime,
        end: date | datetime,
    ) -> pd.DataFrame:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=TimeFrame.Day,
            start=_to_utc_datetime(start),
            end=_to_utc_datetime(end),
            adjustment=self._adjustment,
            feed=self._feed,
            limit=10000,
        )
        bars = self._client.get_stock_bars(request).df
        if bars.empty:
            raise ValueError(f"No daily bars returned for {symbol}")
        return _normalize_daily_index(bars)


def load_cached_bars(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.set_index("timestamp").sort_index()


def save_cached_bars(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(names="timestamp").to_csv(path, index=False)


def required_columns(df: pd.DataFrame, symbol: str) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(df.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"{symbol} bars are missing columns: {missing_text}")


def fetch_many_daily_bars(
    client: AlpacaDailyBarClient,
    symbols: Iterable[str],
    start: date | datetime,
    end: date | datetime,
    cache_dir: Path | None = None,
    continue_on_error: bool = False,
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        ticker = symbol.upper()
        cache_path = None
        if cache_dir is not None:
            cache_path = cache_dir / f"{ticker}_{start}_{end}.csv"
            if cache_path.exists():
                frame = load_cached_bars(cache_path)
                required_columns(frame, ticker)
                frames[ticker] = frame
                continue

        try:
            frame = client.fetch_daily_bars(ticker, start, end)
        except Exception as exc:
            if continue_on_error:
                print(f"Skipping {ticker}: {exc}")
                continue
            raise
        required_columns(frame, ticker)
        frames[ticker] = frame
        if cache_path is not None:
            save_cached_bars(frame, cache_path)
    return frames
