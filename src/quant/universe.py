from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_UNIVERSE_PATH = Path("config/nasdaq100.csv")


def load_universe(path: Path = DEFAULT_UNIVERSE_PATH) -> list[str]:
    df = pd.read_csv(path)
    if "symbol" not in df.columns:
        raise ValueError(f"{path} must contain a 'symbol' column")
    symbols = (
        df["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
        .loc[lambda values: values.ne("")]
        .drop_duplicates()
        .tolist()
    )
    if not symbols:
        raise ValueError(f"No symbols found in {path}")
    return symbols
