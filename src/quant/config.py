from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is declared for normal use
    load_dotenv = None


@dataclass(frozen=True)
class AlpacaSettings:
    api_key: str
    secret_key: str
    data_feed: str = "iex"
    adjustment: str = "all"


def load_settings() -> AlpacaSettings:
    if load_dotenv is not None:
        load_dotenv()

    api_key = os.getenv("APCA_API_KEY_ID", "").strip()
    secret_key = os.getenv("APCA_API_SECRET_KEY", "").strip()
    data_feed = os.getenv("ALPACA_DATA_FEED", "iex").strip().lower()
    adjustment = os.getenv("ALPACA_ADJUSTMENT", "all").strip().lower()

    missing = []
    if not api_key:
        missing.append("APCA_API_KEY_ID")
    if not secret_key:
        missing.append("APCA_API_SECRET_KEY")
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(f"Missing Alpaca credential environment variables: {names}")

    return AlpacaSettings(
        api_key=api_key,
        secret_key=secret_key,
        data_feed=data_feed,
        adjustment=adjustment,
    )
