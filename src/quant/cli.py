from __future__ import annotations

import argparse
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .config import load_settings
from .data import AlpacaDailyBarClient, fetch_many_daily_bars
from .features import (
    HORIZON_DAYS,
    LOOKBACK_DAYS,
    align_bars,
    build_prediction_features,
    build_prediction_sequence,
    build_sample,
)
from .model import load_model, predict_return, save_model, train_model
from .rnn_model import load_gru_model, predict_gru_return, save_gru_model, train_gru_model
from .universe import DEFAULT_UNIVERSE_PATH, load_universe

DEFAULT_RF_MODEL_PATH = Path("models/qqq_relative_rf.joblib")
DEFAULT_GRU_MODEL_PATH = Path("models/qqq_relative_gru.pt")
DEFAULT_CACHE_DIR = Path("data/cache")


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _training_fetch_start(start: date) -> date:
    return start - timedelta(days=260)


def _prediction_fetch_start(asof: date) -> date:
    return asof - timedelta(days=260)


def _choose_symbols(universe: list[str], count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    if count >= len(universe):
        return list(universe)
    return rng.sample(universe, count)


def _resolve_model_path(model_type: str, model_path: Path | None) -> Path:
    if model_path is not None:
        return model_path
    if model_type == "gru":
        return DEFAULT_GRU_MODEL_PATH
    return DEFAULT_RF_MODEL_PATH


def collect_training_samples(
    bars_by_symbol,
    qqq_bars,
    requested_samples: int,
    seed: int,
    start: date,
    lookback: int = LOOKBACK_DAYS,
    horizon: int = HORIZON_DAYS,
):
    rng = random.Random(seed)
    candidates = []
    for symbol, bars in bars_by_symbol.items():
        aligned = align_bars(bars, qqq_bars)
        positions = [
            idx
            for idx, timestamp in enumerate(aligned.index)
            if idx >= lookback - 1
            and idx + horizon < len(aligned)
            and timestamp.date() >= start
        ]
        for position in positions:
            candidates.append((symbol, position))

    rng.shuffle(candidates)
    samples = []
    for symbol, position in candidates:
        try:
            samples.append(
                build_sample(
                    symbol=symbol,
                    stock=bars_by_symbol[symbol],
                    qqq=qqq_bars,
                    end_position=position,
                    lookback=lookback,
                    horizon=horizon,
                )
            )
        except ValueError:
            continue
        if len(samples) >= requested_samples:
            break
    return samples


def train_command(args) -> None:
    model_path = _resolve_model_path(args.model_type, args.model_path)
    settings = load_settings()
    universe = load_universe(args.universe)
    symbols = _choose_symbols(universe, args.symbols, args.seed)

    client = AlpacaDailyBarClient(settings)
    fetch_start = _training_fetch_start(args.start)
    fetch_end = args.end
    print(f"Fetching QQQ from {fetch_start} to {fetch_end}...")
    qqq_bars = client.fetch_daily_bars("QQQ", fetch_start, fetch_end)

    print(f"Fetching {len(symbols)} Nasdaq symbols...")
    bars_by_symbol = fetch_many_daily_bars(
        client,
        symbols,
        fetch_start,
        fetch_end,
        cache_dir=args.cache_dir,
        continue_on_error=True,
    )
    samples = collect_training_samples(
        bars_by_symbol,
        qqq_bars,
        requested_samples=args.samples,
        seed=args.seed,
        start=args.start,
    )
    print(f"Built {len(samples)} valid training samples.")

    if args.model_type == "gru":
        model, report = train_gru_model(
            samples,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        save_gru_model(model, model_path)
    else:
        model, report = train_model(samples, seed=args.seed)
        save_model(model, model_path)

    print(f"Saved {args.model_type} model: {model_path}")
    print(
        "Validation: "
        f"MAE={report.mean_absolute_error:.4%}, "
        f"R2={report.r2:.3f}, "
        f"direction_accuracy={report.direction_accuracy:.2%}, "
        f"train={report.train_samples}, test={report.test_samples}"
    )


def predict_command(args) -> float:
    model_path = _resolve_model_path(args.model_type, args.model_path)
    settings = load_settings()
    client = AlpacaDailyBarClient(settings)
    fetch_start = _prediction_fetch_start(args.asof)

    print(f"Fetching recent bars for QQQ and {args.symbol.upper()}...")
    qqq_bars = client.fetch_daily_bars("QQQ", fetch_start, args.asof)
    stock_bars = client.fetch_daily_bars(args.symbol.upper(), fetch_start, args.asof)

    if args.model_type == "gru":
        sequence = build_prediction_sequence(stock_bars, qqq_bars)
        model = load_gru_model(model_path)
        predicted = predict_gru_return(model, sequence)
    else:
        features = build_prediction_features(stock_bars, qqq_bars)
        model = load_model(model_path)
        predicted = predict_return(model, features)

    direction = "UP" if predicted >= 0 else "DOWN"
    print(
        f"{args.symbol.upper()} predicted {HORIZON_DAYS}-trading-day return: "
        f"{predicted:.2%} ({direction}, model={args.model_type})"
    )
    return predicted


def train_and_predict_command(args) -> None:
    train_command(args)
    predict_command(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QQQ-relative Nasdaq return forecaster")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_training_options(command):
        command.add_argument("--model-type", choices=["rf", "gru"], default="rf")
        command.add_argument("--samples", type=int, default=300)
        command.add_argument("--symbols", type=int, default=30)
        command.add_argument("--start", type=_parse_date, default=date(2018, 1, 1))
        command.add_argument("--end", type=_parse_date, default=date.today())
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE_PATH)
        command.add_argument("--model-path", type=Path, default=None)
        command.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
        command.add_argument("--epochs", type=int, default=80)
        command.add_argument("--batch-size", type=int, default=32)

    train = subparsers.add_parser("train", help="Train a model from random windows")
    add_shared_training_options(train)
    train.set_defaults(func=train_command)

    predict = subparsers.add_parser("predict", help="Predict one stock")
    predict.add_argument("symbol")
    predict.add_argument("--model-type", choices=["rf", "gru"], default="rf")
    predict.add_argument("--asof", type=_parse_date, default=date.today())
    predict.add_argument("--model-path", type=Path, default=None)
    predict.set_defaults(func=predict_command)

    train_predict = subparsers.add_parser(
        "train-and-predict",
        help="Train, then immediately predict one stock",
    )
    train_predict.add_argument("symbol")
    add_shared_training_options(train_predict)
    train_predict.add_argument("--asof", type=_parse_date, default=date.today())
    train_predict.set_defaults(func=train_and_predict_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    np.random.seed(args.seed if hasattr(args, "seed") else 42)
    args.func(args)


if __name__ == "__main__":
    main()
