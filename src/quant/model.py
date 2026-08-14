from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import Sample


@dataclass(frozen=True)
class TrainingReport:
    samples: int
    train_samples: int
    test_samples: int
    mean_absolute_error: float
    r2: float
    direction_accuracy: float


def train_model(samples: list[Sample], seed: int) -> tuple[Pipeline, TrainingReport]:
    if len(samples) < 30:
        raise ValueError("At least 30 valid samples are recommended for training")

    x = np.vstack([sample.x for sample in samples])
    y = np.array([sample.y for sample in samples], dtype=float)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=seed,
    )
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=500,
                    min_samples_leaf=4,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = TrainingReport(
        samples=len(samples),
        train_samples=len(x_train),
        test_samples=len(x_test),
        mean_absolute_error=float(mean_absolute_error(y_test, predictions)),
        r2=float(r2_score(y_test, predictions)),
        direction_accuracy=float(np.mean(np.sign(y_test) == np.sign(predictions))),
    )
    return model, report


def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Pipeline:
    return joblib.load(path)


def predict_return(model: Pipeline, features: np.ndarray) -> float:
    return float(model.predict(features.reshape(1, -1))[0])
