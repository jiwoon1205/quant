from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .features import Sample
from .model import TrainingReport


@dataclass(frozen=True)
class GruConfig:
    input_size: int
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0


def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:  # pragma: no cover - exercised in real setup
        raise RuntimeError("Install PyTorch with: pip install -r requirements.txt") from exc
    return torch, nn, DataLoader, TensorDataset


def _standardize_train_test(x_train: np.ndarray, x_test: np.ndarray):
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    scale = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return (x_train - mean) / scale, (x_test - mean) / scale, mean, scale


def _standardize_one(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x - mean) / scale


def _build_model(nn, config: GruConfig):
    class GruRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(
                input_size=config.input_size,
                hidden_size=config.hidden_size,
                num_layers=config.num_layers,
                dropout=config.dropout if config.num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.LayerNorm(config.hidden_size),
                nn.Linear(config.hidden_size, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )

        def forward(self, x):
            output, _ = self.gru(x)
            return self.head(output[:, -1, :]).squeeze(-1)

    return GruRegressor()


def train_gru_model(
    samples: list[Sample],
    seed: int,
    epochs: int = 80,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    patience: int = 12,
) -> tuple[dict, TrainingReport]:
    if len(samples) < 30:
        raise ValueError("At least 30 valid samples are recommended for GRU training")

    torch, nn, DataLoader, TensorDataset = _torch()
    torch.manual_seed(seed)
    x = np.stack([sample.sequence for sample in samples]).astype(np.float32)
    y = np.array([sample.y for sample in samples], dtype=np.float32)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=seed,
    )
    x_train, x_test, mean, scale = _standardize_train_test(x_train, x_test)

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    config = GruConfig(input_size=x.shape[-1])
    model = _build_model(nn, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()

    x_val = torch.tensor(x_test, dtype=torch.float32)
    y_val = torch.tensor(y_test, dtype=torch.float32)
    best_state = None
    best_loss = float("inf")
    stale_epochs = 0

    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(x_val), y_val).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        predictions = model(x_val).detach().cpu().numpy()

    report = TrainingReport(
        samples=len(samples),
        train_samples=len(x_train),
        test_samples=len(x_test),
        mean_absolute_error=float(mean_absolute_error(y_test, predictions)),
        r2=float(r2_score(y_test, predictions)),
        direction_accuracy=float(np.mean(np.sign(y_test) == np.sign(predictions))),
    )
    payload = {
        "model_type": "gru",
        "config": config.__dict__,
        "state_dict": model.state_dict(),
        "mean": mean.astype(np.float32),
        "scale": scale.astype(np.float32),
    }
    return payload, report


def save_gru_model(payload: dict, path: Path) -> None:
    torch, _, _, _ = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_gru_model(path: Path) -> dict:
    torch, _, _, _ = _torch()
    return torch.load(path, map_location="cpu", weights_only=False)


def predict_gru_return(payload: dict, sequence: np.ndarray) -> float:
    torch, nn, _, _ = _torch()
    config = GruConfig(**payload["config"])
    model = _build_model(nn, config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    x = _standardize_one(
        sequence.astype(np.float32),
        payload["mean"],
        payload["scale"],
    )
    with torch.no_grad():
        prediction = model(torch.tensor(x[None, :, :], dtype=torch.float32))
    return float(prediction.item())
