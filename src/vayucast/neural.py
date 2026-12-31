"""Small CPU sequence models. These are kept only if they beat LightGBM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from vayucast.modeling import decode_prediction, encode_target

SEQUENCE_FEATURES = ["pm25_filled", "temperature_2m", "wind_u", "wind_v"]


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(inputs)
        return self.head(output[:, -1, :]).squeeze(-1)


class TCNRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=3, padding=1, dilation=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = self.net(inputs.transpose(1, 2))
        return self.head(encoded[:, :, -1]).squeeze(-1)


def build_sequences(
    cleaned: pd.DataFrame,
    weather: pd.DataFrame,
    rows: pd.DataFrame,
    sequence_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build past-only sequences ending at each origin hour."""
    history = cleaned.merge(weather, on=["station_id", "timestamp_ist"], how="left")
    history = history.sort_values(["station_id", "timestamp_ist"])
    sequences = np.zeros((len(rows), sequence_hours, len(SEQUENCE_FEATURES)), dtype=np.float32)
    keep = np.zeros(len(rows), dtype=bool)
    grouped = {station_id: group.reset_index(drop=True) for station_id, group in history.groupby("station_id", sort=False)}
    lookups = {}
    values_by_station = {}
    for station_id, group in grouped.items():
        values_by_station[station_id] = group[SEQUENCE_FEATURES].to_numpy(dtype=float)
        lookups[station_id] = {stamp: index for index, stamp in enumerate(pd.DatetimeIndex(group["timestamp_ist"]))}
    for offset, (station_id, origin) in enumerate(zip(rows["station_id"], rows["origin_ist"])):
        position = lookups.get(station_id, {}).get(origin)
        if position is None or position + 1 < sequence_hours:
            continue
        window = values_by_station[station_id][position - sequence_hours + 1 : position + 1]
        sequences[offset] = np.nan_to_num(window, nan=0.0)
        keep[offset] = True
    return sequences, keep


def fit_neural(
    sequences: np.ndarray,
    targets: np.ndarray,
    kind: str,
    hidden: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> nn.Module:
    torch.manual_seed(seed)
    model = LSTMRegressor(sequences.shape[-1], hidden) if kind == "lstm" else TCNRegressor(sequences.shape[-1], hidden)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(sequences), torch.from_numpy(targets.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def predict_neural(model: nn.Module, sequences: np.ndarray, frame: pd.DataFrame, mode: str) -> np.ndarray:
    with torch.no_grad():
        raw = model(torch.from_numpy(sequences)).numpy()
    return decode_prediction(frame, raw, mode)
