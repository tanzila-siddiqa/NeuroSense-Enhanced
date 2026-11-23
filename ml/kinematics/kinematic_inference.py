
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ML_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ML_DIR / "models" / "deep_comparison" / "CNN-LSTM.pt"
SCALER_PATH = ML_DIR / "models" / "deep_comparison" / "sequence_scaler.joblib"

DEVICE = torch.device("cpu")
SEQUENCE_LENGTH = 128


# --------------------------------------------------
# CNN-LSTM ARCHITECTURE
# Must match the trained model exactly.
# --------------------------------------------------

class CNNLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=9,
            out_channels=32,
            kernel_size=5,
            padding=2
        )

        self.bn = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=32,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.35)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):

        # (batch, 128, 9) -> (batch, 9, 128)
        x = x.transpose(1, 2)

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)

        # (batch, 32, 64) -> (batch, 64, 32)
        x = x.transpose(1, 2)

        x, _ = self.lstm(x)

        # Last time-step output
        x = x[:, -1, :]

        x = self.dropout(x)
        x = self.fc(x)

        return x


# --------------------------------------------------
# LOAD TRAINED MODEL AND SCALER
# --------------------------------------------------

_model = None
_scaler = None


def load_kinematic_model():

    global _model, _scaler

    if _model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"CNN-LSTM model not found: {MODEL_PATH}"
            )

        if not SCALER_PATH.exists():
            raise FileNotFoundError(
                f"Sequence scaler not found: {SCALER_PATH}"
            )

        model = CNNLSTM().to(DEVICE)

        state_dict = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.eval()

        _model = model
        _scaler = joblib.load(SCALER_PATH)

    return _model, _scaler


# --------------------------------------------------
# PREPARE TIMESTAMPED DRAWING TRAJECTORY
# --------------------------------------------------


def create_sequence(strokes):

    points = []

    for stroke in strokes:
        for point in stroke:
            try:
                x = float(point["x"])
                y = float(point["y"])
                t = float(point["t"])

                if np.isfinite([x, y, t]).all():
                    points.append([x, y, t])

            except (KeyError, TypeError, ValueError):
                continue

    if len(points) < 3:
        raise ValueError(
            "At least 3 valid trajectory points are required."
        )

    data = np.asarray(points, dtype=np.float64)

    x = data[:, 0]
    y = data[:, 1]
    timestamp_ms = data[:, 2]

    # Match training: keep strictly increasing timestamps.
    keep = []
    previous_time = -np.inf

    for i, timestamp in enumerate(timestamp_ms):
        if timestamp > previous_time:
            keep.append(i)
            previous_time = timestamp

    x = x[keep]
    y = y[keep]
    timestamp_ms = timestamp_ms[keep]

    if len(timestamp_ms) < 3:
        raise ValueError(
            "Not enough points with increasing timestamps."
        )

    # Convert milliseconds to seconds.
    time_seconds = (
        timestamp_ms - timestamp_ms[0]
    ) / 1000.0

    duration_seconds = float(time_seconds[-1])

    if duration_seconds <= 0:
        raise ValueError("Drawing duration must be positive.")

    # Normalize coordinates exactly as in training.
    center_x = (np.max(x) + np.min(x)) / 2.0
    center_y = (np.max(y) + np.min(y)) / 2.0

    diagonal = np.sqrt(
        (np.max(x) - np.min(x)) ** 2
        + (np.max(y) - np.min(y)) ** 2
    )

    if diagonal <= 1e-8:
        diagonal = 1.0

    x_norm = (x - center_x) / diagonal
    y_norm = (y - center_y) / diagonal

    # Resample coordinates BEFORE calculating derivatives.
    target_time = np.linspace(
        0.0,
        duration_seconds,
        SEQUENCE_LENGTH
    )

    x_uniform = np.interp(
        target_time,
        time_seconds,
        x_norm
    )

    y_uniform = np.interp(
        target_time,
        time_seconds,
        y_norm
    )

    dt = target_time[1] - target_time[0]

    if dt <= 0:
        raise ValueError(
            "Invalid resampled time interval."
        )

    # Calculate derivatives on the uniform time grid.
    vx = np.gradient(x_uniform, dt)
    vy = np.gradient(y_uniform, dt)

    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)

    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)

    # Duration channel.
    duration_channel = np.full(
        SEQUENCE_LENGTH,
        np.log1p(duration_seconds),
        dtype=np.float64
    )

    # Preserve the exact nine-channel training order.
    sequence = np.column_stack([
        x_uniform,
        y_uniform,
        vx,
        vy,
        ax,
        ay,
        jx,
        jy,
        duration_channel,
    ])

    sequence = np.nan_to_num(
        sequence,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return sequence.astype(np.float32)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_kinematic(strokes):

    model, scaler = load_kinematic_model()

    sequence = create_sequence(strokes)

    # Apply the same training scaler.
    scaled = scaler.transform(sequence)

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        logits = model(tensor)

        probability = torch.sigmoid(logits).item()

    prediction = "PD" if probability >= 0.5 else "HC"

    return {
        "model": "CNN-LSTM",
        "prediction": prediction,
        "probability": round(float(probability), 6),
        "sequence_length": SEQUENCE_LENGTH
    }
