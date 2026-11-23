
from pathlib import Path
import json

import joblib
import numpy as np
import torch

from .spiral_model_inference import (
    create_sequence,
    KinematicModel,
    SUPPORTED_ARCHITECTURES,
    SEQUENCE_LENGTH,
    INPUT_CHANNELS,
)
from .drawing_task_fusion import select_dynamic_weights
from .weight_comparison import compare_task_weights


ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = ROOT / "ml/models/three_task_deep_comparison/circle"

SCALER_PATH = MODEL_DIR / "sequence_scaler.joblib"
SELECTED_MODEL_PATH = MODEL_DIR / "selected_model.json"


def load_circle_models():

    for path in (SCALER_PATH, SELECTED_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required Circle file not found: {path}")

    with open(SELECTED_MODEL_PATH, "r", encoding="utf-8") as file:
        selected_info = json.load(file)

    architecture = selected_info.get("selected_architecture")

    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Invalid selected Circle architecture: {architecture}")

    checkpoint_name = f"{architecture.replace('-', '_')}_best.pt"
    config_name = f"{architecture.replace('-', '_')}_config.json"

    checkpoint_path = MODEL_DIR / checkpoint_name
    config_path = MODEL_DIR / config_name

    for path in (checkpoint_path, config_path):
        if not path.exists():
            raise FileNotFoundError(f"Required Circle model file not found: {path}")

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    if config.get("task") != "circle":
        raise ValueError("Selected model configuration is not for Circle.")

    if config.get("architecture") != architecture:
        raise ValueError("Circle selected architecture does not match configuration.")

    if (
        config.get("input_channels") != INPUT_CHANNELS
        or config.get("sequence_length") != SEQUENCE_LENGTH
    ):
        raise ValueError("Unexpected Circle sequence configuration.")

    model = KinematicModel(
        architecture=architecture,
        input_channels=config["input_channels"],
        hidden_size=config["hidden_size"],
        dropout=config["dropout"],
    )

    try:
        state_dict = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=True
        )
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=DEVICE)

    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()

    scaler = joblib.load(SCALER_PATH)

    print("\n[CIRCLE FUSION] Kinematic model loaded successfully.", flush=True)
    print("Selected architecture:", architecture, flush=True)
    print("Checkpoint:", checkpoint_path.name, flush=True)

    return model, scaler


def predict_circle(image, strokes, p_static, loaded_models):

    model, scaler = loaded_models

    sequence = np.asarray(create_sequence(strokes), dtype=np.float32)

    if sequence.shape != (SEQUENCE_LENGTH, INPUT_CHANNELS):
        raise ValueError(f"Unexpected Circle sequence shape: {sequence.shape}")

    if not np.all(np.isfinite(sequence)):
        raise ValueError("Circle sequence contains NaN or infinite values.")

    scaled_sequence = np.asarray(
        scaler.transform(sequence), dtype=np.float32
    )

    if not np.all(np.isfinite(scaled_sequence)):
        raise ValueError("Circle scaled sequence contains NaN or infinite values.")

    tensor = torch.tensor(
        scaled_sequence, dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(tensor)
        p_kinematic = float(torch.sigmoid(logits).item())

    fusion = select_dynamic_weights(p_kinematic, float(p_static))

    probability = fusion["fused_probability"]
    inconclusive = fusion["inconclusive"]

    prediction = (
        "inconclusive"
        if inconclusive
        else ("parkinson" if probability >= 0.5 else "healthy")
    )

    print("\n========== CIRCLE KINEMATIC DIAGNOSTIC ==========", flush=True)
    print("Raw kinematic logit:", float(logits.item()), flush=True)
    print("Kinematic probability:", p_kinematic, flush=True)
    print("Raw sequence shape:", sequence.shape, flush=True)
    print("Scaled min:", float(scaled_sequence.min()), flush=True)
    print("Scaled max:", float(scaled_sequence.max()), flush=True)
    print("Scaled mean:", float(scaled_sequence.mean()), flush=True)
    print("Scaled std:", float(scaled_sequence.std()), flush=True)
    print("=================================================\n", flush=True)

    return {
        "p_static": float(p_static),
        "p_kinematic": p_kinematic,
        "probability": probability,
        "prediction": prediction,
        "confidence": max(probability, 1.0 - probability),
        "weight_comparison": compare_task_weights(
            p_kinematic, float(p_static)
        ),
        "selected_kinematic_weight": fusion["kinematic_weight"],
        "selected_static_weight": fusion["static_weight"],
        "kinematic_confidence": fusion["kinematic_confidence"],
        "static_confidence": fusion["static_confidence"],
        "fusion_method": fusion["weight_selection_method"],
        "status": fusion["status"],
        "model_disagreement": fusion["model_disagreement"],
        "inconclusive": inconclusive,
    }
