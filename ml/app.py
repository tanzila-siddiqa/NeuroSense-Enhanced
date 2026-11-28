
from __future__ import annotations

import asyncio
import gc
import os
from pathlib import Path

import joblib
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .callback import post_callback


# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_ROOT = Path(
    os.getenv(
        "DATASET_ROOT",
        str(BASE_DIR / "datasets"),
    )
)

if not DATASET_ROOT.is_absolute():
    DATASET_ROOT = (BASE_DIR.parent / DATASET_ROOT).resolve()

MODEL_DIR = Path(
    os.getenv(
        "MODEL_DIR",
        str(BASE_DIR / "models"),
    )
)

if not MODEL_DIR.is_absolute():
    MODEL_DIR = (BASE_DIR.parent / MODEL_DIR).resolve()

VOICE_MODEL_PATH = MODEL_DIR / "voice_model.joblib"

ALLOWED_VOICE_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
}


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="NeuroSense ML API",
    version="1.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8787",
        "http://localhost:8080",
        "http://localhost:8081",
        "http://localhost:5173",
        "https://neurosense1.vercel.app",
        "https://neurosense1-h4k7bcadr-tasmiya-a.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# MODEL CACHE
# ============================================================

_drawing_cache = {}

_voice_cache = None

_SPIRAL_MODELS = None

_CIRCLE_MODELS = None

_MEANDER_MODELS = None


# ============================================================
# DRAWING MODEL LOADER
# ============================================================

def _load_drawing(task: str):
    global _drawing_cache

    task = task.lower().strip()

    architecture_map = {
        "spiral": (
            "convnext_tiny",
            "drawing_spiral_convnext_tiny.pt",
        ),
        "circle": (
            "mobilenet_v2",
            "drawing_circle_mobilenet_v2.pt",
        ),
        "meander": (
            "vgg16",
            "drawing_meander_vgg16.pt",
        ),
    }

    if task not in architecture_map:
        raise ValueError(
            f"Invalid drawing task: {task}"
        )

    if task in _drawing_cache:
        return _drawing_cache[task]

    _drawing_cache.clear()
    gc.collect()

    architecture, checkpoint_name = architecture_map[task]

    model_path = MODEL_DIR / checkpoint_name

    if not model_path.exists():
        raise FileNotFoundError(
            f"Drawing model not found: {model_path}"
        )

    import torch
    import torch.nn as nn
    from torchvision import models

    print(
        f"[DRAWING] loading {task} model "
        f"({architecture})...",
        flush=True,
    )

    blob = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    if blob.get("architecture") != architecture:
        raise ValueError(
            f"Architecture mismatch in {checkpoint_name}"
        )

    if blob.get("task") != task:
        raise ValueError(
            f"Task mismatch in {checkpoint_name}"
        )

    classes = blob.get(
        "classes",
        ["healthy", "parkinson"],
    )

    if classes != ["healthy", "parkinson"]:
        raise ValueError(
            f"Unexpected class order in {checkpoint_name}: {classes}"
        )

    if architecture == "convnext_tiny":

        model = models.convnext_tiny(
            weights=None
        )

        model.classifier[2] = nn.Linear(
            model.classifier[2].in_features,
            len(classes),
        )

    elif architecture == "mobilenet_v2":

        model = models.mobilenet_v2(
            weights=None
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(classes),
        )

    elif architecture == "vgg16":

        model = models.vgg16(
            weights=None
        )

        model.classifier[6] = nn.Linear(
            model.classifier[6].in_features,
            len(classes),
        )

    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    state_dict = blob.get("state_dict")

    if state_dict is None:
        raise ValueError(
            f"state_dict missing from {checkpoint_name}"
        )

    model.load_state_dict(state_dict)
    model.eval()

    _drawing_cache[task] = (
        model,
        classes,
    )

    print(
        f"[DRAWING] {task} model loaded successfully",
        flush=True,
    )

    return (
        model,
        classes,
    )


# ============================================================
# SPIRAL FUSION MODEL LOADER
# ============================================================

def _get_spiral_models():
    global _SPIRAL_MODELS

    if _SPIRAL_MODELS is None:

        from .fusion.spiral_model_inference import (
            load_spiral_models,
        )

        print(
            "[SPIRAL FUSION] Loading image and kinematic models...",
            flush=True,
        )

        _SPIRAL_MODELS = load_spiral_models()

        print(
            "[SPIRAL FUSION] Models loaded successfully.",
            flush=True,
        )

    return _SPIRAL_MODELS


# ============================================================
# CIRCLE FUSION MODEL LOADER
# ============================================================

def _get_circle_models():
    global _CIRCLE_MODELS

    if _CIRCLE_MODELS is None:
        from .fusion.circle_model_inference import (
            load_circle_models,
        )

        print(
            "[CIRCLE FUSION] Loading kinematic model...",
            flush=True,
        )

        _CIRCLE_MODELS = load_circle_models()

    return _CIRCLE_MODELS


# ============================================================
# MEANDER FUSION MODEL LOADER
# ============================================================

def _get_meander_models():
    global _MEANDER_MODELS

    if _MEANDER_MODELS is None:
        from .fusion.meander_model_inference import (
            load_meander_models,
        )

        print(
            "[MEANDER FUSION] Loading kinematic model...",
            flush=True,
        )

        _MEANDER_MODELS = load_meander_models()

    return _MEANDER_MODELS


# ============================================================
# VOICE MODEL LOADER
# ============================================================

def _load_voice():
    global _voice_cache

    if _voice_cache is not None:
        return _voice_cache

    if not VOICE_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Voice model not found: "
            f"{VOICE_MODEL_PATH}"
        )

    print(
        "[VOICE] loading voice model..."
    )

    _voice_cache = joblib.load(
        VOICE_MODEL_PATH
    )

    print(
        "[VOICE] voice model loaded"
    )

    return _voice_cache


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():
    models = []

    if MODEL_DIR.exists():
        models = sorted(
            p.name
            for p in MODEL_DIR.iterdir()
            if p.is_file()
        )

    return {
        "ok": True,
        "dataset_root": str(DATASET_ROOT),
        "model_dir": str(MODEL_DIR),
        "models": models,
        "loaded_drawing_models": list(
            _drawing_cache.keys()
        ),
        "spiral_fusion_models_loaded": (
            _SPIRAL_MODELS is not None
        ),
        "voice_model_loaded": (
            _voice_cache is not None
        ),
    }


# ============================================================
# DRAWING PREDICTION
# ============================================================

@app.post("/predict/drawing")
async def predict_drawing(
    task: str,
    file: UploadFile = File(...),
    strokes: str | None = Form(None),
):
    task = task.lower().strip()

    if task not in {
        "spiral",
        "circle",
        "meander",
    }:
        raise HTTPException(
            status_code=400,
            detail="Invalid drawing task.",
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty drawing file.",
            )

        import io

        from PIL import Image
        import torch
        from torchvision import transforms

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # ----------------------------------------------------
        # SPIRAL: STATIC IMAGE + KINEMATIC FUSION
        # ----------------------------------------------------

        if task == "spiral":

            if not strokes:
                raise HTTPException(
                    status_code=400,
                    detail="Spiral trajectory data is required.",
                )

            import json

            try:
                stroke_data = json.loads(strokes)

            except json.JSONDecodeError:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid Spiral trajectory data.",
                )

            if not isinstance(stroke_data, list):
                raise HTTPException(
                    status_code=400,
                    detail="Spiral trajectory must be a list.",
                )

            from .fusion.spiral_model_inference import (
                predict_spiral,
            )

            loaded_models = _get_spiral_models()

            result = predict_spiral(
                image,
                stroke_data,
                loaded_models,
            )

            print(
                "[SPIRAL FUSION]",
                {
                    "static_probability": result["p_static"],
                    "kinematic_probability": result["p_kinematic"],
                    "kinematic_confidence": result["kinematic_confidence"],
                    "static_confidence": result["static_confidence"],
                    "selected_kinematic_weight": result["selected_kinematic_weight"],
                    "selected_static_weight": result["selected_static_weight"],
                    "fused_probability": result["probability"],
                    "model_disagreement": result["model_disagreement"],
                    "high_disagreement": result["high_disagreement"],
                    "inconclusive": result["inconclusive"],
                    "fusion_method": result["fusion_method"],
                },
                flush=True,
            )

            return {
                "ok": True,
                "task": "spiral",
                "prediction": result["prediction"],
                "label": result["prediction"],
                "probability": result["probability"],
                "confidence": result["confidence"],
                "p_static": result["p_static"],
                "p_kinematic": result["p_kinematic"],
                "weight_comparison": result["weight_comparison"],
                "selected_kinematic_weight": result["selected_kinematic_weight"],
                "selected_static_weight": result["selected_static_weight"],
                "kinematic_confidence": result["kinematic_confidence"],
                "static_confidence": result["static_confidence"],
                "fusion_method": result["fusion_method"],

                # Model disagreement information
                "model_disagreement": result["model_disagreement"],
                "high_disagreement": result["high_disagreement"],
                "inconclusive": result["inconclusive"],
                "status": result["status"],

                "is_demo": False,
                "disclaimer": (
                    "AI screening estimate only — "
                    "not a medical diagnosis."
                ),
            }

        # ----------------------------------------------------
        # CIRCLE AND MEANDER: IMAGE + KINEMATIC FUSION
        # ----------------------------------------------------

        if not strokes:
            raise HTTPException(
                status_code=400,
                detail=f"{task.capitalize()} trajectory data is required.",
            )

        import json

        try:
            stroke_data = json.loads(strokes)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid {task.capitalize()} trajectory data.",
            )

        if not isinstance(stroke_data, list):
            raise HTTPException(
                status_code=400,
                detail="Trajectory data must be a list.",
            )

        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        tensor = transform(image).unsqueeze(0)

        model, classes = _load_drawing(task)

        with torch.inference_mode():
            output = model(tensor)

            if isinstance(output, tuple):
                output = output[0]

            probabilities = torch.softmax(output, dim=1)[0]

            p_static = float(probabilities[1].item())

        if task == "circle":
            from .fusion.circle_model_inference import predict_circle

            loaded_models = _get_circle_models()

            result = predict_circle(
                image,
                stroke_data,
                p_static,
                loaded_models,
            )

        else:
            from .fusion.meander_model_inference import predict_meander

            loaded_models = _get_meander_models()

            result = predict_meander(
                image,
                stroke_data,
                p_static,
                loaded_models,
            )

        print(
            f"[{task.upper()} FUSION] "
            f"prediction={result['prediction']} "
            f"probability={result['probability']:.4f}",
            flush=True,
        )

        return {
            "ok": True,
            "task": task,
            "prediction": result["prediction"],
            "label": result["prediction"],
            "probability": result["probability"],
            "confidence": result["confidence"],
            "p_static": result["p_static"],
            "p_kinematic": result["p_kinematic"],
            "weight_comparison": result["weight_comparison"],
            "selected_kinematic_weight": (
                result["selected_kinematic_weight"]
            ),
            "selected_static_weight": (
                result["selected_static_weight"]
            ),
            "kinematic_confidence": (
                result["kinematic_confidence"]
            ),
            "static_confidence": (
                result["static_confidence"]
            ),
            "fusion_method": result["fusion_method"],
            "is_demo": False,
            "disclaimer": (
                "AI screening estimate only — "
                "not a medical diagnosis."
            ),
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"[DRAWING] error: {exc}",
            flush=True,
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ============================================================
# OPTIMIZED VOICE PREDICTION
# ============================================================

@app.post("/predict/voice")
async def predict_voice(
    file: UploadFile = File(...),
):
    """
    Optimized voice inference.

    The existing 78-feature representation
    and existing SVM model are preserved.
    """

    filename = file.filename or "voice.webm"

    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_VOICE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported voice format. "
                f"Allowed: {sorted(ALLOWED_VOICE_EXTENSIONS)}"
            ),
        )

    try:
        audio_bytes = await file.read()

        if not audio_bytes:
            raise HTTPException(
                status_code=400,
                detail="Voice recording is empty.",
            )

        print(
            f"[VOICE] received {filename} "
            f"({len(audio_bytes)} bytes)",
            flush=True,
        )

        from .voice_features import (
            extract_features_from_bytes,
        )

        print(
            "[VOICE DEBUG] Starting feature extraction...",
            flush=True,
        )

        feats = await asyncio.to_thread(
            extract_features_from_bytes,
            audio_bytes,
            suffix,
        )

        print(
            "[VOICE DEBUG] Feature extraction completed.",
            flush=True,
        )

        if feats is None:
            raise ValueError(
                "Feature extraction returned None."
            )

        feats = np.asarray(
            feats,
            dtype=np.float32,
        )

        if feats.ndim != 1:
            feats = feats.reshape(-1)

        if feats.shape[0] != 78:
            raise ValueError(
                "Voice feature mismatch: "
                "expected 78 features, "
                f"got {feats.shape[0]}"
            )

        print(
            f"[VOICE] extracted {feats.shape[0]} features",
            flush=True,
        )

        print(
            "[VOICE DEBUG] feature_stats=",
            {
                "min": float(np.min(feats)),
                "max": float(np.max(feats)),
                "mean": float(np.mean(feats)),
                "std": float(np.std(feats)),
            },
            flush=True,
        )

        print(
            "[VOICE DEBUG] Loading voice model...",
            flush=True,
        )

        loaded_model = _load_voice()

        print(
            "[VOICE DEBUG] Voice model loaded.",
            flush=True,
        )

        # Support both formats:
        # 1. A model bundle containing {"pipeline": model, ...}
        # 2. The raw estimator saved by train_voice.py
        if isinstance(loaded_model, dict):
            pipeline = loaded_model.get("pipeline")
            saved_classes = loaded_model.get(
                "classes",
                ["healthy", "parkinson"],
            )
        else:
            pipeline = loaded_model
            saved_classes = ["healthy", "parkinson"]

        if pipeline is None:
            raise ValueError(
                "Voice model pipeline is missing."
            )

        X = feats.reshape(1, -1)

        print(
            "[VOICE DEBUG] Starting voice prediction...",
            flush=True,
        )

        predicted_value = pipeline.predict(X)[0]

        print(
            "[VOICE DEBUG] Voice prediction completed.",
            flush=True,
        )

        # The training script uses:
        # healthy = 0, parkinson = 1.
        # Prefer the estimator's actual class labels.
        model_classes = list(
            getattr(pipeline, "classes_", saved_classes)
        )

        parkinson_index = None

        for index, class_value in enumerate(model_classes):
            class_text = str(class_value).strip().lower()

            if class_text in {"1", "parkinson", "parkinsons", "pd"}:
                parkinson_index = index
                break

        if parkinson_index is None:
            raise ValueError(
                "Unable to identify the Parkinson's class "
                f"in model classes: {model_classes}"
            )

        probability = None
        confidence = None

        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(X)[0]

            probability = float(
                probabilities[parkinson_index]
            )

            # Maximum calibrated class probability, returned
            # separately for confidence-based Stage 2 fusion.
            confidence = float(np.max(probabilities))

            print(
                "[VOICE DEBUG] probabilities=",
                probabilities.tolist(),
                flush=True,
            )
        else:
            # Fallback for a model without predict_proba.
            predicted_text = str(predicted_value).strip().lower()
            is_parkinson = predicted_text in {
                "1", "parkinson", "parkinsons", "pd"
            }
            probability = 1.0 if is_parkinson else 0.0
            confidence = 1.0

        prediction_text = str(predicted_value).strip().lower()
        if prediction_text in {"1", "parkinson", "parkinsons", "pd"}:
            prediction = "parkinson"
        else:
            prediction = "healthy"

        print(
            "[VOICE] prediction="
            f"{prediction} "
            f"probability={probability:.4f}",
            flush=True,
        )

        if probability < 0.70:
            screening_band = {
                "key": "lower",
                "label": "Lower screening score",
            }

        elif probability < 0.90:
            screening_band = {
                "key": "intermediate",
                "label": "Intermediate screening score",
            }

        else:
            screening_band = {
                "key": "higher",
                "label": "Higher screening score",
            }

        return {
            "ok": True,
            "modality": "voice",
            "prediction": prediction,
            "label": prediction,
            "probability": probability,
            "confidence": confidence,
            "screening_score": probability,
            "screening_band": screening_band,
            "feature_count": int(feats.shape[0]),
            "is_demo": False,
            "disclaimer": (
                "AI screening estimate only — "
                "not a medical diagnosis."
            ),
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"[VOICE] error: {exc}",
            flush=True,
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Unable to analyze the "
                f"voice recording: {exc}"
            ),
        )


# ============================================================
# TRAIN
# ============================================================

@app.post("/train")
async def train():
    """
    Training endpoint.

    Normal screening does NOT call /train.
    """

    try:
        from .train_voice import train

        result = await asyncio.to_thread(
            train,
            DATASET_ROOT,
            MODEL_DIR,
        )

        return {
            "ok": True,
            "result": result,
        }

    except Exception as exc:
        print(
            f"[TRAIN] error: {exc}",
            flush=True,
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )
