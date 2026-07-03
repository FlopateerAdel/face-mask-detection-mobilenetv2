"""Shared single-image inference.

Imported by both the Streamlit app and evaluation code so that image
preprocessing is identical everywhere (this is the usual cause of
"works in the notebook, wrong in the app" bugs).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model, load_model

from src.utils.config import load_config, project_path


@dataclass
class Prediction:
    """Result of a single-image classification."""

    label: str
    confidence: float  # probability of the predicted label, in [0, 1]


@lru_cache(maxsize=1)
def load_classifier() -> Model:
    """Load and cache the trained model from the configured path."""
    model_path = project_path(load_config()["paths"]["model_file"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train the model first."
        )
    return load_model(model_path)


def preprocess(image: Image.Image) -> np.ndarray:
    """Resize, RGB-convert, and scale a PIL image into a model-ready batch."""
    cfg = load_config()
    size = (cfg["image"]["width"], cfg["image"]["height"])
    img = image.convert("RGB").resize(size)
    array = np.asarray(img, dtype="float32")
    array = preprocess_input(array)
    return np.expand_dims(array, axis=0)


def predict(image: Image.Image) -> Prediction:
    """Classify a PIL image as ``with_mask`` or ``without_mask``.

    The model has a single sigmoid output giving P(class index 1). Class order
    comes from config (index 0 = with_mask, index 1 = without_mask).

    Args:
        image: Input image.

    Returns:
        A :class:`Prediction` with the label and its confidence.
    """
    cfg = load_config()
    class_names = cfg["dataset"]["class_names"]  # [with_mask, without_mask]

    model = load_classifier()
    prob_class1 = float(model.predict(preprocess(image), verbose=0).ravel()[0])

    if prob_class1 >= 0.5:
        return Prediction(label=class_names[1], confidence=prob_class1)
    return Prediction(label=class_names[0], confidence=1.0 - prob_class1)


def predict_path(path: str | Path) -> Prediction:
    """Convenience wrapper to classify an image file path."""
    with Image.open(path) as img:
        return predict(img)
