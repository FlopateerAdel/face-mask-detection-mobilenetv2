"""Baseline training: train the classifier head on a frozen MobileNetV2 backbone."""
from __future__ import annotations

import json
from pathlib import Path

from tensorflow.keras.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from src.data.loader import build_generators, download_dataset
from src.models.build import build_model
from src.utils.config import load_config, project_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def get_callbacks(checkpoint_path: Path) -> list[Callback]:
    """Standard callbacks: early stopping, best-checkpoint, LR reduction."""
    return [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(
            str(checkpoint_path), monitor="val_accuracy", save_best_only=True
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
    ]


def run_baseline() -> None:
    """Train the classifier head, save the model and its training history."""
    cfg = load_config()
    models_dir = project_path(cfg["paths"]["models"])
    reports_dir = project_path(cfg["paths"]["reports"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = project_path(cfg["paths"]["model_file"])

    data_dir = download_dataset()
    train_gen, val_gen = build_generators(data_dir)

    model = build_model(learning_rate=cfg["training"]["head_lr"])
    logger.info("Trainable params (frozen backbone): head only")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=cfg["training"]["head_epochs"],
        callbacks=get_callbacks(model_path),
    )

    model.save(model_path)
    logger.info("Saved baseline model to %s", model_path)

    (reports_dir / "history_baseline.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    best_val_acc = max(history.history["val_accuracy"])
    logger.info("Best baseline val_accuracy: %.4f", best_val_acc)


if __name__ == "__main__":
    run_baseline()
