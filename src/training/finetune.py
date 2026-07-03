"""Fine-tuning: unfreeze the top MobileNetV2 layers and continue training."""
from __future__ import annotations

import json

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.data.loader import build_generators, download_dataset
from src.training.train import get_callbacks
from src.utils.config import load_config, project_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def run_finetune() -> None:
    """Load the baseline model, unfreeze top layers, and fine-tune at a low LR."""
    cfg = load_config()
    model_path = project_path(cfg["paths"]["model_file"])
    reports_dir = project_path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Baseline model not found at {model_path}. Run training first."
        )

    data_dir = download_dataset()
    train_gen, val_gen = build_generators(data_dir)

    model = load_model(model_path)
    unfreeze_from = cfg["training"]["finetune_from_layer"]
    for layer in model.layers[:unfreeze_from]:
        layer.trainable = False
    for layer in model.layers[unfreeze_from:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=cfg["training"]["finetune_lr"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    trainable = sum(1 for l in model.layers if l.trainable)
    logger.info("Fine-tuning: %d/%d layers trainable", trainable, len(model.layers))

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=cfg["training"]["finetune_epochs"],
        callbacks=get_callbacks(model_path),
    )

    model.save(model_path)
    logger.info("Saved fine-tuned model to %s", model_path)

    (reports_dir / "history_finetune.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    logger.info("Best fine-tuned val_accuracy: %.4f", max(history.history["val_accuracy"]))


if __name__ == "__main__":
    run_finetune()
