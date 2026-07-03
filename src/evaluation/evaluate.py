"""Model evaluation: metrics, confusion matrix, and training curves."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from src.data.loader import build_generators, download_dataset
from src.utils.config import load_config, project_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    """Save a labeled confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_training_curves(reports_dir: Path, out_path: Path) -> None:
    """Plot accuracy/loss curves, concatenating baseline and fine-tune history."""
    acc, val_acc, loss, val_loss = [], [], [], []
    for name in ("history_baseline.json", "history_finetune.json"):
        path = reports_dir / name
        if not path.exists():
            continue
        h = json.loads(path.read_text(encoding="utf-8"))
        acc += h["accuracy"]
        val_acc += h["val_accuracy"]
        loss += h["loss"]
        val_loss += h["val_loss"]

    if not acc:
        logger.warning("No history files found; skipping training curves.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(acc, label="train")
    axes[0].plot(val_acc, label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(loss, label="train")
    axes[1].plot(val_loss, label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def run_evaluation() -> None:
    """Evaluate the saved model on the validation set and persist all artifacts."""
    cfg = load_config()
    class_names = cfg["dataset"]["class_names"]
    figures_dir = project_path(cfg["paths"]["figures"])
    reports_dir = project_path(cfg["paths"]["reports"])
    model_path = project_path(cfg["paths"]["model_file"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    data_dir = download_dataset()
    _, val_gen = build_generators(data_dir)

    model = load_model(model_path)
    y_true = val_gen.classes
    y_prob = model.predict(val_gen, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    report = classification_report(y_true, y_pred, target_names=class_names)
    cm = confusion_matrix(y_true, y_pred)
    accuracy = float((y_pred == y_true).mean())

    (reports_dir / "classification_report.txt").write_text(
        f"Validation accuracy: {accuracy:.4f}\n\n{report}", encoding="utf-8"
    )
    plot_confusion_matrix(cm, class_names, figures_dir / "confusion_matrix.png")
    plot_training_curves(reports_dir, figures_dir / "training_curves.png")

    logger.info("Validation accuracy: %.4f", accuracy)
    print(report)


if __name__ == "__main__":
    run_evaluation()
