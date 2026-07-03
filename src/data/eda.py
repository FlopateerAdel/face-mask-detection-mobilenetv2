"""Exploratory data analysis for the face-mask dataset.

Generates a class-distribution chart, a sample image grid, and image-size
statistics, saving figures to ``outputs/figures`` and a text summary to
``outputs/reports``.
"""
from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for script use
import matplotlib.pyplot as plt
from PIL import Image

from src.data.loader import download_dataset
from src.utils.config import load_config, project_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)
_SAMPLE_LIMIT = 200  # images per class sampled for size statistics


def _count_images(data_dir: Path, class_names: list[str]) -> dict[str, list[Path]]:
    """Map each class name to its list of image file paths."""
    return {
        name: sorted((data_dir / name).glob("*"))
        for name in class_names
    }


def plot_class_distribution(counts: dict[str, int], out_path: Path) -> None:
    """Save a bar chart of image counts per class."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.keys(), counts.values(), color=["#2a9d8f", "#e76f51"])
    ax.set_title("Class Distribution")
    ax.set_ylabel("Number of images")
    for i, v in enumerate(counts.values()):
        ax.text(i, v, str(v), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_sample_grid(
    images_by_class: dict[str, list[Path]], out_path: Path, per_class: int = 4
) -> None:
    """Save a grid of random sample images for each class."""
    classes = list(images_by_class)
    fig, axes = plt.subplots(len(classes), per_class, figsize=(3 * per_class, 3 * len(classes)))
    for r, cls in enumerate(classes):
        picks = random.sample(images_by_class[cls], min(per_class, len(images_by_class[cls])))
        for c in range(per_class):
            ax = axes[r][c] if len(classes) > 1 else axes[c]
            ax.axis("off")
            if c < len(picks):
                ax.imshow(Image.open(picks[c]).convert("RGB"))
                if c == 0:
                    ax.set_title(cls, loc="left")
    fig.suptitle("Sample Images")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def image_size_summary(images_by_class: dict[str, list[Path]]) -> list[str]:
    """Compute simple width/height statistics from a sample of images."""
    widths, heights = [], []
    for paths in images_by_class.values():
        for p in random.sample(paths, min(_SAMPLE_LIMIT, len(paths))):
            with Image.open(p) as im:
                widths.append(im.width)
                heights.append(im.height)
    return [
        f"Sampled images for size stats: {len(widths)}",
        f"Width  - min {min(widths)}, max {max(widths)}, mean {sum(widths) // len(widths)}",
        f"Height - min {min(heights)}, max {max(heights)}, mean {sum(heights) // len(heights)}",
    ]


def run_eda() -> None:
    """Run the full EDA pipeline and persist outputs."""
    cfg = load_config()
    class_names = cfg["dataset"]["class_names"]
    figures_dir = project_path(cfg["paths"]["figures"])
    reports_dir = project_path(cfg["paths"]["reports"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    data_dir = download_dataset()
    images_by_class = _count_images(data_dir, class_names)
    counts = {name: len(paths) for name, paths in images_by_class.items()}

    plot_class_distribution(counts, figures_dir / "class_distribution.png")
    plot_sample_grid(images_by_class, figures_dir / "sample_images.png")

    lines = [
        "Face Mask Dataset - EDA Summary",
        "=" * 40,
        f"Data directory: {data_dir}",
        f"Total images: {sum(counts.values())}",
        *[f"  {name}: {n}" for name, n in counts.items()],
        "",
        *image_size_summary(images_by_class),
    ]
    summary = "\n".join(lines)
    (reports_dir / "eda_summary.txt").write_text(summary, encoding="utf-8")
    logger.info("Saved EDA summary")
    print(summary)


if __name__ == "__main__":
    run_eda()
