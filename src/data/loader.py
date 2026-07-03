"""Dataset download and image data generators.

The labeled training data is the public Kaggle dataset
``omkargurav/face-mask-dataset`` (two folders: ``with_mask`` / ``without_mask``).
It is downloaded and cached at runtime via ``kagglehub`` so the repository stays
lightweight and reproducible.
"""
from __future__ import annotations

import os
from pathlib import Path

import kagglehub
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import DirectoryIterator, ImageDataGenerator

from src.utils.config import load_config
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def download_dataset() -> Path:
    """Download (or reuse the cache of) the Kaggle face-mask dataset.

    Returns:
        Path to the directory that directly contains the ``with_mask`` and
        ``without_mask`` class folders.

    Raises:
        FileNotFoundError: If the class folders cannot be located.
    """
    cfg = load_config()
    root = kagglehub.dataset_download(cfg["dataset"]["kaggle_id"])
    logger.info("Dataset cached at: %s", root)
    return _find_class_dir(Path(root), cfg["dataset"]["class_names"])


def _find_class_dir(root: Path, class_names: list[str]) -> Path:
    """Walk ``root`` to find the folder holding the expected class subfolders."""
    for dirpath, dirnames, _ in os.walk(root):
        if all(name in dirnames for name in class_names):
            return Path(dirpath)
    raise FileNotFoundError(
        f"Could not locate class folders {class_names} under {root}"
    )


def build_generators(
    data_dir: Path,
) -> tuple[DirectoryIterator, DirectoryIterator]:
    """Create augmented training and clean validation generators.

    Uses MobileNetV2's ``preprocess_input`` so pixel scaling matches the
    pretrained backbone. The same preprocessing must be applied at inference.

    Args:
        data_dir: Directory containing the class subfolders.

    Returns:
        A ``(train_generator, val_generator)`` tuple. Both use binary labels;
        the validation generator is not shuffled so predictions align with
        ``val_generator.classes``.
    """
    cfg = load_config()
    img_size = (cfg["image"]["height"], cfg["image"]["width"])
    batch_size = cfg["training"]["batch_size"]
    val_split = cfg["training"]["val_split"]
    seed = cfg["training"]["seed"]

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        validation_split=val_split,
    )
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=val_split,
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
        classes=cfg["dataset"]["class_names"],
        subset="training",
        seed=seed,
        shuffle=True,
    )
    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
        classes=cfg["dataset"]["class_names"],
        subset="validation",
        seed=seed,
        shuffle=False,
    )
    logger.info("Class indices: %s", train_gen.class_indices)
    return train_gen, val_gen
