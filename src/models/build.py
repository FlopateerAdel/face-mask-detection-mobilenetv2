"""MobileNetV2 transfer-learning model factory."""
from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

from src.utils.config import load_config


def build_model(learning_rate: float) -> Model:
    """Build a MobileNetV2 transfer-learning model for binary classification.

    The pretrained ImageNet backbone is frozen; a small classification head is
    added on top. Compiled with Adam and binary cross-entropy.

    Args:
        learning_rate: Optimizer learning rate for the compiled model.

    Returns:
        A compiled, ready-to-train Keras ``Model``.
    """
    cfg = load_config()
    input_shape = (
        cfg["image"]["height"],
        cfg["image"]["width"],
        cfg["image"]["channels"],
    )

    base_model = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    base_model.trainable = False  # freeze backbone for the baseline stage

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base_model.input, outputs=output, name="mobilenetv2_face_mask")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
