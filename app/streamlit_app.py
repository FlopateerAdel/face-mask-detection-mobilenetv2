"""Streamlit app for face-mask detection.

UI only: all model logic lives in ``src.inference.predict``. Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.inference.predict import Prediction, load_classifier, predict

st.set_page_config(page_title="Face Mask Detector", page_icon="😷", layout="centered")

LABEL_DISPLAY = {"with_mask": "✅ With Mask", "without_mask": "❌ Without Mask"}


def render_header() -> None:
    """Render the title and short project description."""
    st.title("😷 Face Mask Detector")
    st.caption(
        "Transfer learning with MobileNetV2 (ImageNet) fine-tuned to classify "
        "a face image as *with mask* or *without mask*."
    )


def render_result(prediction: Prediction) -> None:
    """Display the predicted label and confidence."""
    display = LABEL_DISPLAY.get(prediction.label, prediction.label)
    st.subheader(display)
    st.metric("Confidence", f"{prediction.confidence * 100:.1f}%")
    st.progress(min(max(prediction.confidence, 0.0), 1.0))


def main() -> None:
    """App entry point."""
    render_header()

    with st.sidebar:
        st.header("About")
        st.write(
            "- **Model:** MobileNetV2 (transfer learning)\n"
            "- **Classes:** with_mask / without_mask\n"
            "- **Input:** a clear photo of a single face"
        )

    try:
        load_classifier()
    except FileNotFoundError:
        st.error(
            "Model file not found. Train the model first "
            "(`python -m src.training.train`)."
        )
        return

    uploaded = st.file_uploader(
        "Upload a face image", type=["jpg", "jpeg", "png"]
    )
    if uploaded is None:
        st.info("Upload a JPG or PNG image to get a prediction.")
        return

    try:
        image = Image.open(uploaded)
    except UnidentifiedImageError:
        st.error("Could not read that file as an image. Please try another one.")
        return

    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analyzing..."):
        try:
            prediction = predict(image)
        except Exception as exc:  # surface a friendly message, log the detail
            st.error("Something went wrong during prediction. Please try again.")
            st.exception(exc)
            return

    render_result(prediction)


if __name__ == "__main__":
    main()
