# 😷 Face Mask Detection — Transfer Learning with MobileNetV2 + Streamlit

A production-quality computer-vision capstone that classifies a face image as
**with mask** or **without mask** using **transfer learning** on **MobileNetV2**
(pretrained on ImageNet), deployed as an interactive **Streamlit** app.

| | |
|---|---|
| **Task** | Binary image classification (with_mask / without_mask) |
| **Approach** | Transfer learning — frozen MobileNetV2 backbone + custom head, then fine-tuning |
| **Best validation accuracy** | **99.40%** |
| **Deployment** | Streamlit web app |

---

## 1. Problem Statement

Automatically detecting whether a person is wearing a face mask has real-world
value for public-health monitoring, access control, and workplace-safety
compliance. This project builds an image classifier that makes that decision
from a single face photo and exposes it through a simple web interface, so a
non-technical user can upload an image and get an instant, confidence-scored
prediction.

## 2. Dataset

- **Source:** [`omkargurav/face-mask-dataset`](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) (Kaggle, public).
- **Size:** 7,553 images in two balanced classes — `with_mask` (3,725) and `without_mask` (3,828).
- **Download:** handled automatically at runtime via `kagglehub` (cached locally),
  so no large binaries are committed to the repository.
- **Split:** 80% train / 20% validation (stratified by folder), seed = 42
  → 6,043 training / 1,510 validation images.

### EDA

Exploratory analysis confirms the dataset is well balanced and that raw image
sizes vary widely (widths from ~50 px to ~4,900 px), which is why all images are
resized to 224×224 before training.

| Class distribution | Sample images |
|---|---|
| ![Class distribution](outputs/figures/class_distribution.png) | ![Samples](outputs/figures/sample_images.png) |

Full EDA summary: [`outputs/reports/eda_summary.txt`](outputs/reports/eda_summary.txt).

## 3. Methodology

Transfer learning in two stages (see `src/`):

1. **Feature extraction (baseline).** Load MobileNetV2 (`include_top=False`,
   ImageNet weights), **freeze the backbone**, and train a small custom head
   (`GlobalAveragePooling2D → Dropout(0.3) → Dense(1, sigmoid)`) with Adam
   (lr = 1e-3) for up to 10 epochs.
2. **Fine-tuning.** Unfreeze the top MobileNetV2 layers (from layer index 100)
   and continue training with a very low learning rate (lr = 1e-5) for 5 epochs
   to adapt high-level features to the mask domain.

Preprocessing uses MobileNetV2's `preprocess_input` **identically** in training
and inference (a single shared module, `src/inference/predict.py`), which avoids
train/serve skew. Training augmentation includes rotation, shifts, shear, zoom,
and horizontal flips. Callbacks: `EarlyStopping`, `ModelCheckpoint` (best),
`ReduceLROnPlateau`.

**Why MobileNetV2?** It is lightweight and fast, which keeps the saved model
small (~9 MB) and inference snappy in the Streamlit app, while still delivering
excellent accuracy on this task.

## 4. Results

| Stage | Best validation accuracy | Best validation loss |
|---|---|---|
| Baseline (frozen backbone) | 0.9934 | 0.0259 |
| **Fine-tuned (final model)** | **0.9940** | **0.0178** |

Fine-tuning improved both accuracy and loss. On the 1,510-image validation set,
the final model misclassifies only **9 images**.

```
              precision    recall  f1-score   support
   with_mask       0.99      0.99      0.99       745
without_mask       0.99      0.99      0.99       765
    accuracy                           0.99      1510
```

| Confusion matrix | Training curves (baseline → fine-tune) |
|---|---|
| ![Confusion matrix](outputs/figures/confusion_matrix.png) | ![Training curves](outputs/figures/training_curves.png) |

The training curves clearly show the two stages: a plateau near 99% during
feature extraction, a brief dip when fine-tuning begins (unfrozen layers
adjusting), then recovery to the best result.

## 5. Project Structure

```
Capstone_Project/
├── app/
│   └── streamlit_app.py        # Streamlit UI (imports src.inference only)
├── src/
│   ├── data/loader.py          # kagglehub download + augmented generators
│   ├── data/eda.py             # EDA figures + summary
│   ├── models/build.py         # MobileNetV2 model factory
│   ├── training/train.py       # baseline (frozen backbone) training
│   ├── training/finetune.py    # fine-tuning stage
│   ├── evaluation/evaluate.py  # metrics, confusion matrix, curves
│   ├── inference/predict.py    # shared preprocessing + prediction
│   └── utils/                  # config loader + logging
├── outputs/
│   ├── models/                 # saved .keras model(s)
│   ├── figures/                # EDA + evaluation plots
│   └── reports/                # metrics + training history (JSON/TXT)
├── notebooks/                  # capstone notebook (MobileNetV2) + reference
├── config.yaml                 # central hyperparameters & paths
├── requirements.txt
└── README.md
```

## 6. Installation

Requires **Python 3.12** (TensorFlow 2.19 does not yet publish wheels for 3.13+).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

The Kaggle dataset downloads automatically on first run via `kagglehub`
(no API token required for this public dataset).

### Pretrained model (optional)

The trained model (~23 MB) is **not** committed to git. You can either:

- **Download it** from this repository's [Releases](../../releases) page and place
  `mobilenetv2_face_mask.keras` in `outputs/models/`, or
- **Regenerate it** by running the training commands below.

## 7. Usage

Run modules from the project root (they use `src.` package imports):

```bash
# Exploratory data analysis  -> outputs/figures, outputs/reports
python -m src.data.eda

# Train the baseline (frozen backbone) -> outputs/models/mobilenetv2_face_mask.keras
python -m src.training.train

# Fine-tune the saved model (optional but recommended)
python -m src.training.finetune

# Evaluate -> classification report, confusion matrix, training curves
python -m src.evaluation.evaluate

# Launch the app
streamlit run app/streamlit_app.py
```

### The notebook

A single end-to-end notebook,
[`notebooks/mobilenetv2_face_mask_capstone.ipynb`](notebooks/mobilenetv2_face_mask_capstone.ipynb),
walks through the whole project — introduction, dataset loading, EDA,
preprocessing, the MobileNetV2 model, baseline training, fine-tuning, evaluation,
confusion matrix, training curves, and sample predictions. It **reuses the same
`src/` modules** rather than duplicating logic, so it stays consistent with the
training scripts and the app. By default it reuses the already-trained model
(`TRAIN_FROM_SCRATCH = False`); flip that flag to reproduce training end-to-end.

### The Streamlit app

Upload a JPG/PNG face image; the app displays it and returns the predicted
label with a confidence score. All model logic is reused from
`src/inference/predict.py`, so behavior matches the notebook exactly.

## 8. Limitations & Future Work

- **Single-face crops.** The model is trained on roughly-cropped single faces.
  Group photos or full scenes (multiple faces / lots of background) can produce
  unreliable predictions. A face-detector pre-step (e.g., MTCNN / Haar cascade)
  would make it robust to arbitrary photos.
- **Validation-set metrics.** Reported numbers are on the held-out validation
  split; the provided local test images are unlabeled, so they are used only for
  qualitative demo checks. A separate labeled test set would give an unbiased
  final estimate.
- **Binary only.** Could be extended to a third class (`incorrect_mask`) for
  masks worn improperly.

## 9. Tech Stack

TensorFlow / Keras · MobileNetV2 · scikit-learn · Matplotlib / Seaborn ·
Pillow · Streamlit · kagglehub.
