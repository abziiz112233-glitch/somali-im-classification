"""Somali Fruits & Vegetables — Streamlit image classification app."""

from pathlib import Path
from io import BytesIO
import hashlib
import time

import torch
from torch import nn
from torchvision import models, transforms
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError



st.set_page_config(
    page_title="Somali Fruits & Vegetables",
    page_icon="🥭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "somali_fruits_model_v4.pt"
CONFIDENCE_THRESHOLD = 0.60

CLASS_NAMES = {
    "baradho": "Baradho (Potato)",
    "barbarooni": "Barbarooni (Bell Pepper)",
    "basal": "Basal (Onion)",
    "canbo": "Canbo (Mango)",
    "moos": "Moos (Banana)",
    "yaanyo_": "Yaanyo (Tomato)",
}

# Exact class order and preprocessing from the V3/V4 training checkpoint.
CLASSES = ["baradho", "barbarooni", "basal", "canbo", "moos", "yaanyo_"]
PREPROCESSING = {"size": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "fill": [124, 116, 104], "resize": "letterbox_bilinear"}
CATEGORIES = [
    ("baradho", "🥔", "Baradho", "Potato"),
    ("barbarooni", "🫑", "Barbarooni", "Bell pepper"),
    ("basal", "🧅", "Basal", "Onion"),
    ("canbo", "🥭", "Canbo", "Mango"),
    ("moos", "🍌", "Moos", "Banana"),
    ("yaanyo_", "🍅", "Yaanyo", "Tomato"),
]

# Counts from the completed V4 run: 2,277 original training images
# plus 600 new internet training images; all 600 accepted by overlap check.
ORIGINAL_TRAIN_COUNTS = dict(zip(CLASSES, [309, 362, 668, 514, 263, 161]))
NEW_TRAIN_COUNTS = dict(zip(CLASSES, [100, 200, 50, 150, 50, 50]))
ORIGINAL_DATASET_COUNTS = dict(zip(CLASSES, [441, 518, 954, 734, 376, 230]))
ORIGINAL_DATASET_TOTAL = sum(ORIGINAL_DATASET_COUNTS.values())
ORIGINAL_TRAIN_TOTAL = sum(ORIGINAL_TRAIN_COUNTS.values())
NEW_TRAIN_TOTAL = sum(NEW_TRAIN_COUNTS.values())
COMBINED_TRAIN_TOTAL = ORIGINAL_TRAIN_TOTAL + NEW_TRAIN_TOTAL
TOTAL_DATASET_IMAGES = ORIGINAL_DATASET_TOTAL + NEW_TRAIN_TOTAL
assert COMBINED_TRAIN_TOTAL == 2877 and TOTAL_DATASET_IMAGES == 3853

def preprocess(image):
    image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR,
                         color=(124, 116, 104), centering=(0.5, 0.5))
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(PREPROCESSING["mean"], PREPROCESSING["std"]),
    ])(image).unsqueeze(0)

# Fixed, original visual design; no extra dependency is required.
st.markdown(
    """
    <style>
    .stApp {
        background: #f5f8f3;
        color: #20382b;
    }
    [data-testid="stHeader"] {
        background: rgba(245,248,243,.92);
    }
    [data-testid="stMainBlockContainer"],
    .block-container {
        max-width: 1200px;
        padding-top: 2.8rem;
        padding-bottom: 2.5rem;
    }
    [data-testid="stSidebar"] {
        background: #e8f0e5;
        border-right: 1px solid #d6e2d4;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: #20382b;
    }
    .stApp [data-testid="stMarkdownContainer"] p {
        color: #30473a;
    }
    .sfv-hero {
        background: linear-gradient(112deg, #143e2c 0%, #245c39 78%, #326c40 100%);
        padding: 2.0rem 2.2rem;
        border-radius: 22px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(26,65,41,.10);
    }
    .sfv-hero h1 {
        color: #ffffff !important;
        font-size: clamp(1.6rem, 3.7vw, 2.65rem);
        letter-spacing: -0.04em;
        margin: .25rem 0 .45rem;
        line-height: 1.15;
        padding: 0;
    }
    .sfv-hero p {
        color: #d9e8d9 !important;
        margin: 0;
        font-size: 1.02rem;
        line-height: 1.5;
    }
    .sfv-eyebrow {
        color: #d5e9c7;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .10em;
        text-transform: uppercase;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce6d9;
        border-radius: 15px;
        padding: .9rem 1.05rem;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #20382b;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff;
        border: 1px dashed #a6bda4;
        border-radius: 12px;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #23402e;
    }
    [data-testid="stImage"] img {
        border-radius: 12px;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: #256a40;
        border: 1px solid #256a40;
        color: #fff;
        font-weight: 700;
        min-height: 3.0rem;
        border-radius: 10px;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background: #194d2d;
        border-color: #194d2d;
        color: #fff;
    }
    [data-testid="stProgressBar"] > div > div {
        background-color: #2b7d4c;
    }
    .sfv-sidebar-title {
        color: #143e2c;
        font-weight: 750;
        font-size: 1.35rem;
        line-height: 1.2;
        margin: 0 0 1.0rem;
    }
    .sfv-class-grid {
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 12px;
        margin: .35rem 0 1.6rem;
    }
    .sfv-class-card {
        background: #ffffff;
        border: 1px solid #dce6d9;
        border-radius: 17px;
        display: flex;
        min-height: 162px;
        align-items: center;
        flex-direction: column;
        justify-content: center;
        gap: 3px;
        padding: 16px 8px;
        box-shadow: 0 4px 15px rgba(29,65,40,.035);
        text-align: center;
        min-width: 0;
    }
    .sfv-class-icon {
        display: block;
        font-size: 2.65rem;
        line-height: 1.25;
        margin-bottom: .3rem;
    }
    .sfv-class-name {
        color: #20382b;
        font-weight: 750;
        font-size: .92rem;
        word-break: normal;
        overflow-wrap: anywhere;
    }
    .sfv-class-english {
        color: #597063;
        font-size: .79rem;
    }
    .sfv-class-count {
        color: #306441;
        font-size: .71rem;
        font-weight: 650;
        margin-top: .2rem;
    }
    @media (max-width: 1050px) {
        .sfv-class-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    @media (max-width: 600px) {
        .sfv-class-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .sfv-hero { padding: 1.35rem; }
    }
    .sfv-divider {
        border: none;
        height: 1px;
        background: #dce6d9;
        margin: .8rem 0 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path, model_version):
    # Load strictly the user-trained state_dict without downloading weights.
    torch.set_num_threads(2)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "mobilenet_v3_small":
        raise ValueError("Unexpected model architecture.")
    if checkpoint.get("classes") != CLASSES:
        raise ValueError("Unexpected class order.")
    if checkpoint.get("preprocessing") != PREPROCESSING:
        raise ValueError("Checkpoint preprocessing does not match the app.")
    if checkpoint.get("stage") != "v4_domain_adaptation":
        raise ValueError("This is not the expected V4 checkpoint.")
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint.get("validation", {}), checkpoint.get("epoch")

try:
    model_version = MODEL_PATH.stat().st_mtime_ns
    model, metrics, best_epoch = load_model(str(MODEL_PATH), model_version)
except FileNotFoundError:
    st.error("Model file missing. Add somali_fruits_model_v4.pt beside app.py in GitHub.")
    st.stop()
except Exception as exc:
    st.error(f"The V4 model could not load: {exc}")
    st.stop()

def format_metric(value):
    if isinstance(value, (int, float)) and 0 <= value <= 1:
        return f"{value:.2%}"
    return "—"

internal_accuracy = metrics.get("internal", {}).get("accuracy")
external_accuracy = metrics.get("external_development", {}).get("accuracy")

with st.sidebar:
    st.markdown(
        '<div class="sfv-sidebar-title">Somali Fruits<br>&amp; Vegetables</div>',
        unsafe_allow_html=True,
    )
    st.write("SIMAD University")
    st.caption("MSc Data Science · Task 9")
    st.success("MobileNetV3 · V4 model ready")
    st.divider()
    st.subheader("Model settings")
    st.caption("Architecture: MobileNetV3 Small")
    st.caption(f"Saved training epoch: {best_epoch}")
    st.caption(f"Predictions below {CONFIDENCE_THRESHOLD:.0%} are marked uncertain.")
    st.caption("V4 development metrics are not independent test results.")

st.markdown(
    """
    <header class="sfv-hero">
      <div class="sfv-eyebrow">MobileNetV3 · Model V4</div>
      <h1>Somali Fruits &amp; Vegetables</h1>
      <p>Identify one of six fruits or vegetables using an image.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Supported classes", len(CLASSES))
m2.metric("Total dataset images", f"{TOTAL_DATASET_IMAGES:,}")
m3.metric("Internal validation", format_metric(internal_accuracy))
m4.metric("External development", format_metric(external_accuracy))
st.caption(f"Dataset: {ORIGINAL_DATASET_TOTAL:,} original + {NEW_TRAIN_TOTAL:,} new images = {TOTAL_DATASET_IMAGES:,}. Training: {COMBINED_TRAIN_TOTAL:,}; validation: 488; test: 488. Separate external development: 180 (not included in dataset total).")
st.caption("External development data was used in model selection. Independent test accuracy is not yet established.")

st.subheader("Supported Fruit & Vegetable Categories")
category_cards = []
for key, icon, somali, english in CATEGORIES:
    original = ORIGINAL_DATASET_COUNTS[key]
    new = NEW_TRAIN_COUNTS[key]
    category_cards.append(
        f'<div class="sfv-class-card">'
        f'<span class="sfv-class-icon" aria-hidden="true">{icon}</span>'
        f'<span class="sfv-class-name">{somali}</span>'
        f'<span class="sfv-class-english">{english}</span>'
        f'<span class="sfv-class-count">{original + new:,} total images</span>'
        f'<span class="sfv-class-english">{original:,} original + {new:,} new</span>'
        f'</div>'
    )
st.markdown(
    '<div class="sfv-class-grid">' + "".join(category_cards) + '</div>',
    unsafe_allow_html=True,
)

st.markdown('<hr class="sfv-divider">', unsafe_allow_html=True)

preview_col, result_col = st.columns([1, 1], gap="large")

with preview_col:
    st.subheader("Upload an image")
    uploaded = st.file_uploader(
        "Select a JPG, JPEG or PNG image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    st.caption("For the best result, choose a clear photo of a single fruit or vegetable.")

    image_data = None
    image_key = None
    if uploaded is not None:
        try:
            image_data = uploaded.getvalue()
            with Image.open(BytesIO(image_data)) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            image_key = hashlib.sha256(image_data).hexdigest()
            st.image(image, use_container_width=True, caption=uploaded.name)
        except (UnidentifiedImageError, OSError, ValueError):
            image_data = None
            image_key = None
            st.error("This image could not be opened. Please upload a valid JPG or PNG file.")

with result_col:
    st.subheader("Classification result")

    if image_data is None:
        st.info("Upload an image to see the prediction and class probabilities.")

    else:
        if st.button("Predict image", type="primary", use_container_width=True):
            # Remove an earlier result before attempting a fresh prediction.
            st.session_state.pop("sfv_result", None)
            try:
                with st.spinner("Analyzing image..."):
                    start = time.perf_counter()
                    with torch.inference_mode():
                        logits = model(preprocess(image))
                        probabilities = torch.softmax(logits, dim=1)[0].tolist()
                    prediction = CLASSES[max(range(len(CLASSES)), key=probabilities.__getitem__)]
                    elapsed = time.perf_counter() - start

                    st.session_state["sfv_result"] = {
                        "image_key": image_key,
                        "model_version": model_version,
                        "prediction": prediction,
                        "confidence": float(max(probabilities)),
                        "elapsed": elapsed,
                        "probabilities": [
                            (str(label), float(probability))
                            for label, probability in zip(CLASSES, probabilities)
                        ],
                    }
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        result = st.session_state.get("sfv_result")
        if result is not None and result["image_key"] == image_key and result.get("model_version") == model_version:
            confidence = result["confidence"]
            label = CLASS_NAMES.get(result["prediction"], result["prediction"])

            if confidence < CONFIDENCE_THRESHOLD:
                st.warning("Uncertain prediction. Try a clearer image.")
                st.caption(f"Highest-scoring class (not confirmed): {label}")
            else:
                st.success(label)

            a, b = st.columns(2)
            a.metric("Prediction confidence", f"{confidence:.2%}")
            b.metric("Processing time", f'{result["elapsed"]:.3f} s')
            st.progress(confidence)

            st.markdown("#### Class probabilities")
            for cls, probability in sorted(
                result["probabilities"], key=lambda pair: pair[1], reverse=True
            ):
                st.write(f"{CLASS_NAMES.get(cls, cls)}: {probability:.2%}")
                st.progress(probability)
            st.caption("Confidence is an uncalibrated model probability, not guaranteed correctness. Other foods may be misclassified.")

st.markdown('<hr class="sfv-divider">', unsafe_allow_html=True)
st.caption("SIMAD University · Master of Science in Data Science · Task 9 Cloud Deployment")
