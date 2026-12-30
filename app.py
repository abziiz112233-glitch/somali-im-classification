"""Somali Fruits & Vegetables — Streamlit image classification app."""

from pathlib import Path
from io import BytesIO
import hashlib
import tempfile
import time

import joblib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from feature_extraction import extract_features


st.set_page_config(
    page_title="Somali Fruits & Vegetables",
    page_icon="🥭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "somali_fruits_model.joblib"
CONFIDENCE_THRESHOLD = 0.60

CLASS_NAMES = {
    "baradho": "Baradho (Potato)",
    "barbarooni": "Barbarooni (Bell Pepper)",
    "basal": "Basal (Onion)",
    "canbo": "Canbo (Mango)",
    "moos": "Moos (Banana)",
    "yaanyo_": "Yaanyo (Tomato)",
}

# Counts from the project's cleaned dataset (3,253 images).
CATEGORIES = [
    ("baradho", "🥔", "Baradho", "Potato", 441),
    ("barbarooni", "🫑", "Barbarooni", "Bell pepper", 518),
    ("basal", "🧅", "Basal", "Onion", 954),
    ("canbo", "🥭", "Canbo", "Mango", 734),
    ("moos", "🍌", "Moos", "Banana", 376),
    ("yaanyo_", "🍅", "Yaanyo", "Tomato", 230),
]
DATASET_IMAGES = sum(category[4] for category in CATEGORIES)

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
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception:
    st.error("The trained model could not be loaded. Check that the original model file is present and the required package versions are installed.")
    st.stop()

# Read these metrics from the original fitted model, rather than guessing.
forest = getattr(model, "named_steps", {}).get("model", model)
class_count = len(model.classes_)
feature_count = int(model.n_features_in_)
tree_count = len(forest.estimators_)

with st.sidebar:
    st.markdown(
        '<div class="sfv-sidebar-title">Somali Fruits<br>&amp; Vegetables</div>',
        unsafe_allow_html=True,
    )
    st.write("SIMAD University")
    st.caption("MSc Data Science · Task 9")
    st.success("Random Forest model ready")
    st.divider()
    st.subheader("Model settings")
    st.caption("Classification: Random Forest")
    st.caption(f"Predictions below {CONFIDENCE_THRESHOLD:.0%} are marked uncertain.")

st.markdown(
    """
    <header class="sfv-hero">
      <div class="sfv-eyebrow">AI image classification</div>
      <h1>Somali Fruits &amp; Vegetables</h1>
      <p>Identify one of six fruits or vegetables using an image.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Supported classes", class_count)
m2.metric("Dataset images", f"{DATASET_IMAGES:,}")
m3.metric("Image features", f"{feature_count:,}")
m4.metric("Random Forest trees", tree_count)

st.subheader("Supported Fruit & Vegetable Categories")
category_cards = []
for _, icon, somali, english, count in CATEGORIES:
    category_cards.append(
        f'<div class="sfv-class-card">'
        f'<span class="sfv-class-icon" aria-hidden="true">{icon}</span>'
        f'<span class="sfv-class-name">{somali}</span>'
        f'<span class="sfv-class-english">{english}</span>'
        f'<span class="sfv-class-count">{count:,} images</span>'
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
            image = Image.open(BytesIO(image_data)).convert("RGB")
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
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / Path(uploaded.name).name
                        path.write_bytes(image_data)

                        features = extract_features(str(path))
                        features = np.asarray(features).reshape(1, -1)

                        if features.shape[1] != model.n_features_in_:
                            raise ValueError("Feature count mismatch")
                        if not np.isfinite(features).all():
                            raise ValueError("Some image features are not finite")

                        prediction = str(model.predict(features)[0])
                        probabilities = model.predict_proba(features)[0]
                    elapsed = time.perf_counter() - start

                    st.session_state["sfv_result"] = {
                        "image_key": image_key,
                        "prediction": prediction,
                        "confidence": float(probabilities.max()),
                        "elapsed": elapsed,
                        "probabilities": [
                            (str(label), float(probability))
                            for label, probability in zip(model.classes_, probabilities)
                        ],
                    }
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        result = st.session_state.get("sfv_result")
        if result is not None and result["image_key"] == image_key:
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
            st.caption("Confidence is a model probability, not guaranteed correctness.")

st.markdown('<hr class="sfv-divider">', unsafe_allow_html=True)
st.caption("SIMAD University · Master of Science in Data Science · Task 9 Cloud Deployment")
