import streamlit as st
import joblib
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile
import time

from feature_extraction import extract_features

# Page configuration
st.set_page_config(
    page_title="Somali AI Classification",
    page_icon="🥭",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "somali_fruits_model.joblib"
    )

model = load_model()

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.60

# Class names
CLASS_NAMES = {
    "baradho": "Baradho (Potato)",
    "barbarooni": "Barbarooni (Bell Pepper)",
    "basal": "Basal (Onion)",
    "canbo": "Canbo (Mango)",
    "moos": "Moos (Banana)",
    "yaanyo_": "Yaanyo (Tomato)"
}

# Sidebar
st.sidebar.title("Project Information")
st.sidebar.write("SIMAD University")
st.sidebar.write("MSc Data Science")
st.sidebar.write("Task 9 – Cloud Deployment")
st.sidebar.success("Random Forest Model Loaded")

# Application title
st.title("Somali AI Image Classification")

st.markdown("""
### SIMAD University
Master of Science in Data Science

**Task 9 – Cloud Deployment**
""")

# Model information
c1, c2, c3 = st.columns(3)

c1.metric("Classes", 6)
c2.metric("Features", 1912)
c3.metric("Random Forest Trees", 444)

st.divider()

# Image upload
uploaded = st.file_uploader(
    "Upload a fruit or vegetable image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    left, right = st.columns(2)

    with left:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    with right:

        st.subheader("AI Prediction")

        if st.button(
            "Predict Image",
            type="primary",
            use_container_width=True
        ):

            try:

                start = time.perf_counter()

                # Extract image features
                with tempfile.TemporaryDirectory() as folder:

                    path = Path(folder) / Path(uploaded.name).name

                    path.write_bytes(uploaded.getvalue())

                    features = extract_features(str(path))

                    features = np.asarray(features).reshape(1, -1)

                    # Verify feature count
                    if features.shape[1] != model.n_features_in_:
                        raise ValueError("Feature count mismatch")

                    # Generate prediction
                    prediction = model.predict(features)[0]

                    probabilities = model.predict_proba(features)[0]

                # Confidence and processing time
                confidence = float(probabilities.max())

                elapsed = time.perf_counter() - start

                # Handle uncertain predictions
                if confidence < CONFIDENCE_THRESHOLD:

                    st.warning(
                        "Uncertain prediction. "
                        "Please try another image."
                    )

                else:

                    st.success(
                        CLASS_NAMES.get(prediction, prediction)
                    )

                # Display confidence
                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

                # Display processing time
                st.metric(
                    "Processing Time",
                    f"{elapsed:.3f} seconds"
                )

                # Display all class probabilities
                st.subheader("Class Probabilities")

                for label, probability in sorted(
                    zip(model.classes_, probabilities),
                    key=lambda x: x[1],
                    reverse=True
                ):

                    st.write(
                        f"{CLASS_NAMES.get(label, label)}: "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(float(probability))

            except Exception as e:

                st.error(f"Prediction failed: {e}")

st.divider()

# Footer
st.caption(
    "SIMAD University | MSc Data Science | "
    "Somali Fruits and Vegetables Classification"
)
