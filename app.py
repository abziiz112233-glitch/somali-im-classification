
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Somali AI Classification",
    page_icon="🍎",
    layout="wide"
)

st.title("SIMAD University")
st.subheader("Master of Science in Data Science")

st.markdown("### Task 9 - Cloud Deployment")
st.title("AI Image Classification System")

st.sidebar.header("Select Project")

project = st.sidebar.selectbox(
    "Choose a student project",
    ["Somali Fruits and Vegetables"]
)

st.write("Selected project:", project)

st.info("Best Model: Random Forest")

col1, col2, col3 = st.columns(3)

col1.metric("Test Accuracy", "87.50%")
col2.metric("Macro F1", "86.71%")
col3.metric("Classes", "6")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width=350)

    if st.button("Predict Image"):
        st.warning(
            "Prediction unavailable: feature extraction "
            "integration is pending."
        )

st.divider()
st.caption("SIMAD University | Machine Learning | 2026")
