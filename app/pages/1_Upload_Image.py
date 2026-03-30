from io import BytesIO

import streamlit as st
from PIL import Image

st.title("Page 1: Upload Image")
st.write("Upload a query image here. The image is stored in session state for retrieval.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    st.session_state["query_image_bytes"] = image_bytes
    st.session_state["query_image_name"] = uploaded_file.name
    st.image(image, caption=f"Uploaded: {uploaded_file.name}", width=320)
    st.success("Image saved for retrieval. Go to Page 2.")

if st.button("Clear Uploaded Image"):
    st.session_state.pop("query_image_bytes", None)
    st.session_state.pop("query_image_name", None)
    st.session_state.pop("retrieval_results", None)
    st.info("Cleared uploaded image from session.")
