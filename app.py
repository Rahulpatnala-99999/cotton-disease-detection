import streamlit as st

st.set_page_config(page_title="Cotton Disease Detection", layout="centered")

st.title("🌿 Cotton Leaf Disease Detection")
st.write("Upload a cotton leaf image to detect disease.")

uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    st.success("Image uploaded successfully!")
