import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page config
st.set_page_config(page_title="Cotton Disease Detection", layout="centered")

st.title("🌿 Cotton Leaf Disease Detection Dashboard")
st.write("Upload a cotton leaf image and click **Predict**.")

# Load model (cached so it loads once)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cotton_disease_model_v1.h5")

model = load_model()

# Class labels (MUST match training order)
class_names = [
    "Bacterial Blight",
    "Curl Virus",
    "Healthy Leaf",
    "Herbicide Growth Damage",
    "Leaf Redding",
    "Leaf Variegation"
]

# Upload image
uploaded_file = st.file_uploader(
    "Upload cotton leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Predict button
    if st.button("🔍 Predict Disease"):
        with st.spinner("Analyzing image..."):
            # Preprocess image
            img = image.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Prediction
            preds = model.predict(img_array)
            pred_index = np.argmax(preds)
            pred_class = class_names[pred_index]
            confidence = preds[0][pred_index] * 100

        # Output
        st.success(f"🦠 Disease Detected: **{pred_class}**")
        st.info(f"Confidence: {confidence:.2f}%")

        # Optional recommendation (simple)
        st.markdown("### 🌱 Recommended Action")
        st.write(
            "• Monitor affected plants\n"
            "• Apply appropriate treatment based on disease type\n"
            "• Consult agricultural expert if symptoms persist"
        )

