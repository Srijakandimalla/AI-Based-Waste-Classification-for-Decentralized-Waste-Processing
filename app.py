import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import random

# Page config
st.set_page_config(
    page_title="AI Waste Classifier",
    page_icon="♻",
    layout="wide"
)

st.title("♻ AI Waste Classification Dashboard")
st.write("Smart Waste Segregation using Deep Learning")

# Sidebar
st.sidebar.title("Waste Categories")
st.sidebar.write("General")
st.sidebar.write("Glass")
st.sidebar.write("Organic")
st.sidebar.write("Paper")
st.sidebar.write("Plastic")

quotes = [
    "Reduce Reuse Recycle",
    "The Earth is what we all have in common",
    "Waste management is everyone’s responsibility",
    "Small steps create big environmental change"
]

st.sidebar.info(random.choice(quotes))

# Load model
model = tf.keras.models.load_model("waste_model.keras")

classes = ['general','glass','organic','paper','plastic']

# Upload image
uploaded_file = st.file_uploader(
    "Upload Waste Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    st.image(uploaded_file, caption="Uploaded Image")

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

    img = cv2.imdecode(file_bytes,1)

    img = cv2.resize(img,(224,224))

    img = img/255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0]

    class_index = np.argmax(prediction)

    confidence = np.max(prediction)

    st.subheader("Prediction Probabilities")

    for i, prob in enumerate(prediction):
        st.write(f"{classes[i]} : {prob:.2f}")

    st.success(f"Predicted: {classes[class_index]}")

    st.info(f"Confidence: {confidence*100:.2f}%")

    st.subheader("Recommended Action")

    if classes[class_index] == "organic":
        st.write("Compost this biodegradable waste")

    elif classes[class_index] == "plastic":
        st.write("Send to plastic recycling")

    elif classes[class_index] == "paper":
        st.write("Place in paper recycling bin")

    elif classes[class_index] == "glass":
        st.write("Send to glass recycling unit")

    else:
        st.write("Dispose in general waste bin")