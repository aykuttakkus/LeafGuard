import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

from src.predict import load_trained_model
from src.config import IMAGE_SIZE
from src.gradcam import (
    make_gradcam_heatmap,
    create_overlay,
    get_last_conv_layer_name,
)

MODEL_FILENAME = "leafguard_best_model.keras"

CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_healthy",
]


@st.cache_resource
def get_model():
    return load_trained_model(MODEL_FILENAME)


def preprocess_uploaded_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    resized_image = image.resize(IMAGE_SIZE)
    image_array = np.array(resized_image).astype("float32")
    processed_array = np.expand_dims(image_array / 255.0, axis=0)
    return image, image_array, processed_array


def format_class_name(name: str) -> str:
    return name.replace("Tomato_", "").replace("_", " ")


def colorize_heatmap(heatmap_array):
    heatmap_norm = heatmap_array.astype("float32") / 255.0
    cmap = plt.get_cmap("jet")
    colored = cmap(heatmap_norm)[:, :, :3]
    colored = np.uint8(colored * 255)
    return colored


def main():
    st.set_page_config(page_title="LeafGuard", layout="wide")
    st.title("LeafGuard")
    st.subheader("Tomato Leaf Disease Classification")
    st.write("Upload a tomato leaf image to get a prediction and a Grad-CAM explanation.")
    st.caption(f"Model: {MODEL_FILENAME}")

    uploaded_file = st.file_uploader(
        "Choose a tomato leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        original_image_pil, original_image_array, processed_image = preprocess_uploaded_image(uploaded_file)

        model = get_model()
        predictions = model.predict(processed_image, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(predictions[predicted_index])

        with st.spinner("Generating Grad-CAM visualizations..."):
            heatmap, _, _, used_layer = make_gradcam_heatmap(
                model=model,
                image_batch=processed_image,
                last_conv_layer_name=get_last_conv_layer_name(model),
            )

            heatmap_rescaled, overlay_image = create_overlay(
                original_image_array=original_image_array,
                heatmap=heatmap,
                alpha=0.45,
                smooth=True,
                gamma=1.0,
                use_leaf_mask=False,
            )

            colored_heatmap = colorize_heatmap(heatmap_rescaled)

        st.markdown("## Grad-CAM Analysis")
        st.write("The following visualizations show which regions of the leaf the model focused on while making its prediction.")
        st.caption(f"Grad-CAM layer used: {used_layer}")

        col_left, col_mid, col_right = st.columns([1, 1, 1], gap="small")

        with col_left:
            st.image(
                original_image_pil,
                caption="Original Image",
                width=260,
            )

        with col_mid:
            st.image(
                colored_heatmap,
                caption="Grad-CAM Heatmap",
                width=260,
            )

        with col_right:
            st.image(
                overlay_image,
                caption="Overlay Result",
                width=260,
            )

        st.markdown("---")
        st.markdown("## Prediction Result")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.success(f"Prediction: {format_class_name(predicted_class)}")

        with col2:
            st.info(f"Confidence: {confidence:.4f}")

        st.markdown("### Class Probabilities")
        for class_name, prob in zip(CLASS_NAMES, predictions):
            st.write(f"**{format_class_name(class_name)}**: {prob:.4f}")


if __name__ == "__main__":
    main()