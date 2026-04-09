from pathlib import Path
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import FINAL_MODELS_DIR, FINAL_MODEL_FILENAME, IMAGE_SIZE

CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_healthy",
]

def load_trained_model(model_filename=FINAL_MODEL_FILENAME):
    model_path = FINAL_MODELS_DIR / model_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return tf.keras.models.load_model(model_path)

def load_and_preprocess_image(image_path, use_mobilenet_preprocessing=False):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image).astype("float32")
    image_array = np.expand_dims(image_array, axis=0)

    if use_mobilenet_preprocessing:
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
    else:
        image_array = image_array / 255.0

    return image, image_array

def predict_image(image_path, model_filename=FINAL_MODEL_FILENAME):
    use_mobilenet_preprocessing = "transfer" in model_filename.lower()

    model = load_trained_model(model_filename=model_filename)
    _, processed_image = load_and_preprocess_image(
        image_path,
        use_mobilenet_preprocessing=use_mobilenet_preprocessing,
    )

    predictions = model.predict(processed_image, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index])

    print("\n=== Prediction Result ===")
    print(f"Model       : {model_filename}")
    print(f"Image       : {image_path}")
    print(f"Prediction  : {predicted_class}")
    print(f"Confidence  : {confidence:.4f}")

    print("\n=== All Class Probabilities ===")
    for class_name, prob in zip(CLASS_NAMES, predictions):
        print(f"{class_name}: {prob:.4f}")

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": dict(zip(CLASS_NAMES, predictions.tolist())),
    }

if __name__ == "__main__":
    image_path = input("Enter image path: ").strip()
    model_filename = input("Enter model filename (default: leafguard_best_model.keras): ").strip()

    if not model_filename:
        model_filename = FINAL_MODEL_FILENAME

    predict_image(image_path, model_filename=model_filename)
