from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

from src.config import FINAL_MODELS_DIR, FINAL_MODEL_FILENAME, FIGURES_DIR, IMAGE_SIZE

CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_healthy",
]


def load_model(model_filename=FINAL_MODEL_FILENAME):
    model_path = FINAL_MODELS_DIR / model_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return tf.keras.models.load_model(model_path)


def load_and_prepare_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image).astype("float32")
    image_batch = np.expand_dims(image_array / 255.0, axis=0)
    return image, image_array, image_batch


def get_conv_layer_names(model):
    return [layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]


def get_last_conv_layer_name(model):
    conv_names = get_conv_layer_names(model)
    if not conv_names:
        raise ValueError("No Conv2D layer found in model.")
    return conv_names[-1]


def build_grad_model(model, last_conv_layer_name):
    final_dense = model.layers[-1]
    inputs = model.inputs[0]

    x = inputs
    last_conv_output = None

    for layer in model.layers[1:-1]:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            last_conv_output = x

    if last_conv_output is None:
        raise ValueError(f"Layer '{last_conv_layer_name}' was not found in forward pass.")

    logits_layer = tf.keras.layers.Dense(
        units=final_dense.units,
        activation=None,
        name="logits"
    )
    logits = logits_layer(x)
    logits_layer.set_weights(final_dense.get_weights())

    softmax_preds = model(inputs, training=False)

    grad_model = tf.keras.Model(
        inputs=inputs,
        outputs=[last_conv_output, logits, softmax_preds]
    )
    return grad_model


def make_gradcam_heatmap(
    model,
    image_batch,
    last_conv_layer_name=None,
    pred_index=None,
):
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer_name(model)

    grad_model = build_grad_model(model, last_conv_layer_name)

    with tf.GradientTape() as tape:
        conv_outputs, logits, softmax_preds = grad_model(image_batch, training=False)

        if pred_index is None:
            pred_index = tf.argmax(softmax_preds[0])

        class_logit = logits[:, pred_index]

    grads = tape.gradient(class_logit, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if tf.equal(max_val, 0):
        heatmap = tf.zeros_like(heatmap)
    else:
        heatmap = heatmap / max_val

    return heatmap.numpy(), int(pred_index), softmax_preds.numpy()[0], last_conv_layer_name


def create_leaf_mask(original_image_array):
    """
    Simple leaf mask from RGB image.
    Works reasonably well for PlantVillage-style images.
    """
    img = original_image_array.astype("float32") / 255.0
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]

    # very simple green-dominance rule
    mask = (g > r * 0.9) & (g > b * 0.9)

    # soften to uint8 mask
    mask = mask.astype("float32")

    # tiny cleanup without cv2/scipy
    # box blur-like smoothing by repeated neighbor averaging
    for _ in range(2):
        padded = np.pad(mask, ((1, 1), (1, 1)), mode="edge")
        mask = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:] +
            padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 9.0

    mask = (mask > 0.35).astype("float32")
    return mask


def create_overlay(
    original_image_array,
    heatmap,
    alpha=0.45,
    smooth=True,
    gamma=1.0,
    use_leaf_mask=False,
):
    """
    Restores the earlier, cleaner Grad-CAM style:
    - smooth heatmap
    - no harsh masking
    - natural-looking overlay
    """
    heatmap = np.clip(heatmap, 0, 1)

    if gamma != 1.0:
        heatmap = np.power(heatmap, gamma)

    heatmap_u8 = np.uint8(255 * heatmap)
    heatmap_img = Image.fromarray(heatmap_u8)

    resample_mode = Image.BILINEAR if smooth else Image.NEAREST
    heatmap_img = heatmap_img.resize(
        (original_image_array.shape[1], original_image_array.shape[0]),
        resample=resample_mode
    )
    heatmap_rescaled = np.array(heatmap_img).astype("float32") / 255.0

    if use_leaf_mask:
        leaf_mask = create_leaf_mask(original_image_array)
        heatmap_rescaled = heatmap_rescaled * leaf_mask

    cmap = plt.get_cmap("jet")
    colored_heatmap = cmap(heatmap_rescaled)[:, :, :3]
    colored_heatmap = np.uint8(colored_heatmap * 255)

    superimposed = np.uint8(
        (1 - alpha) * original_image_array + alpha * colored_heatmap
    )

    return np.uint8(heatmap_rescaled * 255), superimposed


def save_gradcam_visualization(
    original_image,
    heatmap,
    output_path,
    alpha=0.35,
    smooth=True,
    gamma=1.0,
    use_leaf_mask=False,
):
    original_image_array = np.array(original_image)

    heatmap_rescaled, superimposed = create_overlay(
        original_image_array=original_image_array,
        heatmap=heatmap,
        alpha=alpha,
        smooth=smooth,
        gamma=gamma,
        use_leaf_mask=use_leaf_mask,
    )

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(original_image_array.astype("uint8"))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_rescaled, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(superimposed)
    plt.title("Overlay Result")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    return output_path


def run_gradcam(
    image_path,
    model_filename=FINAL_MODEL_FILENAME,
    last_conv_layer_name=None,
    smooth=True,
    alpha=0.45,
    gamma=1.0,
    use_leaf_mask=False,
):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model(model_filename)
    original_image, _, image_batch = load_and_prepare_image(image_path)

    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer_name(model)

    heatmap, pred_index, predictions, used_layer = make_gradcam_heatmap(
        model=model,
        image_batch=image_batch,
        last_conv_layer_name=last_conv_layer_name,
    )

    predicted_class = CLASS_NAMES[pred_index]
    confidence = float(predictions[pred_index])

    output_path = FIGURES_DIR / "gradcam_result.png"
    save_gradcam_visualization(
        original_image=original_image,
        heatmap=heatmap,
        output_path=output_path,
        alpha=alpha,
        smooth=smooth,
        gamma=gamma,
        use_leaf_mask=use_leaf_mask,
    )

    print("\n=== Grad-CAM Result ===")
    print(f"Image          : {image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence     : {confidence:.4f}")
    print(f"Last conv layer: {used_layer}")
    print(f"Saved to       : {output_path}")

    print("\n=== Available Conv Layers ===")
    for name in get_conv_layer_names(model):
        print("-", name)

    print("\n=== Class Probabilities ===")
    for class_name, prob in zip(CLASS_NAMES, predictions):
        print(f"{class_name}: {prob:.4f}")

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "last_conv_layer": used_layer,
        "output_path": str(output_path),
        "probabilities": dict(zip(CLASS_NAMES, predictions.tolist())),
    }


if __name__ == "__main__":
    sample_image_path = input("Enter image path: ").strip()
    run_gradcam(sample_image_path)