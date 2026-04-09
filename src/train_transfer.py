import tensorflow as tf
import matplotlib.pyplot as plt

from src.config import (
    IMAGE_SIZE,
    NUM_CLASSES,
    EPOCHS,
    LEARNING_RATE,
    FINAL_MODELS_DIR,
    FIGURES_DIR,
)
from src.data_loader import load_datasets
from src.preprocess import get_data_augmentation


TRANSFER_MODEL_FILENAME = "leafguard_transfer_model.keras"


def build_transfer_model(input_shape=(224, 224, 3), num_classes=NUM_CLASSES):
    augmentation = get_data_augmentation()

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_transfer")
    return model


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Transfer Learning: Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "transfer_training_validation_accuracy.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Transfer Learning: Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "transfer_training_validation_loss.png", dpi=200)
    plt.close()


def train_transfer_model():
    train_ds, val_ds, test_ds, class_names = load_datasets()

    model = build_transfer_model(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    model = compile_model(model)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )

    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = FINAL_MODELS_DIR / TRANSFER_MODEL_FILENAME
    model.save(model_path)

    save_training_curves(history)

    test_loss, test_acc = model.evaluate(test_ds)

    print(f"Classes: {class_names}")
    print(f"Transfer Test Loss: {test_loss:.4f}")
    print(f"Transfer Test Accuracy: {test_acc:.4f}")
    print(f"Transfer model saved to: {model_path}")

    return model, history, class_names


if __name__ == "__main__":
    train_transfer_model()
