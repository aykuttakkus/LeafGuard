import tensorflow as tf
import matplotlib.pyplot as plt

from src.config import (
    IMAGE_SIZE,
    NUM_CLASSES,
    EPOCHS,
    LEARNING_RATE,
    FINAL_MODELS_DIR,
    FINAL_MODEL_FILENAME,
    FIGURES_DIR,
)
from src.data_loader import load_datasets
from src.preprocess import get_data_augmentation


def build_baseline_cnn(input_shape=(224, 224, 3), num_classes=NUM_CLASSES):
    augmentation = get_data_augmentation()

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        augmentation,

        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ], name="baseline_cnn")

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
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_validation_accuracy.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_validation_loss.png", dpi=200)
    plt.close()


def train_baseline():
    train_ds, val_ds, test_ds, class_names = load_datasets()

    model = build_baseline_cnn(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    model = compile_model(model)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )

    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = FINAL_MODELS_DIR / FINAL_MODEL_FILENAME
    model.save(model_path)

    save_training_curves(history)

    test_loss, test_acc = model.evaluate(test_ds)

    print(f"Classes: {class_names}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Model saved to: {model_path}")

    return model, history, class_names


if __name__ == "__main__":
    train_baseline()
