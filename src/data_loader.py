from pathlib import Path
import tensorflow as tf

from src.config import (
    PROCESSED_DATA_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED,
)

def _load_dataset_from_directory(directory, shuffle=True):
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )
    return dataset

def _normalize_dataset(dataset):
    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)
    return dataset.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=tf.data.AUTOTUNE)

def load_datasets():
    train_dir = PROCESSED_DATA_DIR / "train"
    val_dir = PROCESSED_DATA_DIR / "val"
    test_dir = PROCESSED_DATA_DIR / "test"

    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    train_ds = _load_dataset_from_directory(train_dir, shuffle=True)
    val_ds = _load_dataset_from_directory(val_dir, shuffle=False)
    test_ds = _load_dataset_from_directory(test_dir, shuffle=False)

    class_names = train_ds.class_names

    train_ds = _normalize_dataset(train_ds)
    val_ds = _normalize_dataset(val_ds)
    test_ds = _normalize_dataset(test_ds)

    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names
