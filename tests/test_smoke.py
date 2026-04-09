from src.config import (
    PROCESSED_DATA_DIR,
    FINAL_MODELS_DIR,
    FINAL_MODEL_FILENAME,
    CLASS_NAMES,
)


def test_processed_directories_exist():
    assert (PROCESSED_DATA_DIR / "train").exists()
    assert (PROCESSED_DATA_DIR / "val").exists()
    assert (PROCESSED_DATA_DIR / "test").exists()


def test_class_count():
    assert len(CLASS_NAMES) == 5


def test_saved_model_exists():
    baseline_model_path = FINAL_MODELS_DIR / FINAL_MODEL_FILENAME
    transfer_model_path = FINAL_MODELS_DIR / "leafguard_transfer_model.keras"
    assert baseline_model_path.exists() or transfer_model_path.exists()
