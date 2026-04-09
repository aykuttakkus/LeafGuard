from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
FINAL_MODELS_DIR = MODELS_DIR / "final"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Image settings
IMAGE_SIZE = (224, 224)
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
CHANNELS = 3

# Training settings
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
SEED = 42

# Dataset split
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Class labels
CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_healthy",
]

NUM_CLASSES = len(CLASS_NAMES)

# Model names
BASELINE_MODEL_NAME = "baseline_cnn"
TRANSFER_MODEL_NAME = "transfer_learning_model"
FINAL_MODEL_FILENAME = "leafguard_best_model.keras"
