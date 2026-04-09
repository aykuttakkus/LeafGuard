from pathlib import Path
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_recall_fscore_support,
)

from src.config import FINAL_MODELS_DIR, FINAL_MODEL_FILENAME, FIGURES_DIR
from src.data_loader import load_datasets


def evaluate_model(model_filename=FINAL_MODEL_FILENAME, figure_prefix="baseline"):
    model_path = FINAL_MODELS_DIR / model_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    _, _, test_ds, class_names = load_datasets()
    model = tf.keras.models.load_model(model_path)

    y_true = []
    y_pred = []

    for batch_images, batch_labels in test_ds:
        predictions = model.predict(batch_images, verbose=0)
        predicted_labels = np.argmax(predictions, axis=1)

        y_true.extend(batch_labels.numpy())
        y_pred.extend(predicted_labels)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    print("\n=== Evaluation Results ===")
    print(f"Model     : {model_filename}")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)

    # Increase font sizes significantly for maximum readability
    plt.rcParams.update({'font.size': 18})
    
    # Shorten class names for better plot legibility
    short_names = [name.replace("Tomato_", "").replace("_", " ") for name in class_names]

    fig, ax = plt.subplots(figsize=(14, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=short_names)
    
    # Plot with much larger text for numbers inside the matrix
    disp.plot(cmap="Blues", xticks_rotation=45, values_format="d", ax=ax, text_kw={"size": 18, "fontweight": "bold"})
    
    ax.set_title(f"Confusion Matrix - {figure_prefix}", pad=30, fontsize=24, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=20, labelpad=20)
    ax.set_ylabel("True Label", fontsize=20, labelpad=20)
    
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    
    cm_path = FIGURES_DIR / f"{figure_prefix}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to: {cm_path}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "class_names": class_names,
        "confusion_matrix_path": str(cm_path),
    }


if __name__ == "__main__":
    model_filename = FINAL_MODEL_FILENAME
    figure_prefix = "baseline"

    if len(sys.argv) > 1:
        model_filename = sys.argv[1]
    if len(sys.argv) > 2:
        figure_prefix = sys.argv[2]

    evaluate_model(model_filename=model_filename, figure_prefix=figure_prefix)
