"""Extra model evaluation: predictions, confusion matrix, per-class report, curves."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402


def collect_predictions(model, dataset):
    """Return true labels and predicted labels for a dataset.

    The dataset must not be shuffled, otherwise labels and predictions
    would not line up.
    """
    y_true = np.concatenate([labels.numpy() for _, labels in dataset])
    y_pred = model.predict(dataset, verbose=0).argmax(axis=1)
    return y_true, y_pred


def make_classification_report(y_true, y_pred, class_names: list) -> dict:
    """Return precision, recall and F1 per class as a dictionary."""
    return classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )


def plot_confusion_matrix(y_true, y_pred, class_names: list):
    """Draw the confusion matrix as a matplotlib figure."""
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, matrix[i, j], ha="center", va="center")
    fig.tight_layout()
    return fig


def plot_history(history: dict):
    """Draw training and validation loss/accuracy curves from a metrics dict."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("loss", "val_loss"):
        ax_loss.plot(history[key], label=key)
    for key in ("accuracy", "val_accuracy"):
        ax_acc.plot(history[key], label=key)
    ax_loss.set_title("Loss")
    ax_acc.set_title("Accuracy")
    ax_loss.set_xlabel("Epoch")
    ax_acc.set_xlabel("Epoch")
    ax_loss.legend()
    ax_acc.legend()
    fig.tight_layout()
    return fig
