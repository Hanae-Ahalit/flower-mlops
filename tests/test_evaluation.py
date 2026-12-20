"""Tests for the extra evaluation: predictions, report and plots."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from flower import evaluation

CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]


def test_collect_predictions(simple_model, tiny_dataset):
    """True and predicted labels line up, one per image."""
    y_true, y_pred = evaluation.collect_predictions(simple_model, tiny_dataset)
    assert len(y_true) == len(y_pred) == 16
    assert set(y_pred) <= set(range(5))


def test_classification_report():
    """The report has precision, recall and F1 for every class."""
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 4, 0, 1, 2, 4, 4])
    report = evaluation.make_classification_report(y_true, y_pred, CLASSES)
    assert set(CLASSES) <= set(report)
    assert report["daisy"]["recall"] == 1.0
    assert report["accuracy"] == 0.9


def test_plot_confusion_matrix():
    """The confusion matrix is drawn as a matplotlib figure."""
    y_true = np.array([0, 1, 2, 3, 4])
    fig = evaluation.plot_confusion_matrix(y_true, y_true, CLASSES)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_history():
    """The training curves figure has a loss and an accuracy panel."""
    history = {
        "loss": [1.0, 0.5],
        "val_loss": [1.1, 0.7],
        "accuracy": [0.5, 0.8],
        "val_accuracy": [0.4, 0.7],
    }
    fig = evaluation.plot_history(history)
    assert len(fig.axes) == 2
    plt.close(fig)
