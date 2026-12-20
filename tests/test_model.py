"""Tests for model building, training, fine-tuning and saving."""

import json

import pytest
from tensorflow import keras
from tensorflow.keras import layers

from flower import model as flower_model

SIZE = 32


@pytest.fixture
def tiny_model(no_pretrained_weights):
    """Build the real architecture with a small input and random weights."""
    return flower_model.build_model(SIZE, SIZE, 5, 8, 0.3, 0.001)


def test_build_model_output_shape(tiny_model):
    """The model maps a 32x32 RGB image to 5 class probabilities."""
    assert tiny_model.output_shape == (None, 5)
    assert tiny_model.input_shape == (None, SIZE, SIZE, 3)


def test_backbone_is_frozen(tiny_model):
    """Only the two dense layers are trainable before fine-tuning."""
    assert not tiny_model.get_layer("backbone").trainable
    assert len(tiny_model.trainable_weights) == 4


def test_unfreeze_top_layers(tiny_model):
    """Fine-tuning unfreezes only top layers and keeps BatchNorm frozen."""
    flower_model.unfreeze_top_layers(tiny_model, 10, 1e-5)
    backbone = tiny_model.get_layer("backbone")
    assert len(backbone.trainable_weights) > 0
    assert all(not layer.trainable for layer in backbone.layers[:-10])
    top_batchnorms = [
        layer
        for layer in backbone.layers[-10:]
        if isinstance(layer, layers.BatchNormalization)
    ]
    assert all(not layer.trainable for layer in top_batchnorms)
    assert float(tiny_model.optimizer.learning_rate) == pytest.approx(1e-5)


def test_build_callbacks():
    """Early stopping monitors validation loss and restores the best weights."""
    callback = flower_model.build_callbacks(3)[0]
    assert isinstance(callback, keras.callbacks.EarlyStopping)
    assert callback.patience == 3
    assert callback.restore_best_weights


def test_train_and_evaluate(tiny_model, tiny_dataset):
    """Training returns a history, evaluation returns loss and accuracy."""
    history = flower_model.train_model(
        tiny_model, tiny_dataset, tiny_dataset, epochs=1, patience=1
    )
    assert "val_loss" in history.history
    result = flower_model.evaluate_model(tiny_model, tiny_dataset)
    assert set(result) == {"loss", "accuracy"}
    assert 0.0 <= result["accuracy"] <= 1.0


def test_save_model(tiny_model, tmp_path):
    """The model and the class names are written to disk."""
    model_path = tmp_path / "out" / "model.keras"
    classes_path = tmp_path / "out" / "classes.json"
    flower_model.save_model(tiny_model, ["a", "b"], str(model_path), str(classes_path))
    assert model_path.exists()
    assert json.loads(classes_path.read_text()) == ["a", "b"]
