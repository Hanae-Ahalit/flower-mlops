"""Tests for the inference helpers."""

import numpy as np
import pytest

from flower import predict

CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]


def test_preprocess_image_shape(image_bytes):
    """An uploaded image becomes a (1, h, w, 3) float batch in the 0-255 range."""
    batch = predict.preprocess_image(image_bytes, 32, 32)
    assert batch.shape == (1, 32, 32, 3)
    assert batch.dtype == np.float32
    assert 0 <= batch.min() and batch.max() <= 255


def test_preprocess_rejects_invalid_bytes():
    """Bytes that are not an image raise a ValueError."""
    with pytest.raises(ValueError):
        predict.preprocess_image(b"this is not an image", 32, 32)


def test_load_model_and_classes(fake_model_files):
    """The model and the class names load from disk."""
    model, class_names = predict.load_model_and_classes(*map(str, fake_model_files))
    assert class_names == CLASSES
    assert model.output_shape == (None, 5)


def test_predict_image(simple_model, image_bytes):
    """The prediction has a known flower and probabilities that sum to 1."""
    result = predict.predict_image(simple_model, CLASSES, image_bytes)
    assert result["flower"] in CLASSES
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == set(CLASSES)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
