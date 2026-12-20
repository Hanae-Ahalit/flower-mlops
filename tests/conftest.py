"""Shared fixtures for the test suite."""

import io
import json

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
IMG_SIZE = 32


def make_image_bytes(size=(64, 48), fmt="JPEG", color=(200, 30, 30)) -> bytes:
    """Create the bytes of a small plain-colour image."""
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def make_simple_model() -> keras.Model:
    """Build a tiny 5-class model with the same input contract as the real one."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = layers.Flatten()(x)
    outputs = layers.Dense(5, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


@pytest.fixture
def image_bytes() -> bytes:
    """Bytes of a valid JPEG image."""
    return make_image_bytes()


@pytest.fixture
def simple_model() -> keras.Model:
    """Return a tiny compiled model."""
    return make_simple_model()


@pytest.fixture
def tiny_dataset() -> tf.data.Dataset:
    """Return a small unshuffled labelled dataset with all 5 classes."""
    rng = np.random.RandomState(0)
    images = rng.uniform(0, 255, (16, IMG_SIZE, IMG_SIZE, 3)).astype("float32")
    labels = np.arange(16) % 5
    return tf.data.Dataset.from_tensor_slices((images, labels)).batch(4)


@pytest.fixture(scope="session")
def fake_model_files(tmp_path_factory):
    """Save a tiny model and class names to disk, as the web app expects."""
    folder = tmp_path_factory.mktemp("fake_model")
    model_path = folder / "model.keras"
    classes_path = folder / "class_names.json"
    make_simple_model().save(model_path)
    classes_path.write_text(json.dumps(CLASS_NAMES))
    return model_path, classes_path


@pytest.fixture
def no_pretrained_weights(monkeypatch):
    """Make MobileNetV2 start with random weights, so no download is needed."""
    original = keras.applications.MobileNetV2

    def without_weights(**kwargs):
        kwargs["weights"] = None
        return original(**kwargs)

    monkeypatch.setattr(keras.applications, "MobileNetV2", without_weights)
