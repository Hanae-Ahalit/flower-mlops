"""Inference helpers: load the model and predict the flower in an image."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from tensorflow import keras


def load_model_and_classes(model_path: str, class_names_path: str) -> tuple:
    """Load the trained model and its class names.

    Args:
        model_path: Path to the saved .keras model.
        class_names_path: Path to the JSON list of class names.

    Returns:
        Tuple (model, class_names).
    """
    model = keras.models.load_model(model_path, compile=False)
    class_names = json.loads(Path(class_names_path).read_text())
    return model, class_names


def preprocess_image(data: bytes, height: int, width: int) -> np.ndarray:
    """Turn uploaded image bytes into a model input batch of shape (1, h, w, 3).

    The pixel scaling is part of the model itself, so values stay in 0-255.

    Raises:
        ValueError: If the bytes are not a readable image.
    """
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a valid image.") from error
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(image, dtype="float32"), axis=0)


def predict_image(model: keras.Model, class_names: list, data: bytes) -> dict:
    """Predict the flower type of an image.

    The expected image size is read from the model, so it always matches
    the size used in training.

    Returns:
        Dict with the predicted flower, its confidence and all probabilities.
    """
    _, height, width, _ = model.input_shape
    batch = preprocess_image(data, height, width)
    probabilities = model.predict(batch, verbose=0)[0]
    best = int(np.argmax(probabilities))
    return {
        "flower": class_names[best],
        "confidence": float(probabilities[best]),
        "probabilities": {
            name: float(prob) for name, prob in zip(class_names, probabilities)
        },
    }
