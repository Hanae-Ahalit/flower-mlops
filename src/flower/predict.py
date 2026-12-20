"""Inference helpers: load the model and predict the flower in an image."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from huggingface_hub import hf_hub_download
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


def resolve_model_files(
    model_path: str,
    class_names_path: str,
    repo_id: str = "",
    model_file: str = "flower_model.keras",
    classes_file: str = "class_names.json",
) -> tuple:
    """Find the model files locally, or download them from Hugging Face.

    Args:
        model_path: Local path of the .keras model.
        class_names_path: Local path of the class names JSON.
        repo_id: Hugging Face repo, for example "user/flower-classifier".
        model_file: Name of the model file in the repo.
        classes_file: Name of the class names file in the repo.

    Returns:
        Tuple (model_path, class_names_path) of files that exist on disk.

    Raises:
        FileNotFoundError: If the files are missing and no repo is configured.
    """

    if Path(model_path).exists() and Path(class_names_path).exists():
        return model_path, class_names_path
    if not repo_id:
        raise FileNotFoundError(
            f"Model not found at {model_path} and HF_REPO_ID is not set."
        )
    return (
        hf_hub_download(repo_id=repo_id, filename=model_file),
        hf_hub_download(repo_id=repo_id, filename=classes_file),
    )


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
