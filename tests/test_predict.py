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


def test_resolve_uses_local_files(fake_model_files):
    """Existing local files are used and nothing is downloaded."""
    model_path, classes_path = map(str, fake_model_files)
    result = predict.resolve_model_files(model_path, classes_path, "user/repo")
    assert result == (model_path, classes_path)


def test_resolve_downloads_when_missing(tmp_path, monkeypatch):
    """Missing local files are downloaded from the Hugging Face repo."""
    calls = []

    def fake_download(repo_id, filename):
        calls.append((repo_id, filename))
        return f"/cache/{filename}"

    monkeypatch.setattr(predict, "hf_hub_download", fake_download)
    result = predict.resolve_model_files(
        str(tmp_path / "no.keras"), str(tmp_path / "no.json"), "user/repo"
    )
    assert result == ("/cache/flower_model.keras", "/cache/class_names.json")
    assert calls == [
        ("user/repo", "flower_model.keras"),
        ("user/repo", "class_names.json"),
    ]


def test_resolve_raises_without_repo(tmp_path):
    """Missing files and no repo configured give a clear error."""
    with pytest.raises(FileNotFoundError):
        predict.resolve_model_files(
            str(tmp_path / "no.keras"), str(tmp_path / "no.json")
        )
