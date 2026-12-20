"""Tests for the FastAPI app, using a tiny fake model."""

import pytest
from fastapi.testclient import TestClient

from flower_web import create_app


@pytest.fixture
def env(fake_model_files, monkeypatch):
    """Point the app to the fake model through environment variables."""
    model_path, classes_path = fake_model_files
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("CLASS_NAMES_PATH", str(classes_path))
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)


@pytest.fixture
def client(env):
    """Start a test client; the context manager runs the model-loading startup."""
    with TestClient(create_app()) as test_client:
        yield test_client


def test_health(client):
    """The health endpoint reports that the model is loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_index_page(client):
    """The upload page is served as HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Flower classifier" in response.text


def test_predict_valid_image(client, image_bytes):
    """A valid image returns a flower, a confidence and all probabilities."""
    files = {"file": ("rose.jpg", image_bytes, "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["flower"] in {"daisy", "dandelion", "roses", "sunflowers", "tulips"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["probabilities"]) == 5


def test_predict_invalid_file(client):
    """A file that is not an image gives a clear 400 error."""
    files = {"file": ("notes.jpg", b"not an image", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"]


def test_predict_without_file(client):
    """A request without a file is rejected by validation."""
    assert client.post("/predict").status_code == 422


def test_predict_too_large(env, monkeypatch):
    """Uploads above the size limit give a 413 error."""
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    with TestClient(create_app()) as client:
        big = b"0" * (1024 * 1024 + 10)
        response = client.post("/predict", files={"file": ("big.jpg", big)})
    assert response.status_code == 413
