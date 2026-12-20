"""Tests for the environment-based settings."""

from flower.settings import get_settings


def test_defaults(monkeypatch):
    """Without environment variables the local defaults are used."""
    for name in ("MODEL_PATH", "CLASS_NAMES_PATH", "MAX_UPLOAD_MB"):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert settings.model_path == "models/flower_model.keras"
    assert settings.class_names_path == "models/class_names.json"
    assert settings.max_upload_mb == 5


def test_environment_overrides(monkeypatch):
    """Environment variables override the defaults."""
    monkeypatch.setenv("MODEL_PATH", "/data/m.keras")
    monkeypatch.setenv("MAX_UPLOAD_MB", "2")
    settings = get_settings()
    assert settings.model_path == "/data/m.keras"
    assert settings.max_upload_mb == 2
