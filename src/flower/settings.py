"""Application settings, read from environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings of the web app.

    Attributes:
        model_path: Location of the trained .keras model.
        class_names_path: Location of the JSON file with the class names.
        max_upload_mb: Maximum size of an uploaded image in megabytes.
    """

    model_path: str
    class_names_path: str
    max_upload_mb: int


def get_settings() -> Settings:
    """Read the settings from environment variables, with local defaults."""
    return Settings(
        model_path=os.getenv("MODEL_PATH", "models/flower_model.keras"),
        class_names_path=os.getenv("CLASS_NAMES_PATH", "models/class_names.json"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "5")),
    )
