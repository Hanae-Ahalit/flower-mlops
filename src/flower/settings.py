"""Application settings, read from environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings of the web app.

    Attributes:
        model_path: Local location of the trained .keras model.
        class_names_path: Local location of the JSON file with the class names.
        max_upload_mb: Maximum size of an uploaded image in megabytes.
        hf_repo_id: Hugging Face repo to download the model from when it is
            not found locally. Empty means no download.
        hf_model_file: File name of the model inside the Hugging Face repo.
        hf_classes_file: File name of the class names inside the repo.
    """

    model_path: str
    class_names_path: str
    max_upload_mb: int
    hf_repo_id: str
    hf_model_file: str
    hf_classes_file: str


def get_settings() -> Settings:
    """Read the settings from environment variables, with local defaults."""
    return Settings(
        model_path=os.getenv("MODEL_PATH", "models/flower_model.keras"),
        class_names_path=os.getenv("CLASS_NAMES_PATH", "models/class_names.json"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "5")),
        hf_repo_id=os.getenv("HF_REPO_ID", ""),
        hf_model_file=os.getenv("HF_MODEL_FILE", "flower_model.keras"),
        hf_classes_file=os.getenv("HF_CLASSES_FILE", "class_names.json"),
    )
