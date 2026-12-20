"""Tests for the MLflow helpers."""

import mlflow
from mlflow import MlflowClient
from omegaconf import OmegaConf

from flower import tracking


def test_flatten_config():
    """Nested config keys become dotted parameter names."""
    cfg = OmegaConf.create({"seed": 1, "train": {"epochs": 3, "lr": 0.1}})
    assert tracking.flatten_config(cfg) == {
        "seed": 1,
        "train.epochs": 3,
        "train.lr": 0.1,
    }


def test_setup_tracking_and_log_history(tmp_path):
    """Per-epoch metrics are stored in a local MLflow database."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    tracking.setup_tracking(uri, "test-experiment")
    with mlflow.start_run() as run:
        tracking.log_history({"loss": [1.0, 0.5, 0.25]})
    history = MlflowClient(uri).get_metric_history(run.info.run_id, "loss")
    assert [metric.value for metric in history] == [1.0, 0.5, 0.25]
