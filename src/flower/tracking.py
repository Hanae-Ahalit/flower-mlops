"""Helpers for MLflow experiment tracking."""

import mlflow
from omegaconf import DictConfig, OmegaConf


def setup_tracking(tracking_uri: str, experiment_name: str) -> None:
    """Point MLflow to the local database and select the experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def flatten_config(cfg: DictConfig) -> dict:
    """Turn the nested Hydra config into flat keys like 'train.epochs'."""
    flat = {}

    def walk(node, prefix):
        for key, value in node.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                walk(value, name)
            else:
                flat[name] = value

    walk(OmegaConf.to_container(cfg, resolve=True), "")
    return flat


def log_history(history) -> None:
    """Log every per-epoch metric of a Keras History object to MLflow."""
    for metric_name, values in history.history.items():
        for epoch, value in enumerate(values):
            mlflow.log_metric(metric_name, float(value), step=epoch)