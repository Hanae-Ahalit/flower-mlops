"""Training entry point: load data, train, evaluate, log to MLflow, save."""

import hydra
import matplotlib.pyplot as plt
import mlflow
import tensorflow as tf
from omegaconf import DictConfig

from flower.data import load_datasets
from flower.evaluation import (
    collect_predictions,
    make_classification_report,
    plot_confusion_matrix,
    plot_history,
)
from flower.model import build_model, evaluate_model, save_model, train_model
from flower.tracking import flatten_config, log_history, setup_tracking


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train the flower classifier and log everything to MLflow."""
    tf.keras.utils.set_random_seed(cfg.seed)
    setup_tracking(cfg.tracking.tracking_uri, cfg.tracking.experiment_name)

    train_set, val_set, test_set, class_names = load_datasets(
        cfg.data.split_dir,
        cfg.data.height,
        cfg.data.width,
        cfg.data.batch_size,
        cfg.seed,
    )
    train_set = train_set.prefetch(tf.data.AUTOTUNE)
    val_set = val_set.prefetch(tf.data.AUTOTUNE)

    with mlflow.start_run(run_name=cfg.tracking.run_name):
        mlflow.log_params(flatten_config(cfg))

        model = build_model(
            cfg.data.height,
            cfg.data.width,
            cfg.model.num_classes,
            cfg.model.dense_units,
            cfg.model.dropout,
            cfg.train.learning_rate,
        )
        history = train_model(
            model, train_set, val_set, cfg.train.epochs, cfg.train.patience
        )
        log_history(history)
        mlflow.log_metric("epochs_run", len(history.history["loss"]))

        val_result = evaluate_model(model, val_set)
        test_result = evaluate_model(model, test_set)
        mlflow.log_metrics(
            {
                "final_val_accuracy": val_result["accuracy"],
                "final_val_loss": val_result["loss"],
                "test_accuracy": test_result["accuracy"],
                "test_loss": test_result["loss"],
            }
        )
        print(f"Validation accuracy: {val_result['accuracy']:.3f}")
        print(f"Test accuracy:       {test_result['accuracy']:.3f}")

        y_true, y_pred = collect_predictions(model, test_set)
        mlflow.log_dict(
            make_classification_report(y_true, y_pred, class_names),
            "classification_report.json",
        )
        for name, fig in {
            "confusion_matrix.png": plot_confusion_matrix(y_true, y_pred, class_names),
            "training_curves.png": plot_history(history),
        }.items():
            mlflow.log_figure(fig, name)
            plt.close(fig)

        save_model(
            model, class_names, cfg.train.model_path, cfg.train.class_names_path
        )
        mlflow.log_artifact(cfg.train.model_path)
        mlflow.log_artifact(cfg.train.class_names_path)


if __name__ == "__main__":
    main()