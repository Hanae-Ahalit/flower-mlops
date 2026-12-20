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
from flower.model import (
    build_model,
    evaluate_model,
    save_model,
    train_model,
    unfreeze_top_layers,
)
from flower.tracking import flatten_config, log_history, setup_tracking


def log_final_results(model, history, test_set, class_names, cfg) -> None:
    """Evaluate on the test set, log plots and report, and save the model.

    Only called for final runs, never during hyperparameter tuning.
    """
    test_result = evaluate_model(model, test_set)
    mlflow.log_metrics(
        {
            "test_accuracy": test_result["accuracy"],
            "test_loss": test_result["loss"],
        }
    )
    print(f"Test accuracy:       {test_result['accuracy']:.3f}")

    y_true, y_pred = collect_predictions(model, test_set)
    mlflow.log_dict(
        make_classification_report(y_true, y_pred, class_names),
        "classification_report.json",
    )
    figures = {
        "confusion_matrix.png": plot_confusion_matrix(y_true, y_pred, class_names),
        "training_curves.png": plot_history(history),
    }
    for name, fig in figures.items():
        mlflow.log_figure(fig, name)
        plt.close(fig)

    save_model(model, class_names, cfg.train.model_path, cfg.train.class_names_path)
    mlflow.log_artifact(cfg.train.model_path)
    mlflow.log_artifact(cfg.train.class_names_path)


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> float:
    """Train the flower classifier, log to MLflow and return validation accuracy.

    The returned value is what the Hydra sweeper maximizes during tuning.
    """
    tf.keras.backend.clear_session()  # fresh state for every sweep trial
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
        # Phase 1: train the new head with the backbone frozen
        head_history = train_model(
            model, train_set, val_set, cfg.train.epochs, cfg.train.patience
        )
        history = {k: list(v) for k, v in head_history.history.items()}
        head_result = evaluate_model(model, val_set)
        mlflow.log_metric("head_val_accuracy", head_result["accuracy"])

        # Phase 2: fine-tune the top backbone layers with a very low learning rate
        if cfg.train.fine_tune:
            unfreeze_top_layers(
                model, cfg.train.fine_tune_layers, cfg.train.fine_tune_learning_rate
            )
            tuned_history = train_model(
                model,
                train_set,
                val_set,
                cfg.train.fine_tune_epochs,
                cfg.train.fine_tune_patience,
            )
            for key, values in tuned_history.history.items():
                history[key] += list(values)

        log_history(history)
        mlflow.log_metric("epochs_run", len(history["loss"]))

        val_result = evaluate_model(model, val_set)
        mlflow.log_metrics(
            {
                "final_val_accuracy": val_result["accuracy"],
                "final_val_loss": val_result["loss"],
            }
        )
        print(f"Validation accuracy: {val_result['accuracy']:.3f}")

        if cfg.train.final:
            log_final_results(model, history, test_set, class_names, cfg)

    return val_result["accuracy"]


if __name__ == "__main__":
    main()
