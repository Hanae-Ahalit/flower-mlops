"""Model code: build, train, evaluate and save the flower classifier."""

import json
from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers


def build_model(
    height: int,
    width: int,
    num_classes: int,
    dense_units: int,
    dropout: float,
    learning_rate: float,
) -> keras.Model:
    """Build and compile a transfer-learning model on top of MobileNetV2.

    The pixel scaling to [-1, 1] is part of the model itself, so the model
    accepts raw 0-255 images. The web app therefore needs no extra
    preprocessing code.

    Args:
        height: Input image height.
        width: Input image width.
        num_classes: Number of flower classes.
        dense_units: Size of the hidden dense layer.
        dropout: Dropout rate after the dense layer.
        learning_rate: Learning rate of the Adam optimizer.

    Returns:
        A compiled Keras model.
    """
    backbone = keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(height, width, 3),
        pooling="avg",
        weights="imagenet",
        name="backbone",
    )

    backbone.trainable = False  # keep the pretrained features frozen

    inputs = keras.Input(shape=(height, width, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = backbone(x, training=False)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="flower_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks(patience: int) -> list:
    """Create the Keras callbacks used during training.

    EarlyStopping stops training when the validation loss has not improved
    for `patience` epochs and restores the weights of the best epoch.
    """
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
    ]


def train_model(model: keras.Model, train_set, val_set, epochs: int, patience: int):
    """Train the model with early stopping and return the Keras History object."""
    return model.fit(
        train_set,
        validation_data=val_set,
        epochs=epochs,
        callbacks=build_callbacks(patience),
    )


def evaluate_model(model: keras.Model, dataset) -> dict:
    """Evaluate the model on a dataset and return loss and accuracy."""
    loss, accuracy = model.evaluate(dataset, verbose=0)
    return {"loss": float(loss), "accuracy": float(accuracy)}


def save_model(
    model: keras.Model, class_names: list, model_path: str, class_names_path: str
) -> None:
    """Save the model and its class names, which the web app needs later."""
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    Path(class_names_path).write_text(json.dumps(class_names))
    print(f"Model saved to {model_path}")


def unfreeze_top_layers(
    model: keras.Model, num_layers: int, learning_rate: float
) -> None:
    """Unfreeze the top layers of the backbone for fine-tuning.

    BatchNormalization layers stay frozen, which keeps fine-tuning stable.
    The model must be recompiled after changing which layers are trainable,
    and a very low learning rate protects the pretrained features.

    Args:
        model: The trained model that contains a layer named "backbone".
        num_layers: Number of backbone layers (counted from the top) to unfreeze.
        learning_rate: Learning rate for the fine-tuning phase.
    """
    backbone = model.get_layer("backbone")
    backbone.trainable = True
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False
    for layer in backbone.layers[-num_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
