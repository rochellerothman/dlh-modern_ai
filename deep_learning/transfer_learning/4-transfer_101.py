#!/usr/bin/env python3
"""Train and save a transfer-learning classifier for Caltech-101."""

import os
from pathlib import Path

import tensorflow as tf
from tensorflow import keras


def train_transfer_model():
    """Train in two phases and save the best validation model as HDF5."""
    seed = 42
    image_size = (224, 224)
    batch_size = 32
    keras.utils.set_random_seed(seed)

    default_dir = Path.home() / "datasets/caltech-101/101_ObjectCategories"
    dataset_dir = Path(os.environ.get("CALTECH101_DIR", str(default_dir)))
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    train, validation = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="both",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )
    class_names = train.class_names
    if len(class_names) != 102 or "BACKGROUND_Google" not in class_names:
        raise ValueError(f"Expected 102 classes, found {len(class_names)}")

    preprocess = keras.applications.efficientnet_v2.preprocess_input

    def prepare(images, labels):
        """Apply the input convention for the pretrained backbone."""
        return preprocess(images), labels

    train = train.map(
        prepare, num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)
    validation = validation.map(
        prepare, num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)

    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=seed),
        keras.layers.RandomRotation(0.10, seed=seed),
        keras.layers.RandomZoom(0.15, seed=seed),
        keras.layers.RandomContrast(0.10, seed=seed),
    ], name="augmentation")

    backbone = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(*image_size, 3),
        include_preprocessing=True,
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(*image_size, 3))
    features = backbone(augmentation(inputs), training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dense(256, activation="relu")(features)
    features = keras.layers.Dropout(0.3)(features)
    outputs = keras.layers.Dense(
        len(class_names), activation="softmax"
    )(features)
    model = keras.Model(inputs, outputs)

    def fit_phase(learning_rate, epochs):
        """Compile with a fresh optimizer and restore the best epoch."""
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model.fit(
            train,
            validation_data=validation,
            epochs=epochs,
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_accuracy",
                    mode="max",
                    patience=4,
                    restore_best_weights=True,
                ),
            ],
        )

    head_history = fit_phase(1e-3, 12)
    head_accuracy = max(head_history.history["val_accuracy"])
    head_weights = model.get_weights()

    backbone.trainable = True
    for layer in backbone.layers[:-40]:
        layer.trainable = False
    for layer in backbone.layers[-40:]:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    tune_history = fit_phase(1e-5, 15)
    tune_accuracy = max(tune_history.history["val_accuracy"])
    if head_accuracy > tune_accuracy:
        backbone.trainable = False
        model.set_weights(head_weights)

    model.save("caltech101_model.h5", include_optimizer=False)
    _, accuracy = model.evaluate(validation, verbose=0)
    print(f"Best head validation accuracy: {head_accuracy:.2%}")
    print(f"Best fine-tuned validation accuracy: {tune_accuracy:.2%}")
    print(f"Saved model validation accuracy: {accuracy:.2%}")
    print("Class index order:", class_names)


if __name__ == "__main__":
    train_transfer_model()
