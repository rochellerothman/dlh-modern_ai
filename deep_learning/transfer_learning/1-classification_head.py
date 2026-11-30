#!/usr/bin/env python3
"""Attach a classification head to a pooled feature extractor."""

from tensorflow import keras


def add_classification_head(base_model, num_classes):
    """Return a model that predicts probabilities for num_classes classes."""
    hidden = keras.layers.Dense(128, activation="relu")(base_model.output)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(hidden)
    return keras.Model(inputs=base_model.inputs, outputs=outputs)
