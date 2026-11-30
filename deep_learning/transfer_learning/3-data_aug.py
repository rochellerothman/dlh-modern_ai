#!/usr/bin/env python3
"""Build a seeded image augmentation pipeline for transfer learning."""

from tensorflow import keras


def build_data_augmentation():
    """Return a Sequential model that augments images during training."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=42),
        keras.layers.RandomRotation(0.15, seed=42),
        keras.layers.RandomZoom(0.15, seed=42),
        keras.layers.RandomContrast(0.1, seed=42),
    ])
