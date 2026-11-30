#!/usr/bin/env python3
"""Select the final backbone layers for transfer learning fine-tuning."""

from tensorflow import keras


def unfreeze_top_layers(model, n_layers):
    """Make only the last n_layers of the backbone trainable in place."""
    backbone = next(
        (layer for layer in model.layers if isinstance(layer, keras.Model)),
        model,
    )
    count = min(max(n_layers, 0), len(backbone.layers))
    first_trainable = len(backbone.layers) - count

    backbone.trainable = count > 0
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= first_trainable
