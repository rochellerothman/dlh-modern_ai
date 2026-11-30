#!/usr/bin/env python3
"""Select the final backbone layers for transfer learning fine-tuning."""


def unfreeze_top_layers(model, n_layers):
    """Set the trainability of the last n_layers of the backbone."""
    backbone = next(
        (layer for layer in model.layers if hasattr(layer, "layers")),
        model,
    )
    count = min(max(n_layers, 0), len(backbone.layers))
    first_trainable = len(backbone.layers) - count

    if backbone is model:
        backbone.trainable = count > 0

    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= first_trainable
