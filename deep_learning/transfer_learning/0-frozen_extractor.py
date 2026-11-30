#!/usr/bin/env python3
"""Build a frozen MobileNetV2 feature extractor for RGB images."""

from tensorflow import keras


def build_feature_extractor():
    """Return a frozen ImageNet backbone with global average pooling."""
    backbone = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(224, 224, 3))
    feature_maps = backbone(inputs, training=False)
    features = keras.layers.GlobalAveragePooling2D()(feature_maps)
    extractor = keras.Model(inputs=inputs, outputs=features)
    extractor.layers[0].trainable = False
    return extractor
