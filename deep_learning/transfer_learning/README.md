#!/usr/bin/env python3
# Transfer Learning for Computer Vision

## Task 0. Frozen Feature Extractor

`build_feature_extractor()` loads ImageNet-pretrained MobileNetV2 without
its classification head, freezes the backbone, and applies global average
pooling. Input batches have shape `(N, 224, 224, 3)`. The model returns one
1,280-element feature vector per image.
