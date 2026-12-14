# Computer Vision Applications

## Task 0: Prepare the detection dataset

This script converts Pascal VOC 2012 annotations into YOLO detection
labels for person (0), car (1), and bicycle (2). The course sample lists
determine which images go into the training and validation splits.

With Pascal VOC 2012 extracted and both sample lists in this directory, run:

```bash
python3 0-prep_data.py \
  "$HOME/voc-data/VOCdevkit/VOC2012" \
  train_samples.txt \
  val_samples.txt
```

The script writes the images, labels, and configuration to
`datasets/detection/`.
