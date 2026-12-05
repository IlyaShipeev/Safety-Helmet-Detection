# Completed experiment records

Selected by validation: `colab_resnet50_800_B4`. Test metrics exist only for that model.
Configs are historical records, not evidence that every factor was controlled.

Each directory contains the actual run configuration, epoch history and compact
metrics. Large checkpoints and prediction tensors are not distributed here.

| Directory | Experiment |
|---|---|
| colab_resnet50_800_B4 | ResNet50, 800/1333, augmentation |
| colab_resnet50_b4_v2 | ResNet50, 480/640 |
| ssd | SSD300 VGG16 |
| colab_augmentations_fast_b4 | MobileNetV3 with augmentation |
| baseline | MobileNetV3 baseline |

Open [final comparison](../notebooks/07_finalize.ipynb) to read these files without
loading the dataset or weights. See the [project README](../README.md) for methodology.
Historical config keys are preserved: SSD uses fixed 300-pixel resizing regardless
of the generic image_size keys. Test must not be used for further model selection.
