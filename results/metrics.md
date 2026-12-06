## Validation vs Test (best checkpoint of each model)

| Model | Split | mIoU | Pixel acc | Mean class acc | Road IoU | Road F1 |
|---|---|---|---|---|---|---|
| RSNet | Validation (101 img) | 65.4 | 90.7 | 86.0 | 95.9 | 97.9 |
| RSNet | Test (233 img) | 52.6 | 82.5 | 77.1 | 90.9 | 95.2 |
| ResNet34-UNet | Validation (101 img) | 72.2 | 92.8 | 88.1 | 94.6 | 97.2 |
| ResNet34-UNet | Test (233 img) | 63.0 | 88.5 | 80.4 | 90.5 | 95.0 |

## Test set (233 images) - 11-class segmentation

| Model | Pretrained | Params (M) | mIoU | Pixel acc | Mean class acc | FPS (360x480) |
|---|---|---|---|---|---|---|
| RSNet | none | 5.00 | 52.6 | 82.5 | 77.1 | 73 |
| ResNet34-UNet | ImageNet | 24.44 | 63.0 | 88.5 | 80.4 | 65 |

## Drivable road vs non-road (derived from the 11-class output)

| Model | Road IoU | Non-road IoU | Road precision | Road recall | Road F1 |
|---|---|---|---|---|---|
| RSNet | 90.9 | 96.6 | 97.0 | 93.5 | 95.2 |
| ResNet34-UNet | 90.5 | 96.4 | 95.4 | 94.7 | 95.0 |

## Per-class IoU (%) on the test set

| Model | Sky | Building | Pole | Road | Sidewalk | Tree | SignSymbol | Fence | Car | Pedestrian | Bicyclist |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RSNet | 88.9 | 61.4 | 19.4 | 90.9 | 73.8 | 65.7 | 19.3 | 19.2 | 71.8 | 31.6 | 36.3 |
| ResNet34-UNet | 89.6 | 78.6 | 29.3 | 90.5 | 71.8 | 73.3 | 39.2 | 33.7 | 86.6 | 48.3 | 52.5 |