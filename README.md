<h1 align="center">Semantic Segmentation of Urban Road Scenes<br>with a ResNet + U-Net Encoder-Decoder</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/Dataset-CamVid-2E8B57">
  <img src="https://img.shields.io/badge/Task-Semantic%20Segmentation-6A5ACD">
</p>

<p align="center">
  <b>SAKLY Akram</b> &nbsp;·&nbsp; <b>GARBAA CHTIOUI Oussama</b><br>
  Master VIBOT M2 - University of Burgundy<br>
  Machine Learning & Deep Learning - Final Project
</p>

<p align="center">
  <a href="report/report.pdf"><b>Report (PDF)</b></a> ·
  <a href="report/main.tex">LaTeX source</a> ·
  <a href="results/metrics.md">Full metrics</a>
</p>

<p align="center">
  <img src="results/qualitative.png" width="90%">
</p>

---

## Key results

On the CamVid **test set (233 images)**, 11 classes:

| Model | Pretrained | Params | mIoU | Pixel acc. | Road IoU | Road F1 | FPS |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **RSNet** (ours, from scratch) | - | 5.0 M | 52.6 | 82.5 | **90.9** | **95.2** | **73** |
| **ResNet34-UNet** | ImageNet | 24.4 M | **63.0** | **88.5** | 90.5 | 95.0 | 65 |

- **Drivable road:** both models reach about **91 % IoU / 95 % F1**. The light RSNet, trained from scratch, is enough for road detection and is the fastest.
- **Full scene (11 classes):** the pretrained ResNet34-UNet gains **+10.4 mIoU**, mostly on small and rare classes (sign, pedestrian, bicyclist, car).

## Contents

- [Problem](#problem)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [References](#references)

## Problem

To move safely, an autonomous car or a mobile robot must understand every pixel of its camera image: where the road is, and where the cars, pedestrians, cyclists, poles and signs are. This task is called **semantic segmentation**.

For navigation, the most important output is the **drivable road**. The other classes still matter for safety. Two things make the task hard:

- **Few training images:** only 367 labelled images are available for training.
- **Unbalanced classes:** road, sky and building cover most of the pixels, while thin or rare objects (pole, sign, bicyclist) cover only a few percent.

## Dataset

**CamVid** (Cambridge-driving Labeled Video Database), SegNet version:

| | Train | Validation | Test |
|---|:-:|:-:|:-:|
| Images (480×360) | 367 | 101 | 233 |

There are 11 classes: Sky, Building, Pole, Road, Sidewalk, Tree, SignSymbol, Fence, Car, Pedestrian and Bicyclist. A 12th label (void) is ignored in the loss and in the metrics.

<p align="center">
  <img src="report/figures/dataset_examples.png" width="85%"><br>
  <img src="report/figures/class_balance.png" width="70%">
</p>

## Method

Our approach merges two well-known architectures:

- **ResNet:** a residual encoder. Its skip-add connections let it go deep without vanishing gradients, and it extracts strong features.
- **U-Net:** a decoder that upsamples step by step. It concatenates the encoder features through **skip connections** to recover the fine details lost by downsampling.

### Pipeline

<p align="center"><img src="report/figures/pipeline.png" width="95%"></p>

1. **Data loading and augmentation:** random scale, crop, horizontal flip and color jitter.
2. **Class weighting:** median-frequency balancing, to give more weight to rare classes.
3. **Training:**
   - weighted cross-entropy (void ignored);
   - AdamW;
   - linear warm-up followed by poly learning-rate decay;
   - mixed precision, 100 epochs;
   - the checkpoint with the **best validation mIoU** is kept.
4. **Evaluation:**
   - mIoU, pixel accuracy, mean class accuracy and per-class IoU;
   - road vs non-road metrics (IoU, precision, recall, F1);
   - inference speed (FPS).

### RSNet: ResNet-U-Net built from scratch (5.0 M parameters)

RSNet is our own model, trained from random weights. It has three parts:

- **Encoder:** residual blocks with **squeeze-and-excitation (SE)** channel attention.
- **Bottleneck:** a **dilated context module**, which enlarges the receptive field without losing resolution.
- **Decoder:** a U-Net decoder with skip connections at every scale.

<p align="center"><img src="report/figures/arch_rsnet.png" width="95%"></p>
<p align="center"><img src="report/figures/blocks.png" width="80%"></p>

### ResNet34-UNet: pretrained encoder (24.4 M parameters)

A U-Net decoder on top of a **ResNet-34 encoder pretrained on ImageNet**, built with `segmentation_models_pytorch`.

<p align="center"><img src="report/figures/arch_unet_r34.png" width="95%"></p>

## Results

### 11-class segmentation (test set)

| Model | mIoU | Pixel acc. | Mean class acc. | FPS (360×480) |
|---|:-:|:-:|:-:|:-:|
| RSNet | 52.6 | 82.5 | 77.1 | **73** |
| ResNet34-UNet | **63.0** | **88.5** | **80.4** | 65 |

### Drivable road vs non-road (test set)

| Model | Road IoU | Non-road IoU | Precision | Recall | F1 |
|---|:-:|:-:|:-:|:-:|:-:|
| RSNet | **90.9** | **96.6** | **97.0** | 93.5 | **95.2** |
| ResNet34-UNet | 90.5 | 96.4 | 95.4 | **94.7** | 95.0 |

### Per-class IoU (%, test set)

| Model | Sky | Building | Pole | Road | Sidewalk | Tree | Sign | Fence | Car | Ped. | Bicyclist |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| RSNet | 88.9 | 61.4 | 19.4 | **90.9** | **73.8** | 65.7 | 19.3 | 19.2 | 71.8 | 31.6 | 36.3 |
| ResNet34-UNet | **89.6** | **78.6** | **29.3** | 90.5 | 71.8 | **73.3** | **39.2** | **33.7** | **86.6** | **48.3** | **52.5** |

<p align="center"><img src="results/per_class_iou.png" width="85%"></p>

### Validation vs test

| Model | Split | mIoU | Pixel acc. | Road IoU |
|---|---|:-:|:-:|:-:|
| RSNet | Validation | 65.4 | 90.7 | 95.9 |
| RSNet | Test | 52.6 | 82.5 | 90.9 |
| ResNet34-UNet | Validation | 72.2 | 92.8 | 94.6 |
| ResNet34-UNet | Test | 63.0 | 88.5 | 90.5 |

### Training curves

<p align="center"><img src="results/training_curves.png" width="90%"></p>

### Drivable-road prediction (RSNet)

<p align="center"><img src="results/drivable_rsnet.png" width="90%"></p>

### Confusion matrices (test set)

| RSNet | ResNet34-UNet |
|:-:|:-:|
| <img src="results/confusion_rsnet.png"> | <img src="results/confusion_unet_r34.png"> |

### Discussion

- **Road:** the two models are almost equal. The road is large and has a regular texture, so 5 M parameters trained from scratch are enough. RSNet is 5× smaller and about 12 % faster.
- **Small and rare classes:** ImageNet pretraining makes the biggest difference here:
  - SignSymbol: +19.9 IoU;
  - Pedestrian: +16.7 IoU;
  - Bicyclist: +16.2 IoU;
  - Car: +14.8 IoU.

  With only 367 training images, features learned on a large dataset are very valuable.
- **Thin structures:** pole, fence and sign stay the hardest classes for both models.
- **Validation vs test gap:** test scores are lower than validation scores (about 9 to 13 mIoU). The test images come from different video sequences than the training ones, so the models must generalise to new scenes.

## Repository structure

```
.
├── main.py            # full pipeline: train both models + evaluate
├── common.py          # paths, dataset, augmentation, class weights, metrics
├── models.py          # RSNet and ResNet34-UNet
├── train.py           # training of one model
├── evaluate.py        # evaluation, tables and figures
├── requirements.txt
├── results/           # metrics (md / csv) and result figures
├── runs/              # training history and config of each model
└── report/            # LaTeX report, compiled PDF, figures, diagram script
```

## Getting started

```bash
# 1. install PyTorch with CUDA first (https://pytorch.org), then:
pip install -r requirements.txt

# 2. download CamVid (SegNet version) into data/CamVid
#    data/CamVid/{train, trainannot, val, valannot, test, testannot}

# 3. run the full pipeline
python main.py                  # train both models then evaluate
python main.py --skip-training  # only evaluate saved checkpoints

# or step by step
python train.py --model rsnet
python train.py --model unet_r34
python evaluate.py
```

Checkpoints are saved to `runs/<model>/best.pt`, and tables and figures to `results/`.

## References

1. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
2. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
3. J. Hu, L. Shen, G. Sun. *Squeeze-and-Excitation Networks.* CVPR 2018.
4. G. J. Brostow, J. Fauqueur, R. Cipolla. *Semantic Object Classes in Video: A High-Definition Ground Truth Database.* Pattern Recognition Letters, 2009.
5. V. Badrinarayanan, A. Kendall, R. Cipolla. *SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation.* TPAMI 2017.
