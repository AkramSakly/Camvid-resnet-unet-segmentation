# Semantic segmentation of urban road scenes on CamVid with a ResNet + U-Net encoder-decoder

Machine Learning & Deep Learning final project - Master VIBOT M2, University of Burgundy - SAKLY Akram, GARBAA CHTIOUI Oussama

The compiled report is in [report/report.pdf](report/report.pdf).

The goal is to label every pixel of a driving image (11 classes) and to get the drivable road for navigation.
The approach merges **ResNet** (residual encoder) and **U-Net** (decoder with skip connections). Two versions are trained:

- **RSNet**: our own small ResNet-U-Net written from scratch (residual blocks, squeeze-and-excitation attention,
  dilated context module), trained from random weights. 5.0 M parameters.
- **ResNet34-UNet**: U-Net with a ResNet-34 encoder pretrained on ImageNet (segmentation_models_pytorch). 24.4 M parameters.

## Files

| File | Content |
|---|---|
| `common.py` | paths, dataset loading, data augmentation, class weights, metrics |
| `models.py` | the two models (RSNet and ResNet34-UNet) |
| `train.py` | training of one model |
| `evaluate.py` | evaluation on validation and test sets, tables and figures |
| `main.py` | full pipeline: training of both models + evaluation |
| `report/` | LaTeX report (`main.tex`) and its figures |

## How to run

1. `pip install -r requirements.txt` (install PyTorch with CUDA from https://pytorch.org first).
2. Download CamVid (SegNet version) and put it in `data/CamVid`
   (folders `train`, `trainannot`, `val`, `valannot`, `test`, `testannot`).
3. Run the pipeline:
   ```
   python main.py                  # train both models then evaluate
   python main.py --skip-training  # only evaluate the saved checkpoints
   ```
   or step by step: `python train.py --model rsnet`, `python train.py --model unet_r34`, `python evaluate.py`.

Trained models go to `runs/<model>/best.pt`, tables and figures to `results/`.

## Results (test set, 233 images)

| Model | Params | mIoU | Pixel acc. | Road IoU | Road F1 |
|---|---|---|---|---|---|
| RSNet (from scratch) | 5.0 M | 52.6 | 82.5 | 90.9 | 95.2 |
| ResNet34-UNet (ImageNet) | 24.4 M | 63.0 | 88.5 | 90.5 | 95.0 |
