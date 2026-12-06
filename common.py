# common.py
# Everything that is shared by train.py and evaluate.py:
#   - paths and class definitions
#   - CamVid dataset + data augmentation
#   - class weights for the loss
#   - prediction on full images and the metrics (IoU, mIoU, road F1)

import os
import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "CamVid")
RUNS_DIR = os.path.join(PROJECT_DIR, "runs")          # trained models
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")    # tables and figures

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The 11 CamVid classes. Label 11 = "void" (unlabelled pixels), ignored everywhere.
CLASSES = ["Sky", "Building", "Pole", "Road", "Sidewalk", "Tree",
           "SignSymbol", "Fence", "Car", "Pedestrian", "Bicyclist"]
NUM_CLASSES = 11
IGNORE = 11
ROAD = 3

# Standard CamVid colours (RGB), used to draw the label maps. Last one = void (black).
COLORS = np.array([[128, 128, 128], [128, 0, 0], [192, 192, 128], [128, 64, 128],
                   [0, 0, 192], [128, 128, 0], [192, 128, 128], [64, 64, 128],
                   [64, 0, 128], [64, 64, 0], [0, 128, 192], [0, 0, 0]], dtype=np.uint8)

# ImageNet mean / std used to normalise the images (same for both models)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ------------------------------------------------------------------ dataset

def load_split(split):
    """Loads all images and label maps of one split ('train', 'val' or 'test')."""
    files = sorted(glob.glob(os.path.join(DATA_DIR, split, "*.png")))
    if len(files) == 0:
        raise FileNotFoundError("No images found in " + os.path.join(DATA_DIR, split))
    images, labels, names = [], [], []
    for f in files:
        name = os.path.basename(f)
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        lbl = cv2.imread(os.path.join(DATA_DIR, split + "annot", name), cv2.IMREAD_GRAYSCALE)
        images.append(img)
        labels.append(lbl)
        names.append(name[:-4])
    return np.stack(images), np.stack(labels), names


def to_tensor(img):
    """Image (H, W, 3) with values in [0, 1] -> normalised tensor (3, H, W)."""
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1).copy())


class CamVid(torch.utils.data.Dataset):
    def __init__(self, split, train=False, crop=(288, 384)):
        self.X, self.Y, self.names = load_split(split)
        self.train = train      # True -> random data augmentation
        self.crop = crop        # size of the random training crops

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img, lbl = self.X[i], self.Y[i]
        if self.train:
            img, lbl = self.augment(img, lbl)
        else:
            img = img.astype(np.float32) / 255.0
        return to_tensor(img), torch.from_numpy(lbl.astype(np.int64))

    def augment(self, img, lbl):
        # 1) random scale between 0.75 and 1.5
        s = np.random.uniform(0.75, 1.5)
        h, w = img.shape[:2]
        new_h, new_w = int(h * s + 0.5), int(w * s + 0.5)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        lbl = cv2.resize(lbl, (new_w, new_h), interpolation=cv2.INTER_NEAREST)  # nearest: keep integer labels

        # 2) random crop (pad first if the image became smaller than the crop)
        ch, cw = self.crop
        pad_h, pad_w = max(ch - new_h, 0), max(cw - new_w, 0)
        if pad_h > 0 or pad_w > 0:
            img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            lbl = cv2.copyMakeBorder(lbl, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=IGNORE)
        y0 = np.random.randint(0, img.shape[0] - ch + 1)
        x0 = np.random.randint(0, img.shape[1] - cw + 1)
        img = img[y0:y0 + ch, x0:x0 + cw]
        lbl = lbl[y0:y0 + ch, x0:x0 + cw]

        # 3) horizontal flip with probability 0.5
        if np.random.rand() < 0.5:
            img, lbl = img[:, ::-1], lbl[:, ::-1]

        # 4) colour jitter: brightness, contrast, saturation
        img = img.astype(np.float32) / 255.0
        img = img * np.random.uniform(0.7, 1.3)
        mean = img.mean()
        img = (img - mean) * np.random.uniform(0.7, 1.3) + mean
        gray = img.mean(axis=2, keepdims=True)
        img = (img - gray) * np.random.uniform(0.7, 1.3) + gray
        return np.clip(img, 0, 1), np.ascontiguousarray(lbl)


def class_weights(Y):
    """Median-frequency balancing: rare classes get a bigger weight in the loss."""
    freq = np.zeros(NUM_CLASSES)
    for c in range(NUM_CLASSES):
        n_images_with_c = (Y == c).reshape(len(Y), -1).any(axis=1).sum()
        freq[c] = (Y == c).sum() / (n_images_with_c * Y[0].size)
    weights = np.median(freq) / freq
    return torch.tensor(weights, dtype=torch.float32)


# ------------------------------------------------------------------ prediction

@torch.no_grad()
def predict(model, x):
    """Returns the class scores for a batch of images.
    The encoders need a size divisible by 32, so 360 is padded to 384 and the output is cropped back."""
    h, w = x.shape[-2:]
    pad_h, pad_w = (32 - h % 32) % 32, (32 - w % 32) % 32
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        out = model(x)
    return out[..., :h, :w].float()


@torch.no_grad()
def evaluate_dataset(model, dataset, batch_size=4, keep_preds=False):
    """Runs the model on a whole dataset. Returns the confusion matrix (and the predictions if asked)."""
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    preds = []
    for i in range(0, len(dataset), batch_size):
        batch = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]
        x = torch.stack([b[0] for b in batch]).to(device)
        y = torch.stack([b[1] for b in batch]).to(device)
        p = predict(model, x).argmax(dim=1)
        cm += confusion_matrix(p, y)
        if keep_preds:
            preds.append(p.cpu().numpy().astype(np.uint8))
    if keep_preds:
        return cm.cpu().numpy(), np.concatenate(preds)
    return cm.cpu().numpy(), None


# ------------------------------------------------------------------ metrics

def confusion_matrix(pred, gt):
    """cm[true class, predicted class] = number of pixels. Void pixels are ignored."""
    valid = gt != IGNORE
    idx = gt[valid] * NUM_CLASSES + pred[valid]
    return torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def seg_scores(cm):
    """Computes all metrics from a confusion matrix."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)                                       # correctly classified pixels per class
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)   # IoU = TP / (TP + FP + FN)
    class_acc = tp / np.maximum(cm.sum(1), 1)

    # binary problem: road (drivable) vs everything else
    total = cm.sum()
    road_tp = cm[ROAD, ROAD]
    road_fn = cm[ROAD].sum() - road_tp        # road pixels predicted as something else
    road_fp = cm[:, ROAD].sum() - road_tp     # other pixels predicted as road
    road_tn = total - road_tp - road_fn - road_fp
    road_iou = road_tp / (road_tp + road_fp + road_fn)
    nonroad_iou = road_tn / (road_tn + road_fp + road_fn)
    precision = road_tp / (road_tp + road_fp)
    recall = road_tp / (road_tp + road_fn)

    return {
        "mIoU": iou.mean(),
        "pixel_acc": tp.sum() / total,
        "mean_class_acc": class_acc.mean(),
        "road_IoU": road_iou,
        "nonroad_IoU": nonroad_iou,
        "binary_mIoU": (road_iou + nonroad_iou) / 2,
        "road_precision": precision,
        "road_recall": recall,
        "road_F1": 2 * precision * recall / (precision + recall),
        "per_class_IoU": iou,
    }


def colorize(label_map):
    """Label map (H, W) -> RGB image with the CamVid colours."""
    return COLORS[np.minimum(label_map, IGNORE)]
