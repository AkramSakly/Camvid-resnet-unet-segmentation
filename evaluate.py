# evaluate.py
# Evaluates the two trained ResNet-U-Net models (best checkpoint) on the validation and
# test sets, then saves the result tables and figures in results/.
#
#   python evaluate.py

import os
import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CLASSES, ROAD, RESULTS_DIR, RUNS_DIR, device, CamVid, colorize,
                    evaluate_dataset, predict, seg_scores)
from models import build_model, count_params

MODELS = ["rsnet", "unet_r34"]
NAMES = {"rsnet": "RSNet", "unet_r34": "ResNet34-UNet"}
COLORS = {"rsnet": "#257de0", "unet_r34": "#00b894"}   # same colour for a model in every figure

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 130})


@torch.no_grad()
def measure_fps(model, n=100, repeats=5):
    """Speed for one 480x360 image (frames per second).
    The laptop GPU changes its clock speed, so we take the median of several measurements."""
    x = torch.randn(1, 3, 360, 480, device=device)
    for _ in range(15):          # warm-up
        predict(model, x)
    results = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n):
            predict(model, x)
        torch.cuda.synchronize()
        results.append(n / (time.perf_counter() - start))
    return float(np.median(results))


def drivable_overlay(img, pred, alpha=0.45):
    """Green = road (drivable), red = everything else except the sky."""
    out = img.astype(np.float32).copy()
    road = pred == ROAD
    obstacle = (pred != ROAD) & (pred != 0)     # class 0 = sky
    out[road] = (1 - alpha) * out[road] + alpha * np.array([0, 200, 0])
    out[obstacle] = (1 - alpha) * out[obstacle] + alpha * np.array([230, 30, 30])
    return out.astype(np.uint8)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    val_set = CamVid("val")
    test_set = CamVid("test")

    rows = []          # test metrics of each model
    val_test = []      # validation + test metrics of each model
    per_class = {}     # per-class IoU on the test set
    preds = {}         # test predictions (for the figures)
    confusion = {}

    for m in MODELS:
        model = build_model(m, pretrained=False).to(device)
        model.load_state_dict(torch.load(os.path.join(RUNS_DIR, m, "best.pt"), map_location=device))
        model.eval()

        cm_test, preds[m] = evaluate_dataset(model, test_set, keep_preds=True)
        test = seg_scores(cm_test)
        val = seg_scores(evaluate_dataset(model, val_set)[0])
        confusion[m] = cm_test
        per_class[m] = test["per_class_IoU"]

        with open(os.path.join(RUNS_DIR, m, "config.json")) as f:
            train_info = json.load(f)
        row = {"model": NAMES[m],
               "params_M": count_params(model) / 1e6,
               "pretrained": "none" if m == "rsnet" else "ImageNet",
               "FPS_360x480": measure_fps(model),
               "train_min": train_info["train_time_s"] / 60}
        for k, v in test.items():
            if k != "per_class_IoU":
                row[k] = v
        rows.append(row)
        val_test.append((NAMES[m], "Validation (101 img)", val))
        val_test.append((NAMES[m], "Test (233 img)", test))
        print(f"{NAMES[m]:13s} test mIoU {test['mIoU']:.4f} | pixel acc {test['pixel_acc']:.4f} | "
              f"road IoU {test['road_IoU']:.4f} | {row['FPS_360x480']:.0f} FPS")

    save_tables(rows, val_test, per_class)
    plot_training_curves()
    plot_per_class(per_class)
    for m in MODELS:
        plot_confusion(confusion[m], m)
    plot_examples(test_set, preds)
    print("tables and figures saved in", RESULTS_DIR)


# ------------------------------------------------------------------ tables

def save_tables(rows, val_test, per_class):
    with open(os.path.join(RESULTS_DIR, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(RESULTS_DIR, "per_class_iou.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + CLASSES)
        for m in MODELS:
            writer.writerow([NAMES[m]] + [f"{v:.4f}" for v in per_class[m]])

    def p(v):
        return f"{100 * v:.1f}"

    lines = ["## Validation vs Test (best checkpoint of each model)", "",
             "| Model | Split | mIoU | Pixel acc | Mean class acc | Road IoU | Road F1 |",
             "|---|---|---|---|---|---|---|"]
    for name, split, s in val_test:
        lines.append(f"| {name} | {split} | {p(s['mIoU'])} | {p(s['pixel_acc'])} | {p(s['mean_class_acc'])} | "
                     f"{p(s['road_IoU'])} | {p(s['road_F1'])} |")

    lines += ["", "## Test set (233 images) - 11-class segmentation", "",
              "| Model | Pretrained | Params (M) | mIoU | Pixel acc | Mean class acc | FPS (360x480) |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['pretrained']} | {r['params_M']:.2f} | {p(r['mIoU'])} | "
                     f"{p(r['pixel_acc'])} | {p(r['mean_class_acc'])} | {r['FPS_360x480']:.0f} |")

    lines += ["", "## Drivable road vs non-road (derived from the 11-class output)", "",
              "| Model | Road IoU | Non-road IoU | Road precision | Road recall | Road F1 |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {p(r['road_IoU'])} | {p(r['nonroad_IoU'])} | {p(r['road_precision'])} | "
                     f"{p(r['road_recall'])} | {p(r['road_F1'])} |")

    lines += ["", "## Per-class IoU (%) on the test set", "",
              "| Model | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for m in MODELS:
        lines.append(f"| {NAMES[m]} | " + " | ".join(p(v) for v in per_class[m]) + " |")

    with open(os.path.join(RESULTS_DIR, "metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


# ------------------------------------------------------------------ figures

def plot_training_curves():
    # two separate charts (loss and validation mIoU), same epoch axis for both models
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for m in MODELS:
        with open(os.path.join(RUNS_DIR, m, "history.csv")) as f:
            hist = list(csv.DictReader(f))
        epochs = [int(r["epoch"]) for r in hist]
        loss = [float(r["train_loss"]) for r in hist]
        val_epochs = [int(r["epoch"]) for r in hist if r["val_mIoU"]]
        val_miou = [100 * float(r["val_mIoU"]) for r in hist if r["val_mIoU"]]
        ax[0].plot(epochs, loss, color=COLORS[m], lw=2, label=NAMES[m])
        ax[1].plot(val_epochs, val_miou, color=COLORS[m], lw=2, marker="o", ms=4, label=NAMES[m])
    ax[0].set(title="Training loss", xlabel="Epoch", ylabel="Weighted cross-entropy")
    ax[1].set(title="Validation mIoU", xlabel="Epoch", ylabel="mIoU (%)")
    ax[1].legend(loc="lower right")
    fig.savefig(os.path.join(RESULTS_DIR, "training_curves.png"))
    plt.close(fig)


def plot_per_class(per_class):
    fig, ax = plt.subplots(figsize=(9, 7))
    y = np.arange(len(CLASSES))
    h = 0.4
    for i, m in enumerate(MODELS):
        ax.barh(y + (i - 0.5) * h, 100 * per_class[m], height=h * 0.9, color=COLORS[m], label=NAMES[m])
    ax.set_yticks(y, CLASSES)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="IoU on test set (%)", title="Per-class IoU", xlim=(0, 100))
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(RESULTS_DIR, "per_class_iou.png"))
    plt.close(fig)


def plot_confusion(cm, m):
    cm = cm.astype(float)
    cm = 100 * cm / cm.sum(axis=1, keepdims=True)     # % of each true class
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] >= 5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 60 else "black")
    ax.set(xlabel="Predicted", ylabel="Ground truth", title=f"{NAMES[m]} confusion matrix (% of each true class)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(os.path.join(RESULTS_DIR, f"confusion_{m}.png"))
    plt.close(fig)


def plot_examples(test_set, preds):
    # 1) input | ground truth | RSNet | ResNet34-UNet on 5 test images
    idx = np.linspace(0, len(test_set) - 1, 5).astype(int)
    titles = ["Input", "Ground truth"] + [NAMES[m] for m in MODELS]
    fig, ax = plt.subplots(len(idx), len(titles), figsize=(2.6 * len(titles), 2.1 * len(idx)))
    for r, i in enumerate(idx):
        images = [test_set.X[i], colorize(test_set.Y[i])] + [colorize(preds[m][i]) for m in MODELS]
        for c, im in enumerate(images):
            ax[r, c].imshow(im)
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(titles[c], fontsize=9)
    fig.savefig(os.path.join(RESULTS_DIR, "qualitative.png"))
    plt.close(fig)

    # 2) drivable road / obstacles map of RSNet on 6 test images
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    for a, i in zip(ax.flat, np.linspace(0, len(test_set) - 1, 6).astype(int)):
        a.imshow(drivable_overlay(test_set.X[i], preds["rsnet"][i]))
        a.set_title(test_set.names[i], fontsize=8)
        a.axis("off")
    fig.suptitle("RSNet: drivable road (green) vs obstacles (red)")
    fig.savefig(os.path.join(RESULTS_DIR, "drivable_rsnet.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
