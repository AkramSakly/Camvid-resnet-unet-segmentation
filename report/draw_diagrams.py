# draw_diagrams.py
# Draws the pipeline and architecture diagrams used in the report (report/figures/).
#   python report/draw_diagrams.py

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

ENC, CTX, DEC, IO, DATA = "#d6e6fa", "#fde3d3", "#d3f2ea", "#eeeeee", "#fff3c4"
SKIP = "#257de0"


def box(ax, x, y, w, h, title, sub="", color=ENC, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#666666", lw=1))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, weight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.5, color="#444444")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold")


def arrow(ax, x0, y0, x1, y1, color="#555555", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, linestyle=ls))


def new_fig(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ 1) pipeline
def pipeline():
    fig, ax = new_fig(12, 4.2, 12, 4.2)
    W, H = 2.3, 1.0
    top = [(0.2, "CamVid dataset", "701 images, 480x360\n11 classes + void", DATA),
           (3.2, "Pre-processing", "augmentation, normalisation\nclass weights (common.py)", IO),
           (6.2, "ResNet-U-Net model", "RSNet or ResNet34-UNet\n(models.py)", ENC),
           (9.2, "Training", "weighted CE, AdamW\nmixed precision (train.py)", CTX)]
    bottom = [(9.2, "Best checkpoint", "best val mIoU\n(runs/<model>/best.pt)", IO),
              (6.2, "Evaluation", "val + test sets, full images\n(evaluate.py)", DEC),
              (3.2, "Metrics", "mIoU, per-class IoU,\nroad IoU / F1, FPS", DEC),
              (0.2, "Outputs", "tables, figures,\ndrivable-road map", DATA)]
    for x, t, s, c in top:
        box(ax, x, 2.7, W, H, t, s, c)
    for x, t, s, c in bottom:
        box(ax, x, 0.4, W, H, t, s, c)
    for (x, *_), (x2, *__) in zip(top[:-1], top[1:]):
        arrow(ax, x + W, 3.2, x2, 3.2)
    arrow(ax, 9.2 + W / 2, 2.7, 9.2 + W / 2, 1.4)
    for (x, *_), (x2, *__) in zip(bottom[:-1], bottom[1:]):
        arrow(ax, x, 0.9, x2 + W, 0.9)
    # validation loop during training
    arrow(ax, 10.35 + 0.8, 2.7, 10.35 + 0.8, 1.4, color=SKIP, ls="--")
    ax.text(11.75, 2.05, "val mIoU\nevery 5 ep.", fontsize=7.5, color=SKIP, ha="center", va="center")
    ax.text(6, 2.05, "main.py runs the whole pipeline", ha="center", fontsize=9, style="italic")
    fig.savefig(os.path.join(OUT, "pipeline.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 2) U-shaped architectures
def u_net_diagram(filename, enc, bottom, dec, head, skip_rows, note, first_dec_row=None):
    """enc / dec: lists of (title, sub). enc goes down on the left, dec goes up on the right."""
    n = len(enc)
    fig, ax = new_fig(11.5, 1.05 * n + 1.6, 11.5, 1.05 * n + 1.6)
    W, H, step = 3.1, 0.75, 1.05
    ys = [0.6 + step * (n - 1 - i) + step for i in range(n)]       # y of encoder boxes, top first
    for i, (t, s) in enumerate(enc):
        box(ax, 0.2, ys[i], W, H, t, s, IO if i == 0 else ENC)
        if i > 0:
            arrow(ax, 0.2 + W / 2, ys[i - 1], 0.2 + W / 2, ys[i] + H)
    # bottleneck
    box(ax, 4.2, 0.25, W, H, bottom[0], bottom[1], CTX)
    arrow(ax, 0.2 + W / 2, ys[-1], 4.2, 0.25 + H / 2)
    # decoder, from bottom to top, aligned with encoder rows
    start = n - 1 if first_dec_row is None else first_dec_row
    dec_rows = list(range(start, start - len(dec), -1))
    prev = (4.2 + W, 0.25 + H / 2)
    for k, ((t, s), r) in enumerate(zip(dec, dec_rows)):
        y = ys[r]
        box(ax, 8.2, y, W, H, t, s, DEC)
        if k == 0:
            arrow(ax, prev[0], prev[1], 8.2 + W / 2, y)
        else:
            arrow(ax, 8.2 + W / 2, ys[r + 1] + H, 8.2 + W / 2, y)
    # head
    yh = ys[dec_rows[-1] - 1]
    box(ax, 8.2, yh, W, H, head[0], head[1], IO)
    arrow(ax, 8.2 + W / 2, ys[dec_rows[-1]] + H, 8.2 + W / 2, yh)
    # skip connections
    for enc_row, dec_row in skip_rows:
        arrow(ax, 0.2 + W, ys[enc_row] + H / 2, 8.2, ys[dec_row] + H / 2, color=SKIP, ls="--")
    ax.text(5.75, ys[0] + H + 0.25, note, ha="center", fontsize=8.5, style="italic")
    ax.text(5.75, ys[skip_rows[0][0]] + H / 2 + 0.12, "skip connections (concatenation)",
            ha="center", fontsize=8, color=SKIP)
    fig.savefig(os.path.join(OUT, filename), dpi=170, bbox_inches="tight")
    plt.close(fig)


def rsnet():
    enc = [("Input image", "3 x 360 x 480 (padded to 384)"),
           ("Stem: 2 x Conv3x3-BN-ReLU", "32 ch, 1/2"),
           ("Enc1: 2 x ResSE block", "64 ch, 1/4"),
           ("Enc2: 2 x ResSE block", "128 ch, 1/8"),
           ("Enc3: 3 x ResSE block", "256 ch, 1/16")]
    dec = [("Up2: upsample + concat + 2 conv", "96 ch, 1/8"),
           ("Up1: upsample + concat + 2 conv", "64 ch, 1/4"),
           ("Up0: upsample + concat + 2 conv", "32 ch, 1/2")]
    u_net_diagram("arch_rsnet.png", enc, ("Context module", "dilation 1,2,4,8 + pool, 128 ch"), dec,
                  ("Head: Conv1x1 + upsample x2", "11 x 360 x 480 class scores"),
                  skip_rows=[(3, 3), (2, 2), (1, 1)], first_dec_row=3,
                  note="RSNet (from scratch, 5.0 M parameters)")


def unet_r34():
    enc = [("Input image", "3 x 360 x 480 (padded to 384)"),
           ("Conv7x7 s2 - BN - ReLU", "64 ch, 1/2"),
           ("MaxPool + layer1: 3 BasicBlocks", "64 ch, 1/4"),
           ("layer2: 4 BasicBlocks", "128 ch, 1/8"),
           ("layer3: 6 BasicBlocks", "256 ch, 1/16")]
    dec = [("Dec1: up x2 + concat + 2 conv", "256 ch, 1/16"),
           ("Dec2: up x2 + concat + 2 conv", "128 ch, 1/8"),
           ("Dec3: up x2 + concat + 2 conv", "64 ch, 1/4"),
           ("Dec4: up x2 + concat + 2 conv", "32 ch, 1/2")]
    u_net_diagram("arch_unet_r34.png", enc, ("layer4: 3 BasicBlocks", "512 ch, 1/32 (ImageNet weights)"), dec,
                  ("Dec5: up x2 + 2 conv -> Conv3x3", "16 ch -> 11 x 360 x 480 scores"),
                  skip_rows=[(4, 4), (3, 3), (2, 2), (1, 1)],
                  note="ResNet34-UNet (encoder pretrained on ImageNet, 24.4 M parameters)")


# ------------------------------------------------------------------ 3) building blocks
def blocks():
    fig, ax = new_fig(12, 4.6, 12, 4.6)
    # residual SE block (left)
    ax.text(2.4, 4.4, "(a) ResSE block", ha="center", fontsize=10, weight="bold")
    seq = ["Conv3x3 - BN - ReLU", "Conv3x3 - BN", "Squeeze-Excitation", "Add + ReLU"]
    cols = [ENC, ENC, CTX, DEC]
    ys = [3.05, 2.1, 1.15, 0.2]
    box(ax, 1.2, 3.85, 2.4, 0.35, "input x", color=IO)
    for t, c, y in zip(seq, cols, ys):
        box(ax, 1.2, y, 2.4, 0.6, t, color=c, fs=8.5)
    arrow(ax, 2.4, 3.85, 2.4, ys[0] + 0.6)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, 2.4, y0, 2.4, y1 + 0.6)
    ax.annotate("", xy=(3.6, 0.5), xytext=(3.6, 4.02),
                arrowprops=dict(arrowstyle="-|>", color=SKIP, lw=1.3, ls="--",
                                connectionstyle="bar,fraction=-0.12"))
    ax.text(4.15, 2.2, "shortcut\n(identity or\nConv1x1 s2)", fontsize=7.5, color=SKIP, ha="left")
    # context module (right)
    ax.text(8.6, 4.4, "(b) Context module", ha="center", fontsize=10, weight="bold")
    box(ax, 7.4, 3.65, 2.4, 0.45, "Enc3 features (256 ch)", color=IO, fs=8.5)
    branches = ["Conv1x1", "Conv3x3\nd=2", "Conv3x3\nd=4", "Conv3x3\nd=8", "Global\npool"]
    for i, t in enumerate(branches):
        x = 5.6 + i * 1.25
        box(ax, x, 2.2, 1.05, 0.8, t, color=CTX if i < 4 else ENC, fs=8)
        arrow(ax, 8.6, 3.65, x + 0.52, 3.0)
        arrow(ax, x + 0.52, 2.2, 8.6, 1.45)
    box(ax, 6.9, 0.85, 3.4, 0.6, "Concat (5 x 64 ch) - Conv1x1 - Dropout", color=DEC, fs=8)
    box(ax, 7.4, 0.05, 2.4, 0.45, "128 ch, 1/16", color=IO, fs=8.5)
    arrow(ax, 8.6, 0.85, 8.6, 0.5)
    fig.savefig(os.path.join(OUT, "blocks.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 4) dataset figures
def dataset_figures():
    import sys
    import numpy as np
    from matplotlib.patches import Patch
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from common import CLASSES, COLORS, NUM_CLASSES, load_split, colorize, class_weights

    # a) 3 training images with their label map + colour legend
    X, Y, _ = load_split("train")
    idx = [0, 150, 300]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    for c, i in enumerate(idx):
        ax[0, c].imshow(X[i])
        ax[1, c].imshow(colorize(Y[i]))
        ax[0, c].axis("off")
        ax[1, c].axis("off")
    handles = [Patch(color=COLORS[k] / 255, label=CLASSES[k]) for k in range(NUM_CLASSES)]
    handles.append(Patch(color="black", label="void (ignored)"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.subplots_adjust(bottom=0.13, wspace=0.03, hspace=0.05)
    fig.savefig(os.path.join(OUT, "dataset_examples.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # b) pixel share of each class in the training set + loss weight
    share = np.array([(Y == k).sum() for k in range(NUM_CLASSES)], dtype=float)
    share = 100 * share / share.sum()
    weights = class_weights(Y).numpy()
    order = np.argsort(-share)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    names = [CLASSES[k] for k in order]
    cols = [COLORS[k] / 255 for k in order]
    ax[0].bar(names, share[order], color=cols, edgecolor="#555555")
    ax[0].set(ylabel="% of labelled pixels", title="Class frequency (training set)")
    ax[1].bar(names, weights[order], color=cols, edgecolor="#555555")
    ax[1].set(ylabel="weight in the loss", title="Median-frequency class weights")
    for a in ax:
        a.tick_params(axis="x", rotation=45)
        for lbl in a.get_xticklabels():
            lbl.set_ha("right")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(OUT, "class_balance.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    for k in order:
        print(f"{CLASSES[k]:11s} {share[k]:5.1f} %  weight {weights[k]:.2f}")


if __name__ == "__main__":
    pipeline()
    rsnet()
    unet_r34()
    blocks()
    dataset_figures()
    print("diagrams saved in", OUT)
