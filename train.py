# train.py
# Trains one model on CamVid and keeps the checkpoint with the best validation mIoU.
#
#   python train.py --model rsnet
#   python train.py --model unet_r34

import os
import csv
import json
import time
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn

from common import CamVid, device, IGNORE, RUNS_DIR, class_weights, evaluate_dataset, seg_scores
from models import build_model, count_params

warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()`")

# learning rate: bigger for RSNet (random weights), smaller for the ResNet34-UNet
# (we only fine-tune its pretrained encoder)
LEARNING_RATE = {"rsnet": 2e-3, "unet_r34": 3e-4}


def train(model_name, epochs=100, batch_size=8):
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    out_dir = os.path.join(RUNS_DIR, model_name)
    os.makedirs(out_dir, exist_ok=True)

    # 1) data
    train_set = CamVid("train", train=True)
    val_set = CamVid("val")
    loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True,
                                         num_workers=2, pin_memory=True, persistent_workers=True)

    # 2) model, loss, optimiser
    model = build_model(model_name).to(device)
    weights = class_weights(train_set.Y)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=IGNORE)
    lr = LEARNING_RATE[model_name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # learning rate: linear warm-up for 200 iterations, then polynomial decay to 0
    total_iters = epochs * len(loader)
    def lr_factor(it):
        return min(1.0, (it + 1) / 200) * (1 - it / total_iters) ** 0.9
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))   # mixed precision

    print(f"{model_name}: {count_params(model) / 1e6:.2f} M parameters, {epochs} epochs, lr {lr}")
    print("class weights:", np.round(weights.numpy(), 2))

    # 3) training loop
    best_miou = -1
    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                loss = criterion(model(x), y)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        row = {"epoch": epoch, "train_loss": total_loss / len(loader), "lr": optimizer.param_groups[0]["lr"],
               "val_mIoU": "", "val_pixel_acc": "", "time_s": round(time.time() - start, 1)}

        # validation every 5 epochs, we keep the best model
        if epoch % 5 == 0 or epoch == epochs:
            scores = seg_scores(evaluate_dataset(model, val_set)[0])
            row["val_mIoU"] = scores["mIoU"]
            row["val_pixel_acc"] = scores["pixel_acc"]
            if scores["mIoU"] > best_miou:
                best_miou = scores["mIoU"]
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            print(f"epoch {epoch:3d} | loss {row['train_loss']:.4f} | val mIoU {scores['mIoU']:.4f} "
                  f"(best {best_miou:.4f}) | {row['time_s']} s", flush=True)

        history.append(row)
        with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

    # 4) save the training information (used by evaluate.py)
    info = {"model": model_name, "epochs": epochs, "lr": lr, "bs": batch_size,
            "best_val_mIoU": best_miou, "params": count_params(model),
            "train_time_s": round(time.time() - start, 1)}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"done: best val mIoU = {best_miou:.4f} ({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":   # needed on Windows because of the DataLoader workers
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["rsnet", "unet_r34"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    train(args.model, args.epochs, args.batch_size)
