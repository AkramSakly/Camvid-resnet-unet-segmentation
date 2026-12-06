# main.py
# Full pipeline of the project:
#   1) train RSNet (from scratch)
#   2) train ResNet34-UNet (pretrained encoder)
#   3) evaluate both on the validation and test sets -> tables and figures in results/
#
#   python main.py                 # everything (about 1 h on a RTX 3050 Ti)
#   python main.py --skip-training # only evaluation, with the checkpoints already in runs/

import argparse

import evaluate
from train import train

MODELS = ["rsnet", "unet_r34"]


if __name__ == "__main__":   # needed on Windows because of the DataLoader workers
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    if not args.skip_training:
        for m in MODELS:
            print(f"\n===== training {m} =====")
            train(m, epochs=args.epochs)

    print("\n===== evaluation =====")
    evaluate.main()
