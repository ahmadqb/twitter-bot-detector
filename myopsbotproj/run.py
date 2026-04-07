# run.py
# Local convenience script — use this to run things manually on your machine.
# GitHub Actions (predict.yml) calls predict.py directly and doesn't need this.
#
# Usage:
#   python run.py --mode train
#   python run.py --mode predict

import argparse
from src.models.train import train
from src.models.predict import predict

def main():
    parser = argparse.ArgumentParser(description="Twitter Bot Detector")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "predict"],
        help="train → retrain all models | predict → run inference on new data"
    )
    args = parser.parse_args()

    if args.mode == "train":
        print("Running training...")
        train()

    elif args.mode == "predict":
        print("Running prediction...")
        predict()

if __name__ == "__main__":
    main()
