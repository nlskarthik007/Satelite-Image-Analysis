"""Training entrypoint for the Siamese U-Net change detection model."""

import argparse


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for change detection training."""
    parser = argparse.ArgumentParser(description="Train SiameseUNet for satellite change detection.")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to training dataset directory.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--output-dir", type=str, default="weights", help="Directory to save model weights.")
    return parser.parse_args()


def main() -> None:
    """Run training pipeline."""
    _ = parse_args()
    raise NotImplementedError("Training pipeline is not implemented yet.")


if __name__ == "__main__":
    main()
