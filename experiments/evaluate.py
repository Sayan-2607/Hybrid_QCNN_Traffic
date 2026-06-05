"""
evaluate.py
===========
Evaluation entrypoint for trained Hybrid QC-CNN checkpoints.

Usage:
    python experiments/evaluate.py --checkpoint results/experiment/checkpoints/best_model.pth
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.train import evaluate, load_config, override_config
from src.data.dataset import build_dataloaders
from src.models.hybrid_qcnn import build_model


def checkpoint_error(checkpoint: str) -> FileNotFoundError:
    candidates = sorted(Path("results").glob("*/checkpoints/*.pth"))
    if candidates:
        available = "\n".join(f"  - {path}" for path in candidates)
        message = (
            f"Checkpoint not found: {checkpoint}\n\n"
            "Available checkpoints:\n"
            f"{available}"
        )
    else:
        message = (
            f"Checkpoint not found: {checkpoint}\n\n"
            "No checkpoints exist under results/*/checkpoints yet. "
            "Run training first; the trainer creates best_model.pth after "
            "the first completed validation epoch."
        )
    return FileNotFoundError(message)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a Hybrid QC-CNN checkpoint on the GTSRB test set"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Results folder for metrics. Defaults to the checkpoint experiment.")
    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.checkpoint).exists():
        raise checkpoint_error(args.checkpoint)

    requested_config = load_config(args.config)
    requested_config = override_config(requested_config, args)

    use_cuda = (
        torch.cuda.is_available()
        and requested_config["project"].get("device") == "cuda"
    )
    device = torch.device("cuda" if use_cuda else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt.get("config", requested_config)
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.device is not None:
        config["project"]["device"] = args.device

    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, _, test_loader = build_dataloaders(config)
    if args.exp_name is None:
        exp_dir = Path(args.checkpoint).resolve().parents[1]
    else:
        exp_dir = Path("results") / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    evaluate(model, test_loader, config, str(exp_dir), device)


if __name__ == "__main__":
    main()
