"""
train.py
========
Main training script for Hybrid QC-CNN.

Usage:
    python experiments/train.py --config configs/config.yaml --mode train
    python experiments/train.py --mode train --epochs 50 --batch_size 64
    python experiments/train.py --mode train --no_quantum  # Classical baseline
"""

import os
import sys
import argparse
import yaml
import random
import json
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.hybrid_qcnn import build_model
from src.data.dataset import build_dataloaders
from src.utils.trainer import HybridTrainer
from src.visualization.results_viz import plot_training_curves, plot_confusion_matrix


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hybrid QC-CNN Training for Traffic Sign Recognition"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "eval", "both"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--n_qubits", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=None)
    parser.add_argument("--encoding", type=str, default=None,
                        choices=["angle", "amplitude", "iqp"])
    parser.add_argument("--ansatz", type=str, default=None,
                        choices=["hardware_efficient", "strongly_entangling", "brick_wall"])
    parser.add_argument("--no_quantum", action="store_true")
    parser.add_argument("--download_data", action="store_true",
                        help="Download/build the configured datasets, then exit.")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--exp_name", type=str, default="experiment")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def override_config(config: dict, args) -> dict:
    if getattr(args, "epochs", None) is not None:
        config["training"]["epochs"] = args.epochs
    if getattr(args, "batch_size", None) is not None:
        config["training"]["batch_size"] = args.batch_size
    if getattr(args, "lr", None) is not None:
        config["training"]["learning_rate"] = float(args.lr)
    if getattr(args, "n_qubits", None) is not None:
        config["quantum"]["n_qubits"] = args.n_qubits
    if getattr(args, "n_layers", None) is not None:
        config["quantum"]["n_layers"] = args.n_layers
    if getattr(args, "encoding", None) is not None:
        config["quantum"]["encoding"] = args.encoding
    if getattr(args, "ansatz", None) is not None:
        config["quantum"]["ansatz"] = args.ansatz
    if getattr(args, "no_quantum", False):
        config["model"]["use_quantum"] = False
    if getattr(args, "device", None) is not None:
        config["project"]["device"] = args.device

    # Always ensure LR values are floats
    config["training"]["learning_rate"] = float(config["training"].get("learning_rate", 0.001))
    config["training"]["quantum_lr"] = float(config["training"].get("quantum_lr", 0.01))
    config["training"]["weight_decay"] = float(config["training"].get("weight_decay", 0.0001))
    config["training"]["gradient_clip"] = float(config["training"].get("gradient_clip", 1.0))
    es = config["training"].get("early_stopping", {})
    es["min_delta"] = float(es.get("min_delta", 0.0001))
    config["training"]["early_stopping"] = es

    return config


def get_default_config() -> dict:
    return {
        "project": {"name": "HQC-CNN", "seed": 42, "device": "cpu"},
        "dataset": {"name": "GTSRB", "root": "./data/GTSRB",
                    "num_classes": 43, "image_size": 32, "num_workers": 0},
        "quantum": {"n_qubits": 4, "n_layers": 2, "encoding": "angle",
                    "ansatz": "hardware_efficient", "backend": "pennylane",
                    "diff_method": "parameter-shift"},
        "backbone": {"name": "custom_cnn", "conv_channels": [32, 64, 128],
                     "feature_dim": 256, "dropout_rate": 0.3},
        "model": {"type": "hybrid_qcnn", "use_quantum": True,
                  "quantum_output_dim": 4, "classical_head_dims": [128, 64],
                  "dropout_rate": 0.4},
        "training": {"epochs": 10, "batch_size": 32,
                     "learning_rate": 0.001, "quantum_lr": 0.01,
                     "weight_decay": 0.0001, "optimizer": "adam",
                     "scheduler": "cosine", "warmup_epochs": 2,
                     "gradient_clip": 1.0,
                     "early_stopping": {"enabled": True, "patience": 5,
                                        "min_delta": 0.0001}},
        "loss": {"type": "cross_entropy", "label_smoothing": 0.1},
        "checkpoint": {"save_dir": "./results/checkpoints", "save_every": 5}
    }


def train(config: dict, exp_dir: str):
    print("\n" + "="*60)
    print("  Hybrid QC-CNN: Traffic Sign Recognition")
    print("  IIT-Standard Research Implementation")
    print("="*60 + "\n")

    print("[Config Summary]")
    print(f"  Model: {config['model']['type']}")
    print(f"  Quantum: {config['model']['use_quantum']}")
    if config['model']['use_quantum']:
        print(f"  Qubits: {config['quantum']['n_qubits']}")
        print(f"  Q-Layers: {config['quantum']['n_layers']}")
        print(f"  Encoding: {config['quantum']['encoding']}")
        print(f"  Ansatz: {config['quantum']['ansatz']}")
    print(f"  Dataset: {config['dataset']['name']}")
    print(f"  Epochs: {config['training']['epochs']}")
    print(f"  Batch: {config['training']['batch_size']}")
    print()

    print("[1/3] Building dataloaders...")
    train_loader, val_loader, test_loader = build_dataloaders(config)

    print("[2/3] Building model...")
    model = build_model(config)
    if hasattr(model, "get_model_stats"):
        stats = model.get_model_stats()
        print(f"  Parameters: {stats['total_params']:,} total, "
              f"{stats['trainable_params']:,} trainable")

    print("[3/3] Starting training...\n")
    use_cuda = torch.cuda.is_available() and config["project"].get("device", "cpu") == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")

    trainer = HybridTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        exp_dir=exp_dir
    )

    history = trainer.fit()
    plot_training_curves(history, save_dir=exp_dir)
    return trainer, test_loader


def evaluate(model, test_loader, config, exp_dir, device):
    from src.utils.metrics import compute_metrics
    from src.data.dataset import GTSRB_CLASS_NAMES

    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.append(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.concatenate(all_probs, axis=0)

    metrics = compute_metrics(all_preds, all_labels,
                               num_classes=config['dataset']['num_classes'],
                               probs=all_probs)

    print("\n" + "="*60)
    print("  TEST SET RESULTS")
    print("="*60)
    for k, v in metrics.items():
        print(f"  {k:35s}: {v:.4f}")
    print("="*60 + "\n")

    results_path = Path(exp_dir) / "test_results.json"
    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(all_labels, all_preds,
                           class_names=GTSRB_CLASS_NAMES,
                           save_dir=exp_dir)
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    if Path(args.config).exists():
        config = load_config(args.config)
    else:
        print(f"[WARNING] Config not found: {args.config}. Using defaults.")
        config = get_default_config()

    config = override_config(config, args)

    if args.download_data:
        print("[Download] Building dataloaders to fetch/prepare the dataset...")
        build_dataloaders(config)
        print("[Download] Dataset is ready.")
        return

    exp_dir = Path("results") / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    if args.mode in ("train", "both"):
        trainer, test_loader = train(config, str(exp_dir))

        if args.mode == "both":
            ckpt = torch.load(exp_dir / "checkpoints" / "best_model.pth",
                               map_location="cpu")
            trainer.model.load_state_dict(ckpt["model_state_dict"])
            evaluate(trainer.model, test_loader, config, str(exp_dir), trainer.device)

    elif args.mode == "eval":
        if args.checkpoint is None:
            raise ValueError("--checkpoint required for eval mode")
        device = torch.device("cpu")
        model = build_model(config).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        _, _, test_loader = build_dataloaders(config)
        evaluate(model, test_loader, config, str(exp_dir), device)


if __name__ == "__main__":
    main()
