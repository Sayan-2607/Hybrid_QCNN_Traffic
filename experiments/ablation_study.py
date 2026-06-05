"""
ablation_study.py
=================
Systematic ablation experiments for Hybrid QC-CNN.

Studies:
1. Effect of number of qubits (4, 6, 8, 10, 12)
2. Effect of circuit depth (1, 2, 4, 6, 8 layers)
3. Encoding strategy comparison (angle vs amplitude vs IQP)
4. Ansatz comparison (HEA vs SEL vs brick-wall)
5. Classical vs Hybrid vs Quantum-only comparison
6. Noise robustness analysis

Usage:
    python experiments/ablation_study.py --study all
    python experiments/ablation_study.py --study qubits
    python experiments/ablation_study.py --study encoding
"""

import sys
import json
import itertools
import argparse
from pathlib import Path
from copy import deepcopy

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.hybrid_qcnn import build_model
from src.data.dataset import build_dataloaders
from src.utils.trainer import HybridTrainer


# ─────────────────────────────────────────────────────────────────────────────
# Base Config
# ─────────────────────────────────────────────────────────────────────────────

BASE_CONFIG = {
    "project": {"seed": 42, "device": "cpu"},
    "dataset": {"name": "GTSRB", "root": "./data/GTSRB",
                  "num_classes": 43, "image_size": 32, "num_workers": 0},
    "quantum": {"n_qubits": 8, "n_layers": 4, "encoding": "angle",
                 "ansatz": "hardware_efficient", "backend": "pennylane",
                 "diff_method": "parameter-shift"},
    "backbone": {"name": "custom_cnn", "conv_channels": [32, 64, 128],
                  "feature_dim": 256, "dropout_rate": 0.3},
    "model": {"type": "hybrid_qcnn", "use_quantum": True,
               "quantum_output_dim": 8, "classical_head_dims": [128, 64],
               "dropout_rate": 0.4},
    "training": {"epochs": 20, "batch_size": 32, "learning_rate": 1e-3,
                  "quantum_lr": 1e-2, "weight_decay": 1e-4,
                  "optimizer": "adam", "scheduler": "cosine",
                  "warmup_epochs": 2, "gradient_clip": 1.0,
                  "early_stopping": {"enabled": False}},
    "loss": {"type": "cross_entropy", "label_smoothing": 0.1},
    "checkpoint": {"save_every": 20}
}


def run_experiment(config: dict, exp_name: str, base_dir: str = "results/ablation") -> dict:
    """Run a single experiment and return test metrics."""
    exp_dir = Path(base_dir) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")

    train_loader, val_loader, test_loader = build_dataloaders(config)
    model = build_model(config)

    trainer = HybridTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        exp_dir=str(exp_dir)
    )

    history = trainer.fit()

    # Evaluate on test set
    from src.utils.metrics import compute_metrics
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    metrics = compute_metrics(np.array(all_preds), np.array(all_labels))
    metrics["best_val_acc"] = max(history["val_acc"])
    metrics["exp_name"] = exp_name

    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Ablation Studies
# ─────────────────────────────────────────────────────────────────────────────

def study_qubits(base_dir: str = "results/ablation"):
    """Study 1: Effect of number of qubits."""
    print("\n" + "="*50)
    print("ABLATION: Number of Qubits")
    print("="*50)

    results = []
    for n_qubits in [4, 6, 8, 10, 12]:
        config = deepcopy(BASE_CONFIG)
        config["quantum"]["n_qubits"] = n_qubits
        config["model"]["quantum_output_dim"] = n_qubits

        print(f"\n[Running] n_qubits={n_qubits}")
        metrics = run_experiment(config, f"qubits_{n_qubits}", base_dir)
        metrics["n_qubits"] = n_qubits
        results.append(metrics)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")

    df = pd.DataFrame(results)
    df.to_csv(Path(base_dir) / "study_qubits.csv", index=False)
    print("\n[Done] Qubit study complete. Results saved.")
    return df


def study_layers(base_dir: str = "results/ablation"):
    """Study 2: Effect of circuit depth."""
    print("\n" + "="*50)
    print("ABLATION: Circuit Depth (n_layers)")
    print("="*50)

    results = []
    for n_layers in [1, 2, 4, 6, 8]:
        config = deepcopy(BASE_CONFIG)
        config["quantum"]["n_layers"] = n_layers

        print(f"\n[Running] n_layers={n_layers}")
        metrics = run_experiment(config, f"layers_{n_layers}", base_dir)
        metrics["n_layers"] = n_layers
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv(Path(base_dir) / "study_layers.csv", index=False)
    return df


def study_encoding(base_dir: str = "results/ablation"):
    """Study 3: Encoding strategy comparison."""
    print("\n" + "="*50)
    print("ABLATION: Encoding Strategy")
    print("="*50)

    results = []
    for encoding in ["angle", "amplitude", "iqp"]:
        config = deepcopy(BASE_CONFIG)
        config["quantum"]["encoding"] = encoding

        print(f"\n[Running] encoding={encoding}")
        metrics = run_experiment(config, f"encoding_{encoding}", base_dir)
        metrics["encoding"] = encoding
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv(Path(base_dir) / "study_encoding.csv", index=False)
    return df


def study_ansatz(base_dir: str = "results/ablation"):
    """Study 4: Ansatz comparison."""
    print("\n" + "="*50)
    print("ABLATION: Ansatz Design")
    print("="*50)

    results = []
    for ansatz in ["hardware_efficient", "brick_wall"]:
        config = deepcopy(BASE_CONFIG)
        config["quantum"]["ansatz"] = ansatz

        print(f"\n[Running] ansatz={ansatz}")
        metrics = run_experiment(config, f"ansatz_{ansatz}", base_dir)
        metrics["ansatz"] = ansatz
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv(Path(base_dir) / "study_ansatz.csv", index=False)
    return df


def study_model_comparison(base_dir: str = "results/ablation"):
    """Study 5: Classical vs Hybrid vs Quantum-only."""
    print("\n" + "="*50)
    print("ABLATION: Model Architecture Comparison")
    print("="*50)

    results = []

    # 1. Classical CNN
    config = deepcopy(BASE_CONFIG)
    config["model"]["use_quantum"] = False
    metrics = run_experiment(config, "model_classical", base_dir)
    metrics["model"] = "Classical CNN"
    results.append(metrics)
    print(f"  Classical CNN: {metrics['accuracy']:.4f}")

    # 2. Hybrid QC-CNN
    config = deepcopy(BASE_CONFIG)
    metrics = run_experiment(config, "model_hybrid", base_dir)
    metrics["model"] = "Hybrid QC-CNN (Ours)"
    results.append(metrics)
    print(f"  Hybrid QC-CNN: {metrics['accuracy']:.4f}")

    df = pd.DataFrame(results)
    df.to_csv(Path(base_dir) / "study_model_comparison.csv", index=False)
    return df


def plot_ablation_results(results_dir: str = "results/ablation"):
    """Generate ablation study plots."""
    results_dir = Path(results_dir)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Ablation Study: Hybrid QC-CNN", fontsize=14, fontweight="bold")

    # Qubits
    csv = results_dir / "study_qubits.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        axes[0, 0].plot(df["n_qubits"], df["accuracy"], "bo-", linewidth=2, markersize=8)
        axes[0, 0].set_xlabel("Number of Qubits")
        axes[0, 0].set_ylabel("Test Accuracy")
        axes[0, 0].set_title("Effect of Qubit Count")
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim(0, 1)

    # Layers
    csv = results_dir / "study_layers.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        axes[0, 1].plot(df["n_layers"], df["accuracy"], "rs-", linewidth=2, markersize=8)
        axes[0, 1].set_xlabel("Circuit Depth (Layers)")
        axes[0, 1].set_ylabel("Test Accuracy")
        axes[0, 1].set_title("Effect of Circuit Depth")
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim(0, 1)

    # Encoding
    csv = results_dir / "study_encoding.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        bars = axes[1, 0].bar(df["encoding"], df["accuracy"],
                               color=["#2196F3", "#4CAF50", "#FF9800"])
        axes[1, 0].set_xlabel("Encoding Strategy")
        axes[1, 0].set_ylabel("Test Accuracy")
        axes[1, 0].set_title("Encoding Strategy Comparison")
        axes[1, 0].set_ylim(0, 1)
        for bar, val in zip(bars, df["accuracy"]):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                             f"{val:.3f}", ha='center', va='bottom')

    # Model Comparison
    csv = results_dir / "study_model_comparison.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        colors = ["#607D8B", "#E91E63"]
        bars = axes[1, 1].bar(df["model"], df["accuracy"], color=colors)
        axes[1, 1].set_xlabel("Model Architecture")
        axes[1, 1].set_ylabel("Test Accuracy")
        axes[1, 1].set_title("Architecture Comparison")
        axes[1, 1].set_ylim(0, 1)
        plt.setp(axes[1, 1].xaxis.get_majorticklabels(), rotation=15, ha='right')
        for bar, val in zip(bars, df["accuracy"]):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                             f"{val:.3f}", ha='center', va='bottom')

    plt.tight_layout()
    save_path = results_dir / "ablation_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Ablation] Plot saved to {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=str, default="all",
                        choices=["all", "qubits", "layers", "encoding",
                                 "ansatz", "models"])
    parser.add_argument("--base_dir", type=str, default="results/ablation")
    args = parser.parse_args()

    Path(args.base_dir).mkdir(parents=True, exist_ok=True)

    if args.study in ("all", "qubits"):
        study_qubits(args.base_dir)
    if args.study in ("all", "layers"):
        study_layers(args.base_dir)
    if args.study in ("all", "encoding"):
        study_encoding(args.base_dir)
    if args.study in ("all", "ansatz"):
        study_ansatz(args.base_dir)
    if args.study in ("all", "models"):
        study_model_comparison(args.base_dir)

    plot_ablation_results(args.base_dir)
    print("\n[Ablation Study Complete]")


if __name__ == "__main__":
    main()
