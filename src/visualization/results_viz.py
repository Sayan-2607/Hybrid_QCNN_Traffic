"""
results_viz.py
==============
Visualization utilities for HQC-CNN results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from typing import Optional, Dict


def plot_training_curves(history: dict, save_dir: str = "./results"):
    """Plot training/validation loss and accuracy curves."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Hybrid QC-CNN Training History", fontsize=13, fontweight="bold")

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-o", linewidth=1.5,
                  markersize=3, label="Train")
    axes[0].plot(epochs, history["val_loss"], "r-o", linewidth=1.5,
                  markersize=3, label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-o", linewidth=1.5,
                  markersize=3, label="Train")
    axes[1].plot(epochs, history["val_acc"], "r-o", linewidth=1.5,
                  markersize=3, label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curves")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Training curves saved to {save_dir}/training_curves.png")


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray,
                           class_names: Optional[dict] = None,
                           save_dir: str = "./results",
                           top_n: int = 20):
    """Plot confusion matrix (top N classes for readability)."""
    save_dir = Path(save_dir)
    num_classes = len(np.unique(labels))

    # Use top_n most frequent classes if too many
    if num_classes > top_n:
        from collections import Counter
        top_classes = [k for k, v in
                        Counter(labels.tolist()).most_common(top_n)]
        mask = np.isin(labels, top_classes)
        labels = labels[mask]
        preds = preds[mask]
        # Remap
        label_map = {old: new for new, old in enumerate(sorted(top_classes))}
        labels = np.array([label_map[l] for l in labels])
        preds = np.array([label_map.get(p, -1) for p in preds])
        mask2 = preds >= 0
        labels = labels[mask2]
        preds = preds[mask2]

        names = [class_names.get(c, f"C{c}")[:15] if class_names else f"C{c}"
                  for c in sorted(top_classes)[:top_n]]
    else:
        names = ([class_names.get(i, f"C{i}")[:15] for i in range(num_classes)]
                  if class_names else [f"C{i}" for i in range(num_classes)])

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=False, fmt=".2f", cmap="YlOrRd",
                 xticklabels=names, yticklabels=names, ax=ax,
                 vmin=0, vmax=1)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title("Normalized Confusion Matrix", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(save_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Confusion matrix saved to {save_dir}/confusion_matrix.png")


def plot_quantum_circuit_params(model, save_dir: str = "./results"):
    """Visualize quantum parameter distribution."""
    save_dir = Path(save_dir)

    params_list = []
    for name, param in model.named_parameters():
        if "quantum" in name or "params" in name:
            params_list.append(param.detach().cpu().numpy().flatten())

    if not params_list:
        return

    all_params = np.concatenate(params_list)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Quantum Parameter Analysis", fontsize=13, fontweight="bold")

    axes[0].hist(all_params, bins=50, color="#5C6BC0", edgecolor="white",
                  alpha=0.8)
    axes[0].axvline(x=0, color="red", linestyle="--", alpha=0.6, label="μ=0")
    axes[0].set_xlabel("Parameter Value (radians)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Quantum Parameter Distribution")
    axes[0].legend()

    # Scatter plot of params
    x = np.arange(len(all_params))
    axes[1].scatter(x, all_params, s=5, alpha=0.4, c="#EF5350")
    axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.4)
    axes[1].set_xlabel("Parameter Index")
    axes[1].set_ylabel("Value (radians)")
    axes[1].set_title("Quantum Parameter Values")

    plt.tight_layout()
    plt.savefig(save_dir / "quantum_params.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Quantum params plot saved.")
