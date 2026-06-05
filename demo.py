"""
demo.py
=======
Quick demonstration of the Hybrid QC-CNN model.
Runs a mini-experiment with synthetic data to verify everything works.

Usage:
    python demo.py
    python demo.py --n_qubits 4 --epochs 5
"""

import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def demo_model_architecture():
    """Display model architecture."""
    print("=" * 60)
    print("  HQC-CNN Architecture Demo")
    print("=" * 60)

    try:
        from src.models.classical_cnn import TrafficSignCNN
        from src.models.hybrid_qcnn import ClassicalCNNBaseline

        print("\n[1] Classical CNN Backbone:")
        backbone = TrafficSignCNN(conv_channels=[32, 64], feature_dim=128)
        x = torch.randn(2, 3, 32, 32)
        out = backbone(x)
        print(f"  Input:  {x.shape}")
        print(f"  Output: {out.shape}")
        stats = {"total_params": sum(p.numel() for p in backbone.parameters())}
        print(f"  Params: {stats['total_params']:,}")

        print("\n[2] Classical Baseline (no quantum):")
        model = ClassicalCNNBaseline(num_classes=43)
        logits = model(x)
        print(f"  Output logits: {logits.shape}")
        total = sum(p.numel() for p in model.parameters())
        print(f"  Total params: {total:,}")

    except Exception as e:
        print(f"  [Error] {e}")


def demo_quantum_layer():
    """Demonstrate quantum layer."""
    print("\n[3] Quantum Layer:")
    try:
        import pennylane as qml
        from src.models.quantum_layer import QuantumLayer, QuantumCircuit

        qc = QuantumCircuit(n_qubits=4, n_layers=2, encoding="angle",
                             ansatz="hardware_efficient")
        stats = qc.get_circuit_stats()
        print(f"  Qubits: {stats['n_qubits']}")
        print(f"  Layers: {stats['n_layers']}")
        print(f"  Parameters: {stats['n_params']}")
        print(f"  Circuit depth: ~{stats['circuit_depth']} gates")
        print(f"  Encoding: {stats['encoding']}")
        print(f"  Ansatz: {stats['ansatz']}")

        print("\n  Testing QuantumLayer forward pass...")
        ql = QuantumLayer(n_qubits=4, n_layers=2)
        x = torch.randn(3, 4)
        out = ql(x)
        print(f"  Input:  {x.shape}")
        print(f"  Output: {out.shape}")
        print(f"  Output range: [{out.min():.3f}, {out.max():.3f}] (should be [-1,1])")

    except ImportError:
        print("  [SKIP] PennyLane not installed. Install: pip install pennylane")
    except Exception as e:
        print(f"  [Error] {e}")


def demo_hybrid_model():
    """Demonstrate full hybrid model."""
    print("\n[4] Full Hybrid QC-CNN:")
    try:
        import pennylane
        from src.models.hybrid_qcnn import HybridQCNN

        model = HybridQCNN(
            num_classes=43,
            quantum_config={
                "n_qubits": 4,
                "n_layers": 2,
                "encoding": "angle",
                "ansatz": "hardware_efficient",
                "backend": "pennylane",
                "diff_method": "parameter-shift",
                "output_dim": 4
            },
            backbone_config={
                "name": "custom_cnn",
                "conv_channels": [32, 64],
                "feature_dim": 128,
                "dropout_rate": 0.3
            },
            head_dims=[64, 32]
        )

        x = torch.randn(2, 3, 32, 32)
        logits = model(x)
        print(f"  Input:   {x.shape}")
        print(f"  Output:  {logits.shape}")

        stats = model.get_model_stats()
        print(f"  Total params:    {stats['total_params']:,}")
        print(f"  Classical params: {stats['classical_params']:,}")
        print(f"  Quantum params:   {stats.get('quantum_params', 0)}")
        print(f"  Qubits: {stats.get('n_qubits')}, Layers: {stats.get('n_layers')}")

    except ImportError:
        print("  [SKIP] PennyLane required")
    except Exception as e:
        print(f"  [Error] {e}")


def demo_quick_training():
    """Run a quick 3-epoch training on synthetic data."""
    print("\n[5] Quick Training Demo (3 epochs, synthetic data):")
    try:
        from src.models.hybrid_qcnn import ClassicalCNNBaseline
        from src.data.dataset import GTSRBDataset
        from torch.utils.data import DataLoader

        # Synthetic dataset
        ds_train = GTSRBDataset(root="/tmp/demo", split="train", download=False)
        ds_val = GTSRBDataset(root="/tmp/demo", split="val", download=False)

        train_loader = DataLoader(ds_train, batch_size=16, shuffle=True)
        val_loader = DataLoader(ds_val, batch_size=16)

        # Classical model (fast)
        model = ClassicalCNNBaseline(num_classes=43)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        print("  Training classical baseline (3 epochs)...")
        for epoch in range(3):
            model.train()
            total_loss = 0
            correct = 0
            total = 0

            for images, labels in train_loader:
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)

            acc = correct / total
            print(f"  Epoch {epoch+1}/3 | Loss: {total_loss/len(train_loader):.4f} "
                  f"| Acc: {acc:.4f}")

        print("  ✓ Training works correctly!")

    except Exception as e:
        print(f"  [Error] {e}")


def main():
    parser = argparse.ArgumentParser(description="HQC-CNN Demo")
    parser.add_argument("--n_qubits", type=int, default=4)
    parser.add_argument("--quick_train", action="store_true")
    args = parser.parse_args()

    print("\n" + "═"*60)
    print("  Hybrid Quantum-Classical CNN - Demo")
    print("  Traffic Sign Recognition | IIT Research")
    print("═"*60)

    demo_model_architecture()
    demo_quantum_layer()
    demo_hybrid_model()

    if args.quick_train:
        demo_quick_training()

    print("\n" + "═"*60)
    print("  Demo Complete! To run full training:")
    print("  python experiments/train.py --config configs/config.yaml")
    print("═"*60 + "\n")


if __name__ == "__main__":
    main()
