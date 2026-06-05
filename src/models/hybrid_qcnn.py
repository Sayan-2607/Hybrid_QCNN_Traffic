"""
hybrid_qcnn.py
==============
Hybrid Quantum-Classical CNN for Traffic Sign Recognition.

Main model integrating:
1. Classical CNN backbone (feature extraction)
2. Quantum Embedding Layer (quantum feature transformation)
3. Classical classification head

This is the primary model for the paper:
"Hybrid Quantum-Classical Convolutional Neural Architecture for
 Robust Traffic Sign Recognition in Autonomous Perception"

Architecture:
-------------
    Input [B, 3, H, W]
        ↓
    Classical CNN Backbone
        ↓
    [B, feature_dim] = [B, 256]
        ↓
    Quantum Embedding Layer (PQC)
        ↓
    [B, quantum_output_dim] = [B, 64]
        ↓
    Classical Head [FC → BN → ReLU → Dropout → FC]
        ↓
    Softmax [B, num_classes=43]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import numpy as np

from .classical_cnn import TrafficSignCNN, build_backbone
from .quantum_layer import QuantumEmbeddingLayer, QuantumLayer


# ─────────────────────────────────────────────────────────────────────────────
# Classical-Only Baseline (for ablation comparison)
# ─────────────────────────────────────────────────────────────────────────────

class ClassicalCNNBaseline(nn.Module):
    """
    Pure classical CNN baseline (no quantum layer).
    Used for ablation study comparison.

    Args:
        num_classes (int): Number of output classes
        backbone_config (dict): CNN backbone configuration
        head_dims (list): Fully-connected head layer sizes
        dropout_rate (float): Dropout probability
    """

    def __init__(self,
                 num_classes: int = 43,
                 backbone_config: Optional[dict] = None,
                 head_dims: list = [256, 128],
                 dropout_rate: float = 0.4):
        super().__init__()

        if backbone_config is None:
            backbone_config = {
                "name": "custom_cnn",
                "conv_channels": [32, 64, 128],
                "feature_dim": 256,
                "dropout_rate": 0.3
            }

        self.backbone = build_backbone(backbone_config)
        feature_dim = self.backbone.feature_dim

        # Classification head
        layers = []
        in_dim = feature_dim
        for out_dim in head_dims:
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            in_dim = out_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)

    def get_model_stats(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable,
                "model_type": "classical_cnn"}


# ─────────────────────────────────────────────────────────────────────────────
# Main Hybrid QC-CNN Model
# ─────────────────────────────────────────────────────────────────────────────

class HybridQCNN(nn.Module):
    """
    Hybrid Quantum-Classical CNN for Traffic Sign Recognition.

    The model processes traffic sign images through:
    1. Classical CNN stages for spatial feature extraction
    2. A Parameterized Quantum Circuit (PQC) for quantum feature transformation
    3. Classical dense layers for final classification

    The quantum layer leverages:
    - Quantum superposition for parallel feature processing
    - Quantum entanglement for feature correlations
    - Variational parameters optimized via gradient descent
       (parameter-shift rule for hardware compatibility)

    Args:
        num_classes (int): Number of traffic sign classes (43 for GTSRB)
        backbone_config (dict): CNN backbone configuration
        quantum_config (dict): Quantum layer configuration
        head_dims (list): Classifier head dimensions
        dropout_rate (float): Dropout rate
        use_quantum (bool): Toggle quantum layer (for ablation)

    Attributes:
        backbone: Classical CNN feature extractor
        quantum_layer: Parameterized quantum circuit layer
        classifier: Final classification head
    """

    def __init__(self,
                 num_classes: int = 43,
                 backbone_config: Optional[dict] = None,
                 quantum_config: Optional[dict] = None,
                 head_dims: list = [256, 128],
                 dropout_rate: float = 0.4,
                 use_quantum: bool = True):
        super().__init__()

        self.num_classes = num_classes
        self.use_quantum = use_quantum

        # ── Default Configs ───────────────────────────────────────
        if backbone_config is None:
            backbone_config = {
                "name": "custom_cnn",
                "conv_channels": [32, 64, 128],
                "feature_dim": 256,
                "dropout_rate": 0.3
            }

        if quantum_config is None:
            quantum_config = {
                "n_qubits": 8,
                "n_layers": 4,
                "encoding": "angle",
                "ansatz": "hardware_efficient",
                "backend": "pennylane",
                "diff_method": "parameter-shift",
                "output_dim": 64
            }

        # ── Classical CNN Backbone ────────────────────────────────
        self.backbone = build_backbone(backbone_config)
        feature_dim = self.backbone.feature_dim  # e.g., 256

        # ── Quantum Embedding Layer ───────────────────────────────
        if use_quantum:
            self.quantum_layer = QuantumEmbeddingLayer(
                input_dim=feature_dim,
                output_dim=quantum_config.get("output_dim", 64),
                n_qubits=quantum_config.get("n_qubits", 8),
                n_layers=quantum_config.get("n_layers", 4),
                encoding=quantum_config.get("encoding", "angle"),
                ansatz=quantum_config.get("ansatz", "hardware_efficient"),
                backend=quantum_config.get("backend", "pennylane"),
                diff_method=quantum_config.get("diff_method", "backprop")
            )
            classifier_input_dim = quantum_config.get("output_dim", 64) + feature_dim
        else:
            # Skip-connect only
            classifier_input_dim = feature_dim

        # ── Classifier Head ───────────────────────────────────────
        layers = []
        in_dim = classifier_input_dim
        for out_dim in head_dims:
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate)
            ])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

        # ── Initialize classifier weights ─────────────────────────
        self._init_classifier()

    def _init_classifier(self):
        """Xavier initialization for linear layers."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Hybrid QC-CNN.

        Args:
            x: Input traffic sign images [B, 3, H, W]

        Returns:
            Class logits [B, num_classes]
        """
        # 1. Classical feature extraction
        features = self.backbone(x)              # [B, feature_dim]

        if self.use_quantum:
            # 2. Quantum transformation
            quantum_features = self.quantum_layer(features)  # [B, q_out_dim]

            # 3. Feature fusion: concatenate classical + quantum
            fused = torch.cat([features, quantum_features], dim=1)
        else:
            fused = features

        # 4. Classification
        logits = self.classifier(fused)          # [B, num_classes]
        return logits

    def forward_with_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning intermediate features for analysis.

        Returns dict with:
            - 'logits': final predictions
            - 'classical_features': CNN backbone output
            - 'quantum_features': quantum layer output
            - 'fused_features': concatenated features
        """
        features = self.backbone(x)

        result = {'classical_features': features}

        if self.use_quantum:
            quantum_features = self.quantum_layer(features)
            result['quantum_features'] = quantum_features
            fused = torch.cat([features, quantum_features], dim=1)
        else:
            fused = features

        result['fused_features'] = fused
        result['logits'] = self.classifier(fused)
        result['probabilities'] = F.softmax(result['logits'], dim=1)
        return result

    def get_model_stats(self) -> dict:
        """Return model statistics."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters()
                               if p.requires_grad)

        classical_params = (
            sum(p.numel() for p in self.backbone.parameters()) +
            sum(p.numel() for p in self.classifier.parameters())
        )

        stats = {
            "model_type": "hybrid_qcnn",
            "num_classes": self.num_classes,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "classical_params": classical_params,
            "use_quantum": self.use_quantum
        }

        if self.use_quantum:
            quantum_stats = self.quantum_layer.quantum_layer.get_circuit_stats()
            stats["quantum_params"] = quantum_stats["trainable_params"]
            stats["n_qubits"] = quantum_stats["n_qubits"]
            stats["n_layers"] = quantum_stats["n_layers"]
            stats["circuit_depth"] = quantum_stats["circuit_depth"]

        return stats

    def freeze_backbone(self):
        """Freeze backbone parameters (for fine-tuning quantum layer only)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters for end-to-end training."""
        for param in self.parameters():
            param.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# Quantum-Only Model (for ablation)
# ─────────────────────────────────────────────────────────────────────────────

class QuantumOnlyClassifier(nn.Module):
    """
    Quantum-only classifier for ablation study.
    Uses PQC directly on flattened/reduced image features.
    """

    def __init__(self,
                 input_dim: int = 3 * 32 * 32,
                 n_qubits: int = 8,
                 n_layers: int = 4,
                 num_classes: int = 43):
        super().__init__()

        # PCA-like reduction to qubit dimension
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_qubits),
            nn.Tanh()
        )

        self.quantum = QuantumLayer(n_qubits=n_qubits, n_layers=n_layers)

        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.quantum(x)
        return self.decoder(x)


# ─────────────────────────────────────────────────────────────────────────────
# Model Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(config: dict) -> nn.Module:
    """
    Build model from configuration dict.

    Args:
        config: Full configuration dictionary (from config.yaml)

    Returns:
        PyTorch model
    """
    model_type = config.get("model", {}).get("type", "hybrid_qcnn")
    num_classes = config.get("dataset", {}).get("num_classes", 43)

    if model_type == "hybrid_qcnn":
        return HybridQCNN(
            num_classes=num_classes,
            backbone_config=config.get("backbone"),
            quantum_config={
                **config.get("quantum", {}),
                "output_dim": config.get("model", {}).get("quantum_output_dim", 64)
            },
            head_dims=config.get("model", {}).get("classical_head_dims", [256, 128]),
            dropout_rate=config.get("model", {}).get("dropout_rate", 0.4),
            use_quantum=config.get("model", {}).get("use_quantum", True)
        )
    elif model_type == "classical_cnn":
        return ClassicalCNNBaseline(
            num_classes=num_classes,
            backbone_config=config.get("backbone"),
        )
    elif model_type == "quantum_only":
        return QuantumOnlyClassifier(
            n_qubits=config.get("quantum", {}).get("n_qubits", 8),
            num_classes=num_classes
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
