"""
test_quantum_layer.py
=====================
Unit tests for quantum circuit components.

Run with: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import pytest


class TestQuantumCircuit:
    """Tests for QuantumCircuit class."""

    @pytest.fixture(autouse=True)
    def skip_if_no_pennylane(self):
        try:
            import pennylane
        except ImportError:
            pytest.skip("PennyLane not installed")

    def test_circuit_creation(self):
        """Test quantum circuit instantiation."""
        from src.models.quantum_layer import QuantumCircuit
        qc = QuantumCircuit(n_qubits=4, n_layers=2, encoding="angle",
                             ansatz="hardware_efficient")
        assert qc.n_qubits == 4
        assert qc.n_layers == 2

    def test_param_shapes(self):
        """Test parameter shape calculation."""
        from src.models.quantum_layer import QuantumCircuit
        qc = QuantumCircuit(n_qubits=4, n_layers=2)
        assert qc.param_shape == (2, 4, 3)

    def test_circuit_stats(self):
        """Test circuit statistics computation."""
        from src.models.quantum_layer import QuantumCircuit
        qc = QuantumCircuit(n_qubits=4, n_layers=2)
        stats = qc.get_circuit_stats()
        assert "n_qubits" in stats
        assert "n_params" in stats
        assert stats["n_qubits"] == 4

    def test_circuit_forward(self):
        """Test quantum circuit forward pass."""
        from src.models.quantum_layer import QuantumCircuit
        qc = QuantumCircuit(n_qubits=4, n_layers=2)
        inputs = np.random.uniform(0, 1, 4)
        params = np.random.uniform(0, 2 * np.pi, qc.param_shape)
        result = qc.circuit(torch.tensor(inputs, dtype=torch.float32),
                             torch.tensor(params, dtype=torch.float32))
        assert len(result) == 4


class TestQuantumLayer:
    """Tests for QuantumLayer PyTorch module."""

    @pytest.fixture(autouse=True)
    def skip_if_no_pennylane(self):
        try:
            import pennylane
        except ImportError:
            pytest.skip("PennyLane not installed")

    def test_layer_creation(self):
        """Test QuantumLayer module creation."""
        from src.models.quantum_layer import QuantumLayer
        ql = QuantumLayer(n_qubits=4, n_layers=2)
        assert isinstance(ql, torch.nn.Module)

    def test_layer_forward(self):
        """Test forward pass shape."""
        from src.models.quantum_layer import QuantumLayer
        ql = QuantumLayer(n_qubits=4, n_layers=2)
        x = torch.randn(3, 4)  # batch=3, n_qubits=4
        out = ql(x)
        assert out.shape == (3, 4)

    def test_output_range(self):
        """Quantum expectation values must be in [-1, 1]."""
        from src.models.quantum_layer import QuantumLayer
        ql = QuantumLayer(n_qubits=4, n_layers=2)
        x = torch.randn(5, 4)
        out = ql(x)
        assert out.min().item() >= -1.01
        assert out.max().item() <= 1.01

    def test_quantum_embedding_layer(self):
        """Test QuantumEmbeddingLayer with projection."""
        from src.models.quantum_layer import QuantumEmbeddingLayer
        layer = QuantumEmbeddingLayer(
            input_dim=64, output_dim=32, n_qubits=4, n_layers=2
        )
        x = torch.randn(4, 64)
        out = layer(x)
        assert out.shape == (4, 32)


class TestEncodings:
    """Tests for quantum encoding functions."""

    @pytest.fixture(autouse=True)
    def skip_if_no_pennylane(self):
        try:
            import pennylane as qml
        except ImportError:
            pytest.skip("PennyLane not installed")

    def test_angle_encoding(self):
        """Test angle encoding runs without error."""
        import pennylane as qml
        from src.models.quantum_layer import angle_encoding
        dev = qml.device("default.qubit", wires=4)

        @qml.qnode(dev)
        def circuit(inputs):
            angle_encoding(inputs, 4)
            return [qml.expval(qml.PauliZ(i)) for i in range(4)]

        result = circuit(np.random.uniform(0, 1, 4))
        assert len(result) == 4


class TestClassicalCNN:
    """Tests for classical CNN backbone."""

    def test_cnn_creation(self):
        """Test CNN backbone creation."""
        from src.models.classical_cnn import TrafficSignCNN
        model = TrafficSignCNN(conv_channels=[32, 64], feature_dim=128)
        assert model.feature_dim == 128

    def test_cnn_forward(self):
        """Test CNN forward pass."""
        from src.models.classical_cnn import TrafficSignCNN
        model = TrafficSignCNN(conv_channels=[32, 64], feature_dim=128)
        x = torch.randn(4, 3, 32, 32)
        out = model(x)
        assert out.shape == (4, 128)

    def test_se_block(self):
        """Test SE block."""
        from src.models.classical_cnn import SEBlock
        se = SEBlock(channels=64)
        x = torch.randn(4, 64, 8, 8)
        out = se(x)
        assert out.shape == x.shape


class TestHybridModel:
    """Tests for HybridQCNN model."""

    @pytest.fixture(autouse=True)
    def skip_if_no_pennylane(self):
        try:
            import pennylane
        except ImportError:
            pytest.skip("PennyLane not installed")

    def test_hybrid_creation(self):
        """Test full model creation."""
        from src.models.hybrid_qcnn import HybridQCNN
        model = HybridQCNN(
            num_classes=43,
            quantum_config={"n_qubits": 4, "n_layers": 2,
                             "encoding": "angle", "output_dim": 4}
        )
        assert model.num_classes == 43

    def test_hybrid_forward(self):
        """Test full model forward pass."""
        from src.models.hybrid_qcnn import HybridQCNN
        model = HybridQCNN(
            num_classes=43,
            quantum_config={"n_qubits": 4, "n_layers": 2,
                             "encoding": "angle", "output_dim": 4}
        )
        x = torch.randn(2, 3, 32, 32)
        logits = model(x)
        assert logits.shape == (2, 43)

    def test_classical_baseline(self):
        """Test classical-only mode."""
        from src.models.hybrid_qcnn import HybridQCNN
        model = HybridQCNN(num_classes=43, use_quantum=False)
        x = torch.randn(2, 3, 32, 32)
        logits = model(x)
        assert logits.shape == (2, 43)

    def test_model_stats(self):
        """Test model statistics."""
        from src.models.hybrid_qcnn import HybridQCNN
        model = HybridQCNN(num_classes=43, use_quantum=False)
        stats = model.get_model_stats()
        assert "total_params" in stats
        assert stats["total_params"] > 0


class TestDataset:
    """Tests for dataset loading."""

    def test_synthetic_dataset(self):
        """Test synthetic dataset creation."""
        from src.data.dataset import GTSRBDataset
        ds = GTSRBDataset(root="/tmp/test_gtsrb", split="train",
                           download=False)
        assert len(ds) > 0

    def test_dataset_item(self):
        """Test dataset item shapes."""
        from src.data.dataset import GTSRBDataset
        ds = GTSRBDataset(root="/tmp/test_gtsrb", split="train",
                           download=False)
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 32, 32)
        assert 0 <= label < 43

    def test_class_weights(self):
        """Test class weight computation."""
        from src.data.dataset import GTSRBDataset
        ds = GTSRBDataset(root="/tmp/test_gtsrb", split="train",
                           download=False)
        weights = ds.get_class_weights()
        assert len(weights) == 43


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
