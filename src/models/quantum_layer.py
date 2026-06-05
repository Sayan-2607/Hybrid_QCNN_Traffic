"""
quantum_layer.py
================
Parameterized Quantum Circuit (PQC) Layer for Hybrid QC-CNN.

Implements multiple quantum ansatz designs:
- Hardware Efficient Ansatz (HEA)
- Strongly Entangling Layers
- Data Re-uploading circuit

Backend: PennyLane (primary) with Qiskit compatibility

References:
-----------
[1] Cerezo et al. (2021). Variational quantum algorithms. Nature Reviews Physics.
[2] Schuld et al. (2020). Circuit-centric quantum classifiers.
[3] Pérez-Salinas et al. (2020). Data re-uploading for a universal quantum classifier.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional, Tuple

try:
    import pennylane as qml
    from pennylane import numpy as qnp
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False
    print("[WARNING] PennyLane not found. Using simulation fallback.")


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Device Setup
# ─────────────────────────────────────────────────────────────────────────────

def get_quantum_device(n_qubits: int, backend: str = "pennylane",
                        shots: Optional[int] = None) -> object:
    """
    Initialize quantum device.

    Args:
        n_qubits: Number of qubits
        backend: 'pennylane' (default.qubit) or 'qiskit'
        shots: Number of measurement shots (None = exact)

    Returns:
        PennyLane quantum device
    """
    if not PENNYLANE_AVAILABLE:
        raise RuntimeError("PennyLane is required. Install with: pip install pennylane")

    if backend == "pennylane":
        device = qml.device("default.qubit", wires=n_qubits, shots=shots)
    elif backend == "qiskit":
        try:
            device = qml.device("qiskit.aer", wires=n_qubits, shots=shots or 1024)
        except Exception:
            print("[WARNING] Qiskit backend unavailable. Falling back to default.qubit")
            device = qml.device("default.qubit", wires=n_qubits, shots=shots)
    elif backend == "lightning":
        try:
            device = qml.device("lightning.qubit", wires=n_qubits, shots=shots)
        except Exception:
            device = qml.device("default.qubit", wires=n_qubits, shots=shots)
    else:
        device = qml.device("default.qubit", wires=n_qubits, shots=shots)

    return device


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Encoding Strategies
# ─────────────────────────────────────────────────────────────────────────────

def angle_encoding(inputs: np.ndarray, n_qubits: int) -> None:
    """
    Angle Encoding: maps classical data to qubit rotation angles.
    Each feature x_i → RY(x_i) rotation on qubit i.

    Args:
        inputs: Classical feature vector [n_qubits]
        n_qubits: Number of qubits
    """
    for i in range(n_qubits):
        qml.RY(inputs[i] * np.pi, wires=i)


def amplitude_encoding(inputs: np.ndarray, n_qubits: int) -> None:
    """
    Amplitude Encoding: encodes 2^n features in quantum state amplitudes.
    Requires input normalization.

    Args:
        inputs: Classical feature vector [2^n_qubits], normalized
        n_qubits: Number of qubits
    """
    # Normalize to unit vector
    norm = np.linalg.norm(inputs)
    if norm > 1e-8:
        inputs = inputs / norm
    # Pad to power of 2
    target_size = 2 ** n_qubits
    if len(inputs) < target_size:
        inputs = np.pad(inputs, (0, target_size - len(inputs)))
    elif len(inputs) > target_size:
        inputs = inputs[:target_size]
        inputs = inputs / np.linalg.norm(inputs)

    qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)


def iqp_encoding(inputs: np.ndarray, n_qubits: int) -> None:
    """
    IQP Encoding (Instantaneous Quantum Polynomial):
    H gates + ZZ interactions for feature maps.

    Args:
        inputs: Classical feature vector [n_qubits]
        n_qubits: Number of qubits
    """
    # Hadamard layer
    for i in range(n_qubits):
        qml.Hadamard(wires=i)
    # Diagonal feature map
    for i in range(n_qubits):
        qml.RZ(2 * inputs[i], wires=i)
    # Two-body interactions
    for i in range(n_qubits - 1):
        for j in range(i + 1, n_qubits):
            qml.CNOT(wires=[i, j])
            qml.RZ(2 * inputs[i] * inputs[j], wires=j)
            qml.CNOT(wires=[i, j])


def data_reuploading_encoding(inputs: np.ndarray, params: np.ndarray,
                               n_qubits: int, layer_idx: int) -> None:
    """
    Data Re-uploading: interleaves data and trainable parameters.
    Enables universal function approximation with single qubit.

    Args:
        inputs: Classical feature vector
        params: Trainable parameters for this layer
        n_qubits: Number of qubits
        layer_idx: Current layer index
    """
    for i in range(n_qubits):
        # Data encoding
        qml.RX(inputs[i % len(inputs)], wires=i)
        qml.RY(inputs[(i + 1) % len(inputs)], wires=i)
        # Trainable parameters
        qml.RZ(params[layer_idx, i, 0], wires=i)


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Ansatz Designs
# ─────────────────────────────────────────────────────────────────────────────

def hardware_efficient_ansatz(params: np.ndarray, n_qubits: int,
                               n_layers: int) -> None:
    """
    Hardware Efficient Ansatz (HEA):
    - Parameterized single-qubit rotations
    - CNOT entanglement layer (linear connectivity)
    - Repeated L times

    Circuit depth: O(n_qubits * n_layers)

    Args:
        params: Shape [n_layers, n_qubits, 3] (RZ, RY, RZ per qubit)
        n_qubits: Number of qubits
        n_layers: Number of variational layers
    """
    for layer in range(n_layers):
        # Single-qubit rotations: ZYZ decomposition
        for qubit in range(n_qubits):
            qml.RZ(params[layer, qubit, 0], wires=qubit)
            qml.RY(params[layer, qubit, 1], wires=qubit)
            qml.RZ(params[layer, qubit, 2], wires=qubit)

        # Entanglement: linear CNOT chain
        for qubit in range(n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        # Circular entanglement (last → first)
        if n_qubits > 2:
            qml.CNOT(wires=[n_qubits - 1, 0])


def strongly_entangling_ansatz(params: np.ndarray, n_qubits: int,
                                n_layers: int) -> None:
    """
    Strongly Entangling Layers (SEL):
    Uses qml.StronglyEntanglingLayers with all-to-all connectivity.
    Higher expressibility than HEA.

    Args:
        params: Shape [n_layers, n_qubits, 3]
        n_qubits: Number of qubits
        n_layers: Number of variational layers
    """
    qml.StronglyEntanglingLayers(params, wires=range(n_qubits))


def brick_wall_ansatz(params: np.ndarray, n_qubits: int, n_layers: int) -> None:
    """
    Brick-Wall (Alternating) Ansatz:
    Even/odd CNOT layers for balanced expressibility and trainability.

    Args:
        params: Shape [n_layers, n_qubits, 2]
        n_qubits: Number of qubits
        n_layers: Number of layers
    """
    for layer in range(n_layers):
        for qubit in range(n_qubits):
            qml.RY(params[layer, qubit, 0], wires=qubit)
            qml.RZ(params[layer, qubit, 1], wires=qubit)

        # Even pairs
        for qubit in range(0, n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])

        for qubit in range(n_qubits):
            qml.RY(params[layer, qubit, 0], wires=qubit)

        # Odd pairs
        for qubit in range(1, n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Circuit Builder
# ─────────────────────────────────────────────────────────────────────────────

class QuantumCircuit:
    """
    Full parameterized quantum circuit combining encoding + ansatz.

    Architecture:
        |0⟩^n → [Encoding] → [Ansatz × L] → ⟨Z⟩ measurement

    Attributes:
        n_qubits (int): Number of qubits
        n_layers (int): Number of variational layers
        encoding (str): Encoding strategy
        ansatz (str): Variational ansatz type
        dev: PennyLane device
        circuit: Compiled QNode
    """

    def __init__(self,
                 n_qubits: int = 8,
                 n_layers: int = 4,
                 encoding: str = "angle",
                 ansatz: str = "hardware_efficient",
                 backend: str = "pennylane",
                 diff_method: str = "parameter-shift",
                 shots: Optional[int] = None):

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.encoding = encoding
        self.ansatz = ansatz
        self.diff_method = diff_method

        # Initialize quantum device
        self.dev = get_quantum_device(n_qubits, backend, shots)

        # Build QNode
        self.circuit = self._build_circuit()

    def _build_circuit(self):
        """Compile quantum circuit as PennyLane QNode."""

        n_qubits = self.n_qubits
        n_layers = self.n_layers
        encoding = self.encoding
        ansatz = self.ansatz

        @qml.qnode(self.dev, diff_method=self.diff_method, interface="torch")
        def quantum_circuit(inputs, params):
            """
            Full quantum circuit: encoding + ansatz + measurement.

            Args:
                inputs: Classical input vector [n_qubits]
                params: Variational parameters [n_layers, n_qubits, 3]

            Returns:
                Expectation values of PauliZ on each qubit [n_qubits]
            """
            # ── Encoding ─────────────────────────────────────────
            if encoding == "angle":
                angle_encoding(inputs, n_qubits)
            elif encoding == "amplitude":
                amplitude_encoding(inputs, n_qubits)
            elif encoding == "iqp":
                iqp_encoding(inputs, n_qubits)
            elif encoding == "data_reuploading":
                data_reuploading_encoding(inputs, params, n_qubits, 0)

            # ── Variational Ansatz ────────────────────────────────
            if ansatz == "hardware_efficient":
                hardware_efficient_ansatz(params, n_qubits, n_layers)
            elif ansatz == "strongly_entangling":
                strongly_entangling_ansatz(params, n_qubits, n_layers)
            elif ansatz == "brick_wall":
                brick_wall_ansatz(params, n_qubits, n_layers)

            # ── Measurement ───────────────────────────────────────
            # Expectation value of Pauli-Z on each qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        return quantum_circuit

    @property
    def param_shape(self) -> Tuple:
        """Shape of variational parameters."""
        if self.ansatz == "strongly_entangling":
            return (self.n_layers, self.n_qubits, 3)
        elif self.ansatz == "brick_wall":
            return (self.n_layers, self.n_qubits, 2)
        else:  # hardware_efficient
            return (self.n_layers, self.n_qubits, 3)

    def draw(self, inputs=None, params=None) -> str:
        """Draw the quantum circuit."""
        if inputs is None:
            inputs = np.zeros(self.n_qubits)
        if params is None:
            params = np.zeros(self.param_shape)
        return qml.draw(self.circuit)(inputs, params)

    def get_circuit_stats(self) -> dict:
        """Return circuit statistics."""
        n_params = np.prod(self.param_shape)
        depth = self.n_layers * (self.n_qubits + self.n_qubits - 1)
        return {
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "n_params": n_params,
            "circuit_depth": depth,
            "encoding": self.encoding,
            "ansatz": self.ansatz,
        }


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Quantum Layer
# ─────────────────────────────────────────────────────────────────────────────

class QuantumLayer(nn.Module):
    """
    PyTorch-compatible quantum layer wrapping PennyLane PQC.

    Integrates seamlessly into PyTorch autograd graph via TorchLayer.
    Supports batch processing through vmap/loop.

    Args:
        n_qubits (int): Number of qubits (= input/output dimension)
        n_layers (int): Variational circuit depth
        encoding (str): Encoding scheme
        ansatz (str): Variational ansatz
        backend (str): Quantum backend
        diff_method (str): Differentiation method for gradient computation

    Example:
        >>> ql = QuantumLayer(n_qubits=8, n_layers=4)
        >>> x = torch.randn(32, 8)  # batch_size=32
        >>> out = ql(x)             # shape: (32, 8)
    """

    def __init__(self,
                 n_qubits: int = 8,
                 n_layers: int = 4,
                 encoding: str = "angle",
                 ansatz: str = "hardware_efficient",
                 backend: str = "pennylane",
                 diff_method: str = "parameter-shift"):
        super().__init__()

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.encoding = encoding
        self.ansatz = ansatz

        # Build quantum circuit
        self.qc = QuantumCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
            encoding=encoding,
            ansatz=ansatz,
            backend=backend,
            diff_method=diff_method
        )

        # PennyLane TorchLayer owns the trainable quantum parameters.
        param_shape = self.qc.param_shape
        weight_shapes = {"params": param_shape}
        self.qlayer = qml.qnn.TorchLayer(self.qc.circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through quantum circuit.

        Args:
            x: Classical input [batch_size, n_qubits]

        Returns:
            Quantum measurements [batch_size, n_qubits]
        """
        batch_size = x.shape[0]
        outputs = []

        for i in range(batch_size):
            out = self.qlayer(x[i])
            outputs.append(out)

        return torch.stack(outputs)  # [batch_size, n_qubits]

    def get_circuit_stats(self) -> dict:
        """Return quantum circuit statistics."""
        stats = self.qc.get_circuit_stats()
        stats["trainable_params"] = sum(p.numel() for p in self.qlayer.parameters())
        return stats

    def draw_circuit(self, sample_input=None) -> str:
        """Visualize quantum circuit."""
        if sample_input is None:
            sample_input = np.zeros(self.n_qubits)
        return self.qc.draw(sample_input)


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Layer with Classical Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

class QuantumEmbeddingLayer(nn.Module):
    """
    Quantum layer with classical pre/post-processing projection.

    Pipeline:
        [input_dim] → Linear → Tanh → [n_qubits] → PQC → [n_qubits] → Linear → [output_dim]

    Args:
        input_dim (int): Classical input dimension
        output_dim (int): Classical output dimension
        n_qubits (int): Number of qubits
        n_layers (int): PQC depth
        encoding (str): Encoding scheme
        ansatz (str): Ansatz type
    """

    def __init__(self,
                 input_dim: int = 256,
                 output_dim: int = 64,
                 n_qubits: int = 8,
                 n_layers: int = 4,
                 encoding: str = "angle",
                 ansatz: str = "hardware_efficient",
                 backend: str = "pennylane",
                 diff_method: str = "backprop"):
        super().__init__()

        self.n_qubits = n_qubits
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Classical pre-processing (compress to qubit dimension)
        self.pre_net = nn.Sequential(
            nn.Linear(input_dim, n_qubits * 2),
            nn.LayerNorm(n_qubits * 2),
            nn.Tanh(),
            nn.Linear(n_qubits * 2, n_qubits),
            nn.Tanh()   # Map to [-1, 1] → scaled to [0, π] in circuit
        )

        # Quantum layer
        self.quantum_layer = QuantumLayer(
            n_qubits=n_qubits,
            n_layers=n_layers,
            encoding=encoding,
            ansatz=ansatz,
            backend=backend,
            diff_method=diff_method
        )

        # Classical post-processing (expand quantum output)
        self.post_net = nn.Sequential(
            nn.Linear(n_qubits, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through full quantum embedding layer.

        Args:
            x: [batch_size, input_dim]

        Returns:
            [batch_size, output_dim]
        """
        # Classical compression
        x = self.pre_net(x)           # [B, n_qubits]

        # Quantum processing
        x = self.quantum_layer(x)     # [B, n_qubits]

        # Classical expansion
        x = self.post_net(x)          # [B, output_dim]
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Noise-Aware Quantum Layer (for realistic hardware simulation)
# ─────────────────────────────────────────────────────────────────────────────

class NoisyQuantumLayer(QuantumLayer):
    """
    Quantum layer with depolarizing noise model for hardware-realistic simulation.

    Adds configurable depolarizing noise after each gate operation.

    Args:
        noise_strength (float): Depolarizing noise probability [0, 1]
        *args, **kwargs: Passed to QuantumLayer
    """

    def __init__(self, noise_strength: float = 0.01, *args, **kwargs):
        # Override to use noisy device
        kwargs['backend'] = 'pennylane'
        super().__init__(*args, **kwargs)
        self.noise_strength = noise_strength
        self._rebuild_noisy_circuit()

    def _rebuild_noisy_circuit(self):
        """Rebuild circuit with noise model."""
        n_qubits = self.n_qubits
        n_layers = self.n_layers
        noise_p = self.noise_strength

        dev = qml.device("default.mixed", wires=n_qubits)

        @qml.qnode(dev, diff_method="backprop", interface="torch")
        def noisy_circuit(inputs, params):
            # Encoding with depolarizing noise
            for i in range(n_qubits):
                qml.RY(inputs[i] * np.pi, wires=i)
                qml.DepolarizingChannel(noise_p, wires=i)

            # Ansatz with noise
            for layer in range(n_layers):
                for qubit in range(n_qubits):
                    qml.RZ(params[layer, qubit, 0], wires=qubit)
                    qml.RY(params[layer, qubit, 1], wires=qubit)
                    qml.RZ(params[layer, qubit, 2], wires=qubit)
                    qml.DepolarizingChannel(noise_p, wires=qubit)

                for qubit in range(n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
                    qml.DepolarizingChannel(noise_p, wires=qubit)
                    qml.DepolarizingChannel(noise_p, wires=qubit + 1)

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"params": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(noisy_circuit, weight_shapes)


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Circuit Expressibility & Entanglement Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_expressibility(qc: QuantumCircuit, n_samples: int = 5000) -> float:
    """
    Compute circuit expressibility as KL divergence from Haar random distribution.
    Following Sim et al. (2019).

    Args:
        qc: Quantum circuit object
        n_samples: Number of random parameter samples

    Returns:
        Expressibility score (lower = more expressive)
    """
    from scipy.stats import entropy
    fidelities = []

    for _ in range(n_samples):
        params1 = np.random.uniform(0, 2 * np.pi, qc.param_shape)
        params2 = np.random.uniform(0, 2 * np.pi, qc.param_shape)
        inputs = np.random.uniform(0, 1, qc.n_qubits)

        # Get state vectors (requires statevector simulator)
        sv1 = qml.state()(inputs, params1)
        sv2 = qml.state()(inputs, params2)

        fidelity = abs(np.dot(np.conj(sv1), sv2)) ** 2
        fidelities.append(fidelity)

    # Compare to Haar distribution
    haar_fidelities = np.random.beta(1, 2 ** qc.n_qubits - 1, n_samples)

    hist_pqc, bins = np.histogram(fidelities, bins=75, range=(0, 1), density=True)
    hist_haar, _ = np.histogram(haar_fidelities, bins=bins, density=True)

    # KL divergence
    hist_pqc = np.clip(hist_pqc, 1e-10, None)
    hist_haar = np.clip(hist_haar, 1e-10, None)

    return float(entropy(hist_pqc, hist_haar))
