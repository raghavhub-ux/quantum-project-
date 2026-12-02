"""
Quantum Kernel Construction Module.
Defines the parameterized ZZFeatureMap and computes the Fidelity Quantum Kernel
matrices using exact Qiskit statevectors.
"""

import time
import numpy as np
from typing import Tuple, Dict

from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector


class ExactFidelityKernel:
    """Squared overlaps of normalized Qiskit statevectors, without shot sampling."""

    def __init__(self, feature_map):
        self.feature_map = feature_map

    def states(self, rows):
        rows = np.asarray(rows)
        if (rows.ndim != 2 or rows.shape[0] == 0 or
                rows.shape[1] != self.feature_map.num_parameters):
            raise ValueError(f"Expected a nonempty matrix with {self.feature_map.num_parameters} feature columns.")
        if rows.dtype.kind not in "fiu" or not np.isfinite(rows).all():
            raise ValueError("Feature angles must be finite real numbers.")
        return np.stack([
            Statevector.from_instruction(self.feature_map.assign_parameters(row)).data
            for row in rows
        ])

    def evaluate(self, x_vec, y_vec=None):
        x = self.states(x_vec)
        y = x if y_vec is None else self.states(y_vec)
        return self.overlaps(x, y)

    @staticmethod
    def overlaps(left, right):
        return np.abs(left @ right.conj().T) ** 2


def build_feature_map(
    feature_dimension: int = 4,
    reps: int = 2,
    entanglement: str = "full"
) -> QuantumCircuit:
    """
    Constructs a 4-qubit ZZFeatureMap quantum circuit for non-linear Hilbert space embedding.

    Mathematical formulation:
      Up to a global phase, a layer is exp(-i [sum_j phi_j Z_j +
      sum_{j<k} phi_jk Z_j Z_k]) H^(tensor n); repeat the layer reps times.
      where:
        phi_j(x) = x_j
        phi_{jk}(x) = (pi - x_j) * (pi - x_k)

    Parameters:
        feature_dimension: Number of qubits / classical features (4).
        reps: Repetitions of Hadamard + entangling layer (2).
        entanglement: Entanglement topology ('full' for complete graph connectivity).

    Returns:
        Configured ZZFeatureMap circuit.
    """
    print("\n" + "=" * 70)
    print(" STEP 2: QUANTUM FEATURE MAP & CIRCUIT CONSTRUCTION")
    print("=" * 70)

    feature_map = zz_feature_map(
        feature_dimension=feature_dimension,
        reps=reps,
        entanglement=entanglement
    )

    decomposed_circuit = feature_map

    print(f"[*] Instantiated ZZFeatureMap:")
    print(f"    - Feature dimension / Qubits: {feature_dimension}")
    print(f"    - Layer repetitions (reps): {reps}")
    print(f"    - Entanglement topology: '{entanglement}'")
    print(f"    - Decomposed gate count: {dict(decomposed_circuit.count_ops())}")
    print(f"    - Circuit depth: {decomposed_circuit.depth()}")
    print(f"    - Number of circuit parameters: {feature_map.num_parameters}")

    return feature_map


def create_quantum_kernel(feature_map: QuantumCircuit) -> ExactFidelityKernel:
    """
    Instantiates the exact statevector kernel based on transition fidelity:
      K(x_i, x_j) = |<Phi(x_i) | Phi(x_j)>|^2
                  = |<0| U^dagger(x_i) U(x_j) |0>|^2

    Parameters:
        feature_map: ZZFeatureMap instance.

    Returns:
        ExactFidelityKernel instance ready for matrix evaluation.
    """
    print("\n" + "=" * 70)
    print(" STEP 3: QUANTUM FIDELITY KERNEL SETUP")
    print("=" * 70)

    quantum_kernel = ExactFidelityKernel(feature_map)

    print("[*] ExactFidelityKernel initialized:")
    print("    - Evaluation: exact statevector overlap (no shots)")
    print(f"    - Underlying fidelity metric: Transition probability to ground state |0...0>")

    return quantum_kernel


def compute_kernel_matrices(
    quantum_kernel: ExactFidelityKernel,
    X_train: np.ndarray,
    X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Computes both the train-train and test-train quantum kernel Gram matrices.

    Parameters:
        quantum_kernel: Instantiated exact fidelity kernel.
        X_train: Preprocessed quantum training features (n_train, 4).
        X_test: Preprocessed quantum testing features (n_test, 4).

    Returns:
        K_train: Quantum Kernel matrix for training (n_train, n_train).
        K_test: Quantum Kernel matrix for testing (n_test, n_train).
        timings: Dictionary containing execution durations in seconds.
    """
    n_train = X_train.shape[0]
    n_test = X_test.shape[0]

    print(f"\n[*] Evaluating Training Kernel Matrix K_train ({n_train}x{n_train})...")
    start_train = time.perf_counter()
    states_train = quantum_kernel.states(X_train)
    K_train = quantum_kernel.overlaps(states_train, states_train)
    elapsed_train = time.perf_counter() - start_train
    print(f"    [+] Completed K_train in {elapsed_train:.2f} seconds.")
    print(f"    - Symmetry check (max |K - K^T|): {np.max(np.abs(K_train - K_train.T)):.2e}")
    print(f"    - Diagonal range [min, max]: [{np.min(np.diag(K_train)):.4f}, {np.max(np.diag(K_train)):.4f}]")

    print(f"\n[*] Evaluating Testing Kernel Matrix K_test ({n_test}x{n_train})...")
    start_test = time.perf_counter()
    K_test = quantum_kernel.overlaps(quantum_kernel.states(X_test), states_train)
    elapsed_test = time.perf_counter() - start_test
    print(f"    [+] Completed K_test in {elapsed_test:.2f} seconds.")
    print(f"    - K_test value range: [{np.min(K_test):.4f}, {np.max(K_test):.4f}]")

    timings = {
        "train_time_sec": elapsed_train,
        "test_time_sec": elapsed_test,
        "total_time_sec": elapsed_train + elapsed_test
    }

    return K_train, K_test, timings

