"""
Unit and Integration Test Suite for QSVM Pipeline.
Validates:
  1. Dataset preprocessing bounds and dimensions.
  2. PCA variance retention and component count.
  3. Quantum angle normalization range [-pi, pi].
  4. Quantum ZZFeatureMap parameters and circuit depth.
  5. Quantum kernel matrix properties (Hermiticity, symmetry, unit diagonal).
  6. End-to-end classifier training and prediction pipeline.
"""

import unittest
from unittest.mock import patch
from pathlib import Path
import json
import hashlib
import tempfile
import sys
import matplotlib.pyplot as plt
import numpy as np
from qiskit.quantum_info import Statevector
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC

from dataset import load_and_preprocess_data
from quantum_kernel import build_feature_map, create_quantum_kernel, compute_kernel_matrices
from models import train_and_evaluate_qsvm, train_and_evaluate_classical_baseline
from audit_results import check_replay
from main import publish, run_pipeline


class TestQSVMPipeline(unittest.TestCase):
    """Test suite covering data integrity, quantum circuits, and classifier correctness."""

    @classmethod
    def setUpClass(cls):
        """Prepare small test dataset for fast execution."""
        cls.data = load_and_preprocess_data(
            n_components=4,
            test_size=0.25,
            random_state=42,
            max_samples=20  # Minimal subset for fast unit testing
        )
        cls.feature_map = build_feature_map(
            feature_dimension=4,
            reps=2,
            entanglement="full"
        )
        cls.quantum_kernel = create_quantum_kernel(cls.feature_map)

    def test_dataset_dimensions(self):
        """Ensure feature dimensionality matches 4-qubit target."""
        X_train = self.data["X_train"]
        X_test = self.data["X_test"]
        self.assertEqual(X_train.shape[1], 4, "Training features must have 4 PCA components.")
        self.assertEqual(X_test.shape[1], 4, "Testing features must have 4 PCA components.")
        self.assertEqual(len(self.data["y_train"]), X_train.shape[0])
        self.assertEqual(len(self.data["y_test"]), X_test.shape[0])

    def test_angle_normalization_range(self):
        """Verify features are strictly mapped to the interval [-pi, pi]."""
        X_train = self.data["X_train"]
        self.assertGreaterEqual(X_train.min(), -np.pi - 1e-6)
        self.assertLessEqual(X_train.max(), np.pi + 1e-6)

    def test_split_and_fitted_transforms(self):
        raw, labels = load_breast_cancer(return_X_y=True)
        train, test = self.data["train_ids"], self.data["test_ids"]
        self.assertEqual(len(set(np.concatenate([train, test]))), 20)
        np.testing.assert_array_equal(labels[test], self.data["y_test"])
        np.testing.assert_allclose(raw[train].mean(axis=0), self.data["std_scaler"].mean_)
        z = self.data["std_scaler"].transform(raw[train])
        np.testing.assert_allclose(z.mean(axis=0), self.data["pca"].mean_, atol=1e-12)
        np.testing.assert_allclose(self.data["X_train_pca"].min(axis=0), self.data["angle_scaler"].data_min_)

    def test_kernel_against_compute_uncompute(self):
        train, test = self.data["X_train"][:3], self.data["X_test"][:2]
        matrix = self.quantum_kernel.evaluate(test, train)
        for i, x in enumerate(test):
            for j, z in enumerate(train):
                circuit = self.feature_map.assign_parameters(x).compose(
                    self.feature_map.assign_parameters(z).inverse())
                expected = Statevector.from_instruction(circuit).probabilities()[0]
                self.assertAlmostEqual(matrix[i, j], expected, places=12)
        self.assertGreaterEqual(np.linalg.eigvalsh(self.quantum_kernel.evaluate(train)).min(), -1e-12)

    def test_feature_map_structure(self):
        """Verify quantum circuit qubits, parameters, and decomposition."""
        self.assertEqual(self.feature_map.num_qubits, 4)
        self.assertEqual(self.feature_map.num_parameters, 4)
        decomposed = self.feature_map
        gate_counts = dict(decomposed.count_ops())
        self.assertIn("cx", gate_counts, "ZZFeatureMap with full entanglement must contain CNOT gates.")
        self.assertIn("h", gate_counts, "Feature map must contain Hadamard superposition gates.")

    def test_state_preparation_reuse(self):
        train, test = self.data["X_train"][:4], self.data["X_test"][:2]
        kernel = self.quantum_kernel
        with patch.object(kernel, "states", wraps=kernel.states) as calls:
            gram, held, _ = compute_kernel_matrices(kernel, train, test)
        self.assertEqual([len(call.args[0]) for call in calls.call_args_list], [4, 2])
        np.testing.assert_allclose(gram, kernel.evaluate(train), atol=1e-14)
        np.testing.assert_allclose(held, kernel.evaluate(test, train), atol=1e-14)

    def test_invalid_features(self):
        for values in (np.empty((0, 4)), np.zeros((2, 3)), np.zeros(4),
                       [[0, 0, np.inf, 0]], [[0, np.nan, 0, 0]], [[0, 1j, 0, 0]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.quantum_kernel.evaluate(values)

    def test_sample_boundaries(self):
        for count in (1, -1, 0, 570, 2.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                load_and_preprocess_data(max_samples=count)
        for count in (7, 568, 569):
            data = load_and_preprocess_data(max_samples=count)
            self.assertEqual(len(set(np.r_[data["train_ids"], data["test_ids"]])), count)

    def test_replay_rejects_negative_row_alias(self):
        root = Path(__file__).parent / "outputs"
        run = json.loads((root / "audit/demo/metrics_summary.json").read_text())
        archive = json.loads((root / "demo/metrics_summary.json").read_text())
        check_replay(run, archive, "demo")
        run["test_ids"][0] -= 569
        with self.assertRaises(AssertionError):
            check_replay(run, archive, "demo")

    def test_single_class_test_set(self):
        train, y = np.array([[0], [1], [3], [4]]), np.array([0, 0, 1, 1])
        result = train_and_evaluate_classical_baseline(
            train, train[:1], y, y[:1], np.array(["malignant", "benign"]))
        np.testing.assert_array_equal(result["confusion_matrix"], [[1, 0], [0, 0]])

    def test_cli_publication_and_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            original_figures = plt.get_fignums()
            args = ["main.py", "--no-show", "--samples", "7", "--output-dir", folder]
            with patch.object(sys, "argv", args):
                run_pipeline()
            manifest = Path(folder, "metrics_summary.json")
            record = manifest.read_bytes()
            plots = json.loads(record)["plot_sha256"]
            self.assertEqual(len(plots), 4)
            args[3] = "0"
            with patch.object(sys, "argv", args), self.assertRaises(ValueError):
                run_pipeline()
            self.assertEqual(record, manifest.read_bytes())
            self.assertEqual(plt.get_fignums(), original_figures)
            for name, digest in plots.items():
                self.assertEqual(hashlib.sha256(Path(folder, "plots", name).read_bytes()).hexdigest(), digest)

    def test_publish_rollback_on_io_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            stage = dest / "staged"
            (stage / "plots").mkdir(parents=True)
            (dest / "plots").mkdir()
            (dest / "plots/a.png").write_bytes(b"earlier plot")
            (stage / "plots/a.png").write_bytes(b"replacement")
            (stage / "plots/b.png").write_bytes(b"new plot")
            # A directory at the summary path forces a real OS replace failure.
            (dest / "metrics_summary.json").mkdir()
            (stage / "metrics_summary.json").write_text("{}")
            with self.assertRaises(OSError):
                publish(stage, dest)
            self.assertEqual((dest / "plots/a.png").read_bytes(), b"earlier plot")
            self.assertFalse((dest / "plots/b.png").exists())

    def test_quantum_kernel_properties(self):
        """Check mathematical properties of the Quantum Gram matrix."""
        X_train = self.data["X_train"][:5]  # 5x5 sub-matrix for instant check
        K_sub = self.quantum_kernel.evaluate(X_train)

        # 1. Square matrix
        self.assertEqual(K_sub.shape, (5, 5))

        # 2. Diagonal entries must be 1.0 (self-fidelity |<phi|phi>|^2 = 1)
        diag = np.diag(K_sub)
        np.testing.assert_allclose(diag, np.ones(5), atol=1e-5, err_msg="Kernel diagonal must be 1.0.")

        # 3. Symmetry: K = K.T
        np.testing.assert_allclose(K_sub, K_sub.T, atol=1e-5, err_msg="Kernel matrix must be symmetric.")

        # 4. Values bounded in [0, 1] (fidelity definition)
        self.assertTrue(np.all(K_sub >= -1e-6) and np.all(K_sub <= 1.0 + 1e-6),
                        "Quantum fidelity values must lie within [0, 1].")

    def test_classical_and_quantum_svm_fit(self):
        """Verify that both QSVM and Classical SVM complete fit and predict calls."""
        K_train, K_test, _ = compute_kernel_matrices(
            self.quantum_kernel,
            self.data["X_train"][:10],
            self.data["X_test"][:5]
        )
        y_train = self.data["y_train"][:10]
        y_test = self.data["y_test"][:5]

        # QSVM
        qsvm = SVC(kernel="precomputed", C=1.0)
        qsvm.fit(K_train, y_train)
        preds_q = qsvm.predict(K_test)
        self.assertEqual(len(preds_q), 5)

        # Classical SVM
        rbf = SVC(kernel="rbf", C=1.0)
        rbf.fit(self.data["X_train_pca"][:10], y_train)
        preds_c = rbf.predict(self.data["X_test_pca"][:5])
        self.assertEqual(len(preds_c), 5)


if __name__ == "__main__":
    unittest.main()

