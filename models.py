"""
Model Training and Benchmarking Module.
Implements Quantum Support Vector Classifier (using precomputed fidelity matrix)
and Classical RBF-Kernel Support Vector Classifier baseline.
"""

from typing import Dict, Any
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train_and_evaluate_qsvm(
    K_train: np.ndarray,
    K_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    target_names: np.ndarray,
    C: float = 1.0,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Trains a Support Vector Classifier using precomputed Quantum Fidelity Kernel matrices.

    Parameters:
        K_train: Quantum Kernel Gram matrix for training (n_train, n_train).
        K_test: Quantum Kernel Gram matrix for testing (n_test, n_train).
        y_train: Training labels (0: Malignant, 1: Benign).
        y_test: Testing labels.
        target_names: Class label names.
        C: Regularization parameter.
        random_state: Random state seed.

    Returns:
        Dictionary containing trained model, predictions, metrics, and confusion matrix.
    """
    print("\n" + "=" * 70)
    print(" STEP 4: QUANTUM SUPPORT VECTOR MACHINE (QSVM) TRAINING & EVALUATION")
    print("=" * 70)

    # Instantiate SVC with precomputed kernel
    qsvm = SVC(kernel="precomputed", C=C, random_state=random_state)

    print(f"[*] Training QSVM with precomputed Quantum Kernel (C={C})...")
    qsvm.fit(K_train, y_train)

    # In-sample (train) and out-of-sample (test) predictions
    y_train_pred = qsvm.predict(K_train)
    y_test_pred = qsvm.predict(K_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    report = classification_report(y_test, y_test_pred, labels=[0, 1], target_names=target_names,
                                   zero_division=np.nan)

    print(f"[+] QSVM Training Completed.")
    print(f"    - Number of Support Vectors: {len(qsvm.support_)} / {len(y_train)}")
    print(f"    - Train Accuracy: {train_acc * 100:.2f}%")
    print(f"    - Test Accuracy:  {test_acc * 100:.2f}%")
    print(f"\n[*] QSVM Classification Report:\n{report}")
    print(f"[*] QSVM Confusion Matrix:\n{cm}")

    return {
        "model": qsvm,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "confusion_matrix": cm,
        "classification_report": report
    }


def train_and_evaluate_classical_baseline(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    target_names: np.ndarray,
    C: float = 1.0,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Trains a classical Support Vector Classifier with Radial Basis Function (RBF)
    kernel on the exact same PCA-reduced dataset for direct comparison.

    Parameters:
        X_train: PCA-reduced training features.
        X_test: PCA-reduced testing features.
        y_train: Training labels.
        y_test: Testing labels.
        target_names: Class label names.
        C: Regularization parameter.
        random_state: Random state seed.

    Returns:
        Dictionary containing trained baseline model, predictions, and metrics.
    """
    print("\n" + "=" * 70)
    print(" STEP 5: CLASSICAL BASELINE (RBF-KERNEL SVM) BENCHMARK")
    print("=" * 70)

    # Classical SVM with RBF kernel
    rbf_svm = SVC(kernel="rbf", C=C, random_state=random_state)

    print(f"[*] Training Classical RBF-SVM on PCA features (C={C}, kernel='rbf')...")
    rbf_svm.fit(X_train, y_train)

    y_train_pred = rbf_svm.predict(X_train)
    y_test_pred = rbf_svm.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    report = classification_report(y_test, y_test_pred, labels=[0, 1], target_names=target_names,
                                   zero_division=np.nan)

    print(f"[+] Classical RBF-SVM Training Completed.")
    print(f"    - Number of Support Vectors: {len(rbf_svm.support_)} / {len(y_train)}")
    print(f"    - Train Accuracy: {train_acc * 100:.2f}%")
    print(f"    - Test Accuracy:  {test_acc * 100:.2f}%")
    print(f"\n[*] Classical RBF-SVM Classification Report:\n{report}")
    print(f"[*] Classical RBF-SVM Confusion Matrix:\n{cm}")

    return {
        "model": rbf_svm,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "confusion_matrix": cm,
        "classification_report": report
    }


def display_comparative_summary(
    qsvm_results: Dict[str, Any],
    classical_results: Dict[str, Any]
) -> None:
    """
    Prints a clear side-by-side comparison table between Quantum and Classical SVM.
    """
    print("\n" + "=" * 70)
    print(" PERFORMANCE BENCHMARK: QUANTUM SVM vs. CLASSICAL RBF SVM")
    print("=" * 70)

    header = f"{'Metric':<25} | {'Quantum SVM (ZZ-Kernel)':<25} | {'Classical SVM (RBF)':<25}"
    separator = "-" * len(header)
    print(header)
    print(separator)

    q_test = f"{qsvm_results['test_accuracy'] * 100:.2f}%"
    c_test = f"{classical_results['test_accuracy'] * 100:.2f}%"
    print(f"{'Test Accuracy':<25} | {q_test:<25} | {c_test:<25}")

    q_train = f"{qsvm_results['train_accuracy'] * 100:.2f}%"
    c_train = f"{classical_results['train_accuracy'] * 100:.2f}%"
    print(f"{'Train Accuracy':<25} | {q_train:<25} | {c_train:<25}")

    q_sv = f"{len(qsvm_results['model'].support_)}"
    c_sv = f"{len(classical_results['model'].support_)}"
    print(f"{'Support Vectors Count':<25} | {q_sv:<25} | {c_sv:<25}")
    print(separator)

    diff = (qsvm_results['test_accuracy'] - classical_results['test_accuracy']) * 100
    if diff > 0:
        verdict = f"Quantum SVM led by {diff:.2f} percentage points on this split."
    elif diff < 0:
        verdict = f"Classical RBF-SVM led by {abs(diff):.2f} percentage points on this split."
    else:
        verdict = f"Both Quantum and Classical SVM achieved identical test accuracy."
    print(f"[Summary Conclusion] {verdict}")
    print("=" * 70)

