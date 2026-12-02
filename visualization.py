"""
Visualization Module for QSVM Pipeline.
Generates:
  1. Quantum Feature Map decomposed circuit diagram.
  2. Seaborn heatmap of the Quantum Fidelity Kernel matrix.
  3. Confusion matrices (QSVM standalone and side-by-side classical comparison).
  4. Accuracy comparison bar chart.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, Any, Optional
from qiskit import QuantumCircuit


def plot_circuit_diagram(
    feature_map: QuantumCircuit,
    save_path: Optional[str] = "outputs/plots/quantum_feature_map_circuit.png"
) -> plt.Figure:
    """
    Renders and saves the decomposed ZZFeatureMap circuit diagram using Matplotlib.

    Parameters:
        feature_map: Configured ZZFeatureMap.
        save_path: Filepath where the diagram will be saved.

    Returns:
        Matplotlib figure instance.
    """
    print(f"\n[*] Generating Quantum Circuit Diagram...")
    decomposed = feature_map

    # Draw circuit using qiskit's mpl drawer
    fig = decomposed.draw(output="mpl", style="iqp", fold=25)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"    [+] Saved circuit diagram to: {save_path}")

    return fig


def plot_kernel_matrix_heatmap(
    K_train: np.ndarray,
    save_path: Optional[str] = "outputs/plots/quantum_kernel_heatmap.png",
    max_display_samples: int = 50
) -> plt.Figure:
    """
    Plots a Seaborn heatmap representing the Quantum Fidelity Kernel matrix
    K(x_i, x_j) = |<Phi(x_i) | Phi(x_j)>|^2.

    Parameters:
        K_train: Computed square quantum kernel Gram matrix.
        save_path: Destination path for saved PNG.
        max_display_samples: Max rows/cols to visualize for clear visual perception.

    Returns:
        Matplotlib figure instance.
    """
    print(f"[*] Generating Quantum Kernel Heatmap...")
    # If matrix is large, take representative top-left block for aesthetic clarity
    display_dim = min(K_train.shape[0], max_display_samples)
    K_sub = K_train[:display_dim, :display_dim]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        K_sub,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": r"Quantum State Fidelity $|\langle \Phi(x_i) | \Phi(x_j) \rangle|^2$"},
        ax=ax,
        square=True
    )

    ax.set_title(f"Quantum Fidelity Kernel Matrix Heatmap (First {display_dim} Samples)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Sample Index $j$", fontsize=11)
    ax.set_ylabel("Sample Index $i$", fontsize=11)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"    [+] Saved kernel heatmap to: {save_path}")

    return fig


def plot_confusion_matrices(
    qsvm_cm: np.ndarray,
    classical_cm: np.ndarray,
    target_names: np.ndarray,
    save_path: Optional[str] = "outputs/plots/confusion_matrices_comparison.png"
) -> plt.Figure:
    """
    Plots side-by-side confusion matrices for QSVM and Classical RBF-SVM.

    Parameters:
        qsvm_cm: Confusion matrix for QSVM.
        classical_cm: Confusion matrix for Classical RBF-SVM.
        target_names: Class labels (e.g. ['malignant', 'benign']).
        save_path: Destination path for saved PNG.

    Returns:
        Matplotlib figure instance.
    """
    print(f"[*] Generating Confusion Matrices...")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Quantum SVM Heatmap
    sns.heatmap(
        qsvm_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=False,
        ax=axes[0]
    )
    axes[0].set_title("Quantum SVM (ZZ-Kernel)\nConfusion Matrix", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Class", fontsize=11)
    axes[0].set_ylabel("True Class", fontsize=11)

    # 2. Classical SVM Heatmap
    sns.heatmap(
        classical_cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=False,
        ax=axes[1]
    )
    axes[1].set_title("Classical SVM (RBF-Kernel)\nConfusion Matrix", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Class", fontsize=11)
    axes[1].set_ylabel("True Class", fontsize=11)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"    [+] Saved confusion matrices to: {save_path}")

    return fig


def plot_accuracy_comparison(
    qsvm_results: Dict[str, Any],
    classical_results: Dict[str, Any],
    save_path: Optional[str] = "outputs/plots/accuracy_benchmark.png"
) -> plt.Figure:
    """
    Plots a side-by-side grouped bar chart comparing Train and Test accuracies.
    """
    print(f"[*] Generating Accuracy Benchmark Bar Chart...")
    models = ["Quantum SVM", "Classical RBF-SVM"]
    train_scores = [qsvm_results["train_accuracy"] * 100, classical_results["train_accuracy"] * 100]
    test_scores = [qsvm_results["test_accuracy"] * 100, classical_results["test_accuracy"] * 100]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    rects1 = ax.bar(x - width/2, train_scores, width, label="Train Accuracy", color="#3b82f6", alpha=0.9)
    rects2 = ax.bar(x + width/2, test_scores, width, label="Test Accuracy", color="#10b981", alpha=0.9)

    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Model Generalization: Train vs. Test Accuracy", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Label bars with exact values
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=10, fontweight="bold"
        )

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"    [+] Saved accuracy benchmark to: {save_path}")

    return fig

