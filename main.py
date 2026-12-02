"""
Main Orchestration Pipeline for Quantum Support Vector Machine (QSVM).
B.Tech 2nd-Year CSE Capstone Project: Hybrid Quantum-Classical Classification.

Workflow:
  1. Dataset loading, standardization, 4-component PCA, and [-pi, pi] angle mapping.
  2. Quantum ZZFeatureMap circuit construction and decomposition.
  3. Quantum Fidelity Kernel matrix evaluation (Compute-Uncompute state overlap).
  4. Quantum Support Vector Classifier training with precomputed kernel.
  5. Classical RBF-Kernel SVM training as baseline benchmark.
  6. Visualizations: Circuit diagram, Kernel heatmap, Confusion matrices, and Accuracies.
"""

import os
import hashlib
import platform
import tempfile
import shutil
from pathlib import Path
from importlib.metadata import version
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np

from config import DEFAULT_CONFIG, QSVMConfig
from dataset import load_and_preprocess_data
from quantum_kernel import build_feature_map, create_quantum_kernel, compute_kernel_matrices
from models import train_and_evaluate_qsvm, train_and_evaluate_classical_baseline, display_comparative_summary
from visualization import (
    plot_circuit_diagram,
    plot_kernel_matrix_heatmap,
    plot_confusion_matrices,
    plot_accuracy_comparison
)


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for pipeline execution."""
    parser = argparse.ArgumentParser(
        description="Hybrid Quantum-Classical Support Vector Machine (QSVM) Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "full"],
        default="demo",
        help="Execution mode: 'demo' (100 samples, fast for viva/evaluator review) or 'full' (all 569 samples)."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Explicitly override total sample count (e.g. --samples 100)."
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display interactive Matplotlib windows (save to disk only)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_CONFIG.output_dir,
        help="Directory to save artifacts and plots."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--original-range", action="store_true", help="Wide angles, matched inputs (report ablation).")
    group.add_argument("--legacy", action="store_true", help="GitHub comparison: wide angles and raw PCA for RBF, replayed with exact fidelities.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.random_state)
    return parser.parse_args()


def run_pipeline():
    """Executes the full hybrid quantum-classical machine learning pipeline."""
    args = parse_arguments()
    config = QSVMConfig(random_state=args.seed)
    if args.no_show:
        plt.switch_backend("Agg")
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    original_figures = set(plt.get_fignums())
    try:
        # Build a complete run before publishing any of its artifacts.
        with tempfile.TemporaryDirectory(dir=destination) as staging:
            execute(args, config, Path(staging))
            lock = destination / ".publish.lock"
            with lock.open("x") as handle:
                handle.write(str(os.getpid()))
            try:
                publish(Path(staging), destination)
            finally:
                lock.unlink()
        print(f"[+] Results saved in {destination.resolve()}")
        if not args.no_show:
            plt.show()
    finally:
        for figure in set(plt.get_fignums()) - original_figures:
            plt.close(figure)


def publish(staging, destination):
    """Commit a staged run under the caller's lock; undo partial plot updates on error."""
    plots = destination / "plots"
    plots.mkdir(exist_ok=True)
    backups = staging / "previous"
    backups.mkdir()
    promoted = []
    try:
        for source in sorted((staging / "plots").glob("*.png")):
            target = plots / source.name
            if target.exists():
                shutil.copy2(target, backups / target.name)
            source.replace(target)
            promoted.append(target)
        (staging / "metrics_summary.json").replace(destination / "metrics_summary.json")
    except OSError:
        try:
            for target in reversed(promoted):
                previous = backups / target.name
                if previous.exists():
                    previous.replace(target)
                else:
                    target.unlink()
        except OSError as rollback_error:
            recovery = destination / f".recovery-{staging.name}"
            backups.rename(recovery)
            raise RuntimeError(f"Rollback incomplete; surviving backups are in {recovery}") from rollback_error
        raise


def execute(args, config, staging):
    angle_range = ((config.angle_min, config.angle_max) if args.legacy or args.original_range
                   else (config.revised_center - config.revised_half_width,
                         config.revised_center + config.revised_half_width))

    # Determine sample size
    if args.samples is not None:
        max_samples = args.samples
    elif args.mode == "demo":
        max_samples = config.demo_samples
    else:
        max_samples = None  # Full dataset

    plots_dir = staging / "plots"
    os.makedirs(plots_dir, exist_ok=True)

    print("\n" + "#" * 70)
    print(" QUANTUM SUPPORT VECTOR MACHINE (QSVM) HYBRID PIPELINE")
    print(f" Execution Mode: {args.mode.upper()} | Target Samples: {max_samples if max_samples else 'ALL (569)'}")
    print("#" * 70)

    # -------------------------------------------------------------
    # 1. Dataset Preprocessing & PCA
    # -------------------------------------------------------------
    data = load_and_preprocess_data(
        n_components=config.n_components,
        test_size=config.test_size,
        random_state=config.random_state,
        max_samples=max_samples,
        angle_range=angle_range
    )

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    target_names = data["target_names"]

    # -------------------------------------------------------------
    # 2. Quantum Feature Map Circuit
    # -------------------------------------------------------------
    feature_map = build_feature_map(
        feature_dimension=config.n_components,
        reps=config.feature_map_reps,
        entanglement=config.entanglement
    )

    # Render and save circuit layout diagram
    circuit_plot_path = os.path.join(plots_dir, "quantum_feature_map_circuit.png")
    plot_circuit_diagram(feature_map=feature_map, save_path=circuit_plot_path)

    # -------------------------------------------------------------
    # 3. Quantum Fidelity Kernel Computation
    # -------------------------------------------------------------
    quantum_kernel = create_quantum_kernel(feature_map=feature_map)
    K_train, K_test, timings = compute_kernel_matrices(
        quantum_kernel=quantum_kernel,
        X_train=X_train,
        X_test=X_test
    )

    # Plot Seaborn heatmap of the Quantum Kernel matrix
    heatmap_path = os.path.join(plots_dir, "quantum_kernel_heatmap.png")
    plot_kernel_matrix_heatmap(K_train=K_train, save_path=heatmap_path)

    # -------------------------------------------------------------
    # 4. Quantum Support Vector Machine Training
    # -------------------------------------------------------------
    qsvm_results = train_and_evaluate_qsvm(
        K_train=K_train,
        K_test=K_test,
        y_train=y_train,
        y_test=y_test,
        target_names=target_names,
        C=config.svm_c,
        random_state=config.random_state
    )

    # -------------------------------------------------------------
    # 5. Classical RBF Baseline Training
    # -------------------------------------------------------------
    classical_results = train_and_evaluate_classical_baseline(
        X_train=data["X_train_pca"] if args.legacy else X_train,
        X_test=data["X_test_pca"] if args.legacy else X_test,
        y_train=y_train,
        y_test=y_test,
        target_names=target_names,
        C=config.svm_c,
        random_state=config.random_state
    )

    # -------------------------------------------------------------
    # 6. Performance Summary & Visualizations
    # -------------------------------------------------------------
    display_comparative_summary(qsvm_results, classical_results)

    # Confusion matrix comparison plot
    cm_plot_path = os.path.join(plots_dir, "confusion_matrices_comparison.png")
    plot_confusion_matrices(
        qsvm_cm=qsvm_results["confusion_matrix"],
        classical_cm=classical_results["confusion_matrix"],
        target_names=target_names,
        save_path=cm_plot_path
    )

    # Accuracy benchmark grouped bar plot
    acc_plot_path = os.path.join(plots_dir, "accuracy_benchmark.png")
    plot_accuracy_comparison(
        qsvm_results=qsvm_results,
        classical_results=classical_results,
        save_path=acc_plot_path
    )

    # Save metrics JSON artifact for reporting
    metrics_summary = {
        "execution_mode": args.mode,
        "profile": "legacy" if args.legacy else "wide" if args.original_range else "revised",
        "dataset_sha256": data["dataset_sha256"],
        "python_version": platform.python_version(),
        "packages": {pkg: version(pkg) for pkg in ("numpy", "scipy", "qiskit", "scikit-learn",
                                                   "matplotlib", "seaborn", "pylatexenc")},
        "model_settings": {"C": config.svm_c, "rbf_gamma": "scale", "pca_components": config.n_components,
                           "reps": config.feature_map_reps, "entanglement": config.entanglement,
                           "test_fraction": config.test_size},
        "plot_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(plots_dir.glob("*.png"))},
        "backend": "exact Qiskit statevector",
        "seed": args.seed,
        "train_angle_interval": list(angle_range),
        "rbf_input": "unscaled PCA" if args.legacy else "same angles as QSVM",
        "pca_variance_fraction": float(data["pca"].explained_variance_ratio_.sum()),
        "confusion_matrix_order": target_names.tolist(),
        "train_ids": data["train_ids"].tolist(),
        "test_ids": data["test_ids"].tolist(),
        "sample_trace": {
            "feature_names": data["feature_names"].tolist(),
            "measurements": data["X_test_raw"].tolist(),
            "standardized": data["X_test_standardized"].tolist(),
            "pca": data["X_test_pca"].tolist(),
            "angles": X_test.tolist(),
            "first_training_fidelities": K_test[:, :3].tolist(),
        },
        "test_truth": y_test.tolist(),
        "quantum_test_predictions": qsvm_results["y_test_pred"].tolist(),
        "classical_test_predictions": classical_results["y_test_pred"].tolist(),
        "n_samples_total": len(y_train) + len(y_test),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "kernel_computation_time_seconds": timings,
        "quantum_svm": {
            "train_accuracy": float(qsvm_results["train_accuracy"]),
            "test_accuracy": float(qsvm_results["test_accuracy"]),
            "support_vectors_count": int(len(qsvm_results["model"].support_)),
            "confusion_matrix": qsvm_results["confusion_matrix"].tolist()
        },
        "classical_rbf_svm": {
            "train_accuracy": float(classical_results["train_accuracy"]),
            "test_accuracy": float(classical_results["test_accuracy"]),
            "support_vectors_count": int(len(classical_results["model"].support_)),
            "confusion_matrix": classical_results["confusion_matrix"].tolist()
        }
    }

    metrics_path = staging / "metrics_summary.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"\n[+] Saved complete experiment metrics to: {metrics_path}")
    print(f"[+] All output visualization plots saved to: {plots_dir}")



if __name__ == "__main__":
    run_pipeline()

