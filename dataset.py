"""
Data Preprocessing and Pipeline Module for QSVM.
Handles dataset loading, stratified splitting, scaling, PCA feature reduction,
and quantum angle normalization into [-pi, pi].
"""

import numpy as np
import hashlib
from numbers import Integral, Real
from typing import Tuple, Dict, Any, Optional
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.utils import resample


def load_and_preprocess_data(
    n_components: int = 4,
    test_size: float = 0.25,
    random_state: int = 42,
    max_samples: Optional[int] = None,
    angle_range: Tuple[float, float] = (-np.pi, np.pi)
) -> Dict[str, Any]:
    """
    Loads Wisconsin Breast Cancer dataset and performs a leakage-free preprocessing pipeline:
      1. Optional stratified subsampling (for rapid execution on quantum simulator).
      2. Stratified 75% Train / 25% Test split.
      3. StandardScaler standardization (mean=0, std=1).
      4. PCA dimensionality reduction down to 4 features (1 qubit per component).
      5. MinMaxScaler scaling to angle range [-pi, pi] for quantum rotation gates.

    Parameters:
        n_components: Target PCA dimension (4 features for 4-qubit circuit).
        test_size: Fraction of data for testing (default 0.25 for 75/25 split).
        random_state: Seed for reproducibility.
        max_samples: If set, selects a balanced stratified subset for fast demos.
        angle_range: Target range for quantum phase/rotation encoding [-pi, pi].

    Returns:
        Dictionary containing processed train/test arrays, labels, scalers, and metadata.
    """
    print("=" * 70)
    print(" STEP 1: DATASET INGESTION & QUANTUM PREPROCESSING PIPELINE")
    print("=" * 70)

    # 1. Load raw dataset
    cancer = load_breast_cancer()
    X_raw, y_raw = cancer.data, cancer.target
    feature_names = cancer.feature_names
    target_names = cancer.target_names

    print(f"[*] Raw Dataset Loaded: Wisconsin Diagnostic Breast Cancer (WDBC)")
    print(f"    - Total instances: {X_raw.shape[0]}")
    print(f"    - Original feature dimensionality: {X_raw.shape[1]}")
    print(f"    - Target classes: {target_names[0]} (0, Malignant) vs {target_names[1]} (1, Benign)")
    print(f"    - Class distribution: {np.sum(y_raw == 0)} Malignant, {np.sum(y_raw == 1)} Benign")

    # 2. Optional stratified subsampling for quick simulator runs
    indices = np.arange(len(y_raw))
    if max_samples is not None and (isinstance(max_samples, bool) or
            not isinstance(max_samples, Integral) or not 1 <= max_samples <= len(y_raw)):
        raise ValueError(f"max_samples must be between 1 and {len(y_raw)}.")
    if isinstance(test_size, bool) or not isinstance(test_size, Real) or not 0 < test_size < 1:
        raise ValueError("test_size must be a fraction strictly between 0 and 1.")
    size = len(y_raw) if max_samples is None else max_samples
    n_test = int(np.ceil(size * test_size))
    n_train = size - n_test
    if min(n_train, n_test) < len(target_names):
        raise ValueError("Both stratified partitions must have space for both classes.")
    if (isinstance(n_components, bool) or not isinstance(n_components, Integral)
            or not 1 <= n_components <= min(n_train - 1, X_raw.shape[1])):
        raise ValueError("n_components must fit the feature count and the rank bound of centered training data.")
    bounds = np.asarray(angle_range)
    if (bounds.shape != (2,) or bounds.dtype.kind not in "fiu" or
            not np.isfinite(bounds).all() or bounds[0] >= bounds[1]):
        raise ValueError("angle_range must contain two increasing finite bounds.")
    if max_samples is not None and max_samples < len(y_raw):
        # Perform stratified subsampling
        if len(indices) - max_samples < len(target_names):
            # The unused remainder need not contain both classes.
            indices = resample(indices, replace=False, n_samples=max_samples,
                               stratify=y_raw, random_state=random_state)
        else:
            _, indices = train_test_split(indices, test_size=max_samples,
                                          stratify=y_raw, random_state=random_state)
        X_sub, y_sub = X_raw[indices], y_raw[indices]
        print(f"[*] Subsampling applied for rapid quantum simulation:")
        print(f"    - Selected {len(y_sub)} stratified samples ({np.sum(y_sub == 0)} Malignant / {np.sum(y_sub == 1)} Benign)")
        X_selected, y_selected = X_sub, y_sub
    else:
        X_selected, y_selected = X_raw, y_raw
        print(f"[*] Using complete dataset of {len(y_selected)} samples.")

    # 3. Stratified Train/Test Split (75% Train, 25% Test)
    X_train_raw, X_test_raw, y_train, y_test, train_ids, test_ids = train_test_split(
        X_selected,
        y_selected,
        indices,
        test_size=test_size,
        stratify=y_selected,
        random_state=random_state
    )

    print(f"\n[*] Stratified Train/Test Split (test fraction {test_size:g}):")
    print(f"    - Training samples: {X_train_raw.shape[0]} ({np.sum(y_train == 0)} Malignant / {np.sum(y_train == 1)} Benign)")
    print(f"    - Testing samples:  {X_test_raw.shape[0]} ({np.sum(y_test == 0)} Malignant / {np.sum(y_test == 1)} Benign)")

    # 4. Standard Scaling (Z-score normalization)
    # Fit strictly on train set to prevent test data leakage
    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train_raw)
    X_test_std = std_scaler.transform(X_test_raw)

    # 5. Principal Component Analysis (PCA) to 4 dimensions
    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)

    explained_var = pca.explained_variance_ratio_
    total_var = np.sum(explained_var)
    print(f"\n[*] Principal Component Analysis (PCA) Reduction to {n_components} Dimensions:")
    for idx, var in enumerate(explained_var, start=1):
        print(f"    - PC{idx} Explained Variance: {var * 100:.2f}%")
    print(f"    - Cumulative Explained Variance: {total_var * 100:.2f}%")

    # 6. Quantum Angle Normalization into [-pi, pi]
    # Fit training endpoints only. Held-out values may extrapolate beyond them.
    angle_scaler = MinMaxScaler(feature_range=angle_range)
    X_train_quantum = angle_scaler.fit_transform(X_train_pca)
    X_test_quantum = angle_scaler.transform(X_test_pca)

    print(f"\n[*] Quantum Feature Angle Normalization:")
    print(f"    - Training range: [{angle_range[0]:.4f}, {angle_range[1]:.4f}] radians")
    print(f"    - Train Min/Max: [{X_train_quantum.min():.4f}, {X_train_quantum.max():.4f}]")
    print(f"    - Test Min/Max:  [{X_test_quantum.min():.4f}, {X_test_quantum.max():.4f}]")

    return {
        "X_test_raw": X_test_raw,
        "X_test_standardized": X_test_std,
        "dataset_sha256": hashlib.sha256(X_raw.astype("<f8").tobytes() +
                                         y_raw.astype("<i8").tobytes()).hexdigest(),
        "train_ids": train_ids,
        "test_ids": test_ids,
        "X_train": X_train_quantum,
        "X_test": X_test_quantum,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_pca": X_train_pca,  # PCA unscaled angles for classical baseline
        "X_test_pca": X_test_pca,
        "target_names": target_names,
        "feature_names": feature_names,
        "pca": pca,
        "std_scaler": std_scaler,
        "angle_scaler": angle_scaler
    }

