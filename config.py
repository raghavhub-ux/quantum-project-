"""
Configuration module for Quantum Support Vector Machine (QSVM) Project.
Contains hyperparameters, simulation settings, and file paths.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class QSVMConfig:
    """Project-wide hyperparameters and configuration settings."""
    # Random seed for reproducible results
    random_state: int = 42

    # Dataset & Preprocessing parameters
    test_size: float = 0.25
    n_components: int = 4  # Reduced dimensionality for 4-qubit quantum simulator
    angle_min: float = -np.pi
    angle_max: float = np.pi
    revised_center: float = np.pi
    revised_half_width: float = 0.5

    # Subsampling configuration (for viva/interactive execution vs. full benchmark)
    # 100 samples (75 train / 25 test) provides fast runtime (~20s) for viva demos.
    # Set max_samples=None to run the complete 569-sample dataset.
    demo_samples: int = 100

    # Quantum Circuit Parameters
    feature_map_reps: int = 2
    entanglement: str = "full"  # All-to-all entanglement between qubits

    # Classical SVM Baseline Parameters
    svm_c: float = 1.0

    # Output directories
    output_dir: str = "outputs/latest"


# Default singleton config instance
DEFAULT_CONFIG = QSVMConfig()

