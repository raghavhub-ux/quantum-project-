# Hybrid Quantum Support Vector Machine (QSVM)

The [research and engineering assessment](research/ASSESSMENT.md) records the December audit, independent implementation, matched nested tuning and known limitations. For the tested Windows environment install `requirements-audit-win-py314.txt`; see the [reproduction instructions](research/REPRODUCE.md). The project is a four-qubit simulation on published diagnostic measurements.

## Reproducing the university report

Install the packages in `requirements.txt`. The current simulator computes exact squared statevector overlaps using Qiskit. The default experiment maps the four training PCA components into [π − 0.5, π + 0.5] and supplies the resulting angles to both models. Held-out angles may extrapolate. The commands below save each run separately.

```sh
python main.py --no-show --output-dir outputs/audit/demo
python main.py --mode full --no-show --output-dir outputs/audit/full
python main.py --original-range --no-show --output-dir outputs/audit/wide
python main.py --legacy --no-show --output-dir outputs/audit/legacy
python -m unittest -v
python audit_results.py
```

The last command checks predictions and archived metrics, then runs five-fold cross-validation outside the 100-row demo subset. See [audit findings](AUDIT.md). Ordinary runs write to `outputs/latest`. The following material describes the original GitHub experiment and its historical setup.

## Archived project guide
## B.Tech 2nd-Year Computer Science & Engineering Final Capstone Project

A production-ready hybrid quantum-classical machine learning pipeline implementing a **Quantum Support Vector Machine (QSVM)** for binary medical diagnostics classification (Wisconsin Diagnostic Breast Cancer dataset). 

Built using **Qiskit**, **Qiskit Machine Learning**, and **Scikit-Learn**, this project maps classical data into an exponentially large $2^n$-dimensional Hilbert space using parameterized quantum gates, computes a **Quantum Fidelity Kernel matrix** via the compute-uncompute protocol, and optimizes maximum-margin hyperplanes using a classical Support Vector Classifier (`SVC(kernel='precomputed')`).

---

## 📌 Table of Contents
1. [Project Overview & Objectives](#project-overview--objectives)
2. [Theoretical & Mathematical Formulation](#theoretical--mathematical-formulation)
   - [Hilbert Space Mapping & Quantum Feature Maps](#1-hilbert-space-mapping--quantum-feature-maps)
   - [ZZFeatureMap & Entanglement Topology](#2-zzfeaturemap--entanglement-topology)
   - [Quantum Fidelity Kernel & Compute-Uncompute Protocol](#3-quantum-fidelity-kernel--compute-uncompute-protocol)
   - [Support Vector Machine Dual Optimization](#4-support-vector-machine-dual-optimization)
3. [System Architecture](#system-architecture)
4. [Directory & Codebase Structure](#directory--codebase-structure)
5. [Prerequisites & Installation](#prerequisites--installation)
6. [How to Run](#how-to-run)
7. [Step-by-Step Pipeline Explanation](#step-by-step-pipeline-explanation)
8. [Experimental Visualizations & Results](#experimental-visualizations--results)
9. [Quantum vs. Classical Comparative Analysis](#quantum-vs-classical-comparative-analysis)
10. [B.Tech Viva Voce: Expected Questions & Model Answers](#btech-viva-voce-expected-questions--model-answers)

---

## 🎯 Project Overview & Objectives

Classical machine learning algorithms often struggle when complex nonlinear relationships cannot be efficiently separated by standard classical kernels (Linear, Polynomial, or Gaussian RBF). 

The **Quantum Support Vector Machine (QSVM)** addresses this by leveraging quantum mechanical properties—specifically **quantum superposition** and **entanglement**:
- **Quantum Feature Encoding**: Compresses high-dimensional diagnostic data via PCA into 4 orthogonal components and encodes them as rotation angles in a 4-qubit quantum state $|\Phi(\vec{x})\rangle \in \mathcal{H}^{16}$.
- **Quantum Kernel Trick**: Evaluates the inner product (fidelity) between quantum states on a quantum circuit without explicitly calculating the exponentially large feature vector.
- **Classical Optimization**: Passes the quantum kernel Gram matrix to a convex quadratic programming solver to determine support vectors and classification boundaries.
- **Benchmarking**: Compares execution time, support vector sparsity, precision, recall, and accuracy against a classical RBF-Kernel SVM.

---

## 🔬 Theoretical & Mathematical Formulation

### 1. Hilbert Space Mapping & Quantum Feature Maps
Classical data $\vec{x} \in \mathbb{R}^d$ cannot be directly inputted into a quantum register. Instead, it must be mapped to a quantum state $|\Phi(\vec{x})\rangle$ via a unitary transformation $\mathcal{U}_{\Phi}(\vec{x})$ acting on the ground state $|0\rangle^{\otimes n}$:

$$|\Phi(\vec{x})\rangle = \mathcal{U}_{\Phi}(\vec{x}) |0\rangle^{\otimes n}$$

For $n = 4$ qubits, the dimension of the resulting complex Hilbert space is:

$$\dim(\mathcal{H}) = 2^n = 2^4 = 16$$

### 2. ZZFeatureMap & Entanglement Topology
The project utilizes the `ZZFeatureMap` (Havlíček et al., *Nature* 2019), which is conjectured to be classically hard to simulate when scaled up:

$$\mathcal{U}_{\Phi}(\vec{x}) = \left[ \exp\left( i \sum_{j=1}^n \phi_j(\vec{x}) Z_j + i \sum_{j < k} \phi_{jk}(\vec{x}) Z_j Z_k \right) H^{\otimes n} \right]^{\text{reps}}$$

Where:
- $H^{\otimes n}$ creates an equal superposition across all basis states.
- Single-qubit phase rotations encode linear features:
  $$\phi_j(\vec{x}) = x_j$$
- Two-qubit cross-talk coupling gates ($R_{zz}$) generate **full entanglement**:
  $$\phi_{jk}(\vec{x}) = (\pi - x_j)(\pi - x_k)$$
- `reps = 2` repeats the superposition and entangling layers twice to build depth and expressivity.

### 3. Quantum Fidelity Kernel & Compute-Uncompute Protocol
The kernel function represents the transition probability (fidelity) between two quantum state vectors:

$$K(\vec{x}_i, \vec{x}_j) = |\langle \Phi(\vec{x}_i) | \Phi(\vec{x}_j) \rangle|^2 = |\langle 0^{\otimes n} | \mathcal{U}_{\Phi}^\dagger(\vec{x}_i) \mathcal{U}_{\Phi}(\vec{x}_j) | 0^{\otimes n} \rangle|^2$$

**Circuit Implementation (Compute-Uncompute)**:
1. Initialize qubits in $|0^{\otimes n}\rangle$.
2. Apply forward unitary $\mathcal{U}_{\Phi}(\vec{x}_j)$ to encode sample $j$.
3. Apply inverted unitary $\mathcal{U}_{\Phi}^\dagger(\vec{x}_i)$ to uncompute sample $i$.
4. Measure the probability of observing the all-zero state $|0000\rangle$:
   $$P(|0000\rangle) = K(\vec{x}_i, \vec{x}_j) \in [0, 1]$$

### 4. Support Vector Machine Dual Optimization
The training labels $y_i \in \{-1, +1\}$ are fitted by maximizing the standard dual formulation:

$$\max_{\alpha} \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j K(\vec{x}_i, \vec{x}_j)$$

Subject to:
$$0 \le \alpha_i \le C \quad \forall i, \quad \sum_{i=1}^N \alpha_i y_i = 0$$

Decision function for an unseen test point $\vec{x}^*$:
$$f(\vec{x}^*) = \text{sign}\left( \sum_{i \in \text{SVs}} \alpha_i y_i K(\vec{x}_i, \vec{x}^*) + b \right)$$

---

## 🏗 System Architecture

```
+-------------------------------------------------------------------------+
|                  Wisconsin Breast Cancer Dataset (30-D)                 |
+-------------------------------------------------------------------------+
                                     │
                                     ▼
+-------------------------------------------------------------------------+
|          Data Preprocessing: StandardScaler (Zero Mean, Unit Std)       |
+-------------------------------------------------------------------------+
                                     │
                                     ▼
+-------------------------------------------------------------------------+
|     Dimensionality Reduction: PCA (4 Principal Components, ~81% Var)    |
+-------------------------------------------------------------------------+
                                     │
                                     ▼
+-------------------------------------------------------------------------+
|     Quantum Angle Normalization: MinMaxScaler to [-pi, pi] Radians      |
+-------------------------------------------------------------------------+
                  │                                     │
                  ▼                                     ▼
+───────────────────────────────────+ +───────────────────────────────────+
|      QUANTUM PIPELINE (QSVM)      | |     CLASSICAL PIPELINE (SVM)      |
|                                   | |                                   |
| • 4-Qubit ZZFeatureMap (Reps=2)   | | • RBF Kernel Baseline             |
| • Full Entanglement (CX + Phase)  | | • Input: PCA-transformed data     |
| • Compute-Uncompute Circuits      | | • Scikit-Learn SVC(kernel='rbf')  |
| • Evaluate Gram Matrix K(x_i,x_j) | | • Hyperparameter C = 1.0          |
| • SVC(kernel='precomputed')       | |                                   |
+───────────────────────────────────+ +───────────────────────────────────+
                  │                                     │
                  └─────────────────┬───────────────────┘
                                    │
                                    ▼
+-------------------------------------------------------------------------+
|      Evaluation & Side-by-Side Benchmarking (Accuracy, F1, Heatmaps)    |
+-------------------------------------------------------------------------+
```

---

## 📁 Directory & Codebase Structure

```
Quantum NEW FINAL ULTRA PRO MAX/
├── config.py             # Hyperparameters, seed, simulation dimensions, paths
├── dataset.py            # Data loading, PCA-4 reduction, [-pi, pi] angle mapping
├── quantum_kernel.py     # ZZFeatureMap & FidelityQuantumKernel matrix computation
├── models.py             # QSVM & Classical RBF-SVM training and evaluation
├── visualization.py      # Circuit diagram, kernel heatmap, confusion matrices
├── main.py               # Complete CLI pipeline runner (--mode demo/full)
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation and viva guide
```

---

## ⚙️ Prerequisites & Installation

### Requirements
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- PowerShell / Bash terminal

### Setup Virtual Environment & Install Dependencies
```bash
# Clone or navigate to the project directory
cd "c:\Users\agrim\Desktop\Quantum NEW FINAL ULTRA PRO MAX"

# Create a virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate       # On Windows
# source venv/bin/activate  # On macOS/Linux

# Install required packages
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. Interactive Demo Mode (Recommended for Viva Presentation)
Evaluates 100 stratified samples (75 Train / 25 Test) in **~20 seconds**:
```bash
python main.py --mode demo
```

### 2. Full Benchmark Mode
Evaluates all 569 samples of the breast cancer dataset (426 Train / 143 Test):
```bash
python main.py --mode full
```

### 3. Custom Sample Count
```bash
python main.py --samples 80 --no-show
```

### CLI Arguments Reference
| Argument | Type | Default | Description |
|---|---|---|---|
| `--mode` | string | `demo` | `demo` (100 samples) or `full` (569 samples) |
| `--samples` | int | None | Explicit sample count override |
| `--no-show` | flag | False | Suppresses popup interactive plot windows (saves files to disk) |
| `--output-dir` | string | `outputs` | Directory path for saving plots and JSON metrics |

---

## 📊 Experimental Visualizations & Results

All plots are automatically generated and saved in `outputs/plots/`:

1. **Quantum Feature Map Circuit (`quantum_feature_map_circuit.png`)**:
   - Complete decomposed schematic showing Hadamard gates, $R_z$ single-qubit rotations, and entangling CNOT-Phase-CNOT blocks for 4 qubits across 2 layers.
2. **Quantum Fidelity Kernel Heatmap (`quantum_kernel_heatmap.png`)**:
   - Visualizes pairwise quantum state overlap. Diagonal elements are strictly $1.0000$ (representing $|\langle \Phi(x_i) | \Phi(x_i) \rangle|^2 = 1$).
3. **Confusion Matrix Comparison (`confusion_matrices_comparison.png`)**:
   - Side-by-side matrices comparing True Positives, True Negatives, False Positives, and False Negatives between QSVM and Classical SVM.
4. **Accuracy Benchmark (`accuracy_benchmark.png`)**:
   - Grouped bar chart depicting train and test performance.

---

## ⚖️ Quantum vs. Classical Comparative Analysis

| Feature / Dimension | Classical RBF-SVM | Quantum SVM (ZZFeatureMap) |
|---|---|---|
| **Feature Space Dimension** | Infinite (reproducing kernel Hilbert space via RBF) | $2^n = 16$ (parameterized quantum state space) |
| **Kernel Calculation** | $K(\vec{x}, \vec{z}) = \exp(-\gamma \|\vec{x} - \vec{z}\|^2)$ | $K(\vec{x}, \vec{z}) = \|\langle \Phi(\vec{x})\|\Phi(\vec{z})\rangle\|^2$ |
| **Computational Device** | Classical CPU/GPU | Quantum Processor Unit (QPU) or Statevector Simulator |
| **Entanglement** | None | Full all-to-all cross-qubit entanglement |
| **Scaling Complexity** | $\mathcal{O}(N^2 \cdot d)$ | $\mathcal{O}(N^2 \cdot \text{Depth} \cdot \text{Shots})$ |
| **Expressivity** | Smooth isotropic Gaussian decay | Non-linear quantum interference patterns |

---

## 🎓 B.Tech Viva Voce: Expected Questions & Model Answers

### Q1: Why do we normalize classical input features into $[-\pi, \pi]$?
> **Answer**: Quantum rotation gates (such as $R_z(\theta)$ and phase gates $P(\lambda)$) are $2\pi$-periodic (i.e., $e^{i(\theta + 2\pi) Z} = e^{i\theta Z}$). If features are not bounded within $[-\pi, \pi]$ (or $[0, 2\pi]$), different classical data points will wrap around the Bloch sphere and produce identical quantum states (loss of injectivity).

### Q2: Why is PCA required before passing data to the quantum feature map?
> **Answer**: In Noisy Intermediate-Scale Quantum (NISQ) devices and statevector simulators, simulating large numbers of qubits requires exponential memory ($\mathcal{O}(2^n)$ complex amplitudes). The original dataset contains 30 features. Reducing it via PCA to 4 principal components captures over $80\%$ of the variance while enabling 1-to-1 mapping to 4 physical/simulated qubits.

### Q3: What is the "Compute-Uncompute" trick in quantum kernel computation?
> **Answer**: To find the fidelity $|\langle \Phi(x_i) | \Phi(x_j) \rangle|^2$, we prepare state $|\Phi(x_j)\rangle = \mathcal{U}(x_j)|0\rangle$, apply the adjoint $\mathcal{U}^\dagger(x_i)$, and measure the probability of returning to the initial ground state $|0000\rangle$:
> $$|\langle 0 | \mathcal{U}^\dagger(x_i) \mathcal{U}(x_j) | 0 \rangle|^2 = P(|0000\rangle)$$
> This avoids performing full quantum state tomography.

### Q4: What are the primary bottlenecks of QSVM in the NISQ era?
> **Answer**:
> 1. **Finite Sampling Noise (Shot Noise)**: Estimating fidelity via measurements introduces statistical variance $\sim 1/\sqrt{S}$.
> 2. **Barren Plateaus & Kernel Concentration**: As qubit count grows, quantum states become exponentially orthogonal, causing off-diagonal kernel entries to exponentially concentrate around zero.
> 3. **$\mathcal{O}(N^2)$ Kernel Evaluations**: Computing the full Gram matrix requires $(N^2 - N)/2$ distinct quantum circuit executions.

---
**Author**: B.Tech CSE Final Project Team  
**Tech Stack**: Qiskit, Qiskit Machine Learning, Scikit-Learn, NumPy, Matplotlib, Seaborn

