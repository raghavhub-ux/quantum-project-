# From a measured nucleus to an SVM decision

This review checks the equations in Chapters 2–5 of the university PDF against the code and against the historical GitHub write-up. The numerical checks use the 426/143 split, seed 42, the revised interval and the exact simulator. Rerun `python -m research.check_math` from the repository root. Full numerical evidence, including all 199 negative-control scores, is in [math.json](evidence/math.json).

## Coordinates and units

For a training matrix of raw measurements R, let μⱼ and σⱼ be the column mean and population standard deviation (denominator N). StandardScaler maps r to z = (r − μ)/σ elementwise. Each ratio is dimensionless. A constant training feature uses scale 1 in scikit-learn. At each fit, PCA centres z at its training mean m and finds orthonormal eigenvectors vⱼ of the sample covariance. The four scores are tⱼ = (z − m)ᵀvⱼ. Explained variance fraction is the sum of the retained eigenvalues divided by the total. It measures feature variance, with no direct interpretation as diagnostic information retained. The signs of PCA directions are conventional; a sign change can affect this encoding, making the recorded library version relevant.

For nonconstant component j, let Lⱼ and Uⱼ be its training extrema. Then xⱼ = a + (b−a)(tⱼ−Lⱼ)/(Uⱼ−Lⱼ), in numerical radians. The derivation assumes Uⱼ > Lⱼ. MinMaxScaler uses a protected denominator for constant or near-constant ranges. Held-out inputs can extrapolate. Deriving phase bounds for every held-out observation from training extrema alone would be invalid. The fitted full-split four-component variance fraction was 0.7961281. The original Markdown diagram used the demo fraction 0.8075351 alongside full-split counts.

## Gate convention and identifiability

Write bⱼ ∈ {0,1} for bit j of a computational basis vector, with qubit 0 least significant. A phase gate P(2φ) multiplies the b=1 amplitude by exp(2iφ). The two-CX block applies this phase to odd parity, bⱼ XOR bₖ. Thus the diagonal entry Dbb is exp(2i[Σⱼ bⱼxⱼ + Σⱼ<ₖ (bⱼ XOR bₖ)(π−xⱼ)(π−xₖ)]). Starting at |0000⟩ the output is (DH⊗⁴)²|0000⟩, where H is the unitary Hadamard. The original Markdown Pauli exponent has the opposite sign for the literal gate implementation: P(2φ) = exp(iφ)exp(−iφZ). Replace Z by ZⱼZₖ for a parity block. The resulting global phase cancels in fidelity. Conjugating the entire circuit's diagonal phases also conjugates its state because H and the initial state are real. This explains how a sign error in a derivation can coexist with matching squared-overlap predictions. [IBM circuit definition](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.zz_feature_map)

For wide training angles, the pair argument ranges from 0 to 8π² before reduction modulo 2π. For xⱼ = π+dⱼ, |dⱼ| ≤ 0.5, the argument is 2dⱼdₖ with magnitude at most 0.5. In the zero-width limit, all training samples map to the same state and the Gram matrix becomes all ones. At a constant π shift the single-qubit gates repeat, but the pair polynomial generally changes. Neither periodicity nor retaining more variance proves injectivity or superior classification. The factorial study varies centre and width separately and removes pair gates as a control.

## Quantum validity and an exact classical check

For a normalized amplitude vector u in ℂ¹⁶, let ρ = uu†. This is a rank-one positive, Hermitian, trace-one density operator. The probability of measuring all zeros after compute–uncompute is |⟨v|u⟩|² by the Born rule. Cauchy–Schwarz bounds it between zero and one. The diagonal is one. The squared overlap equals Tr(ρᵤρᵥ); for real coefficients c, cᵀKc = ‖Σᵢcᵢρᵢ‖²_F ≥ 0.

Construct real features from the 16 real diagonal entries of ρ followed by √2 times the real and imaginary parts of its 120 independent upper-triangle entries. Their ordinary dot product equals Tr(ρᵤρᵥ) because each off-diagonal element occurs twice. Hence rank(K) ≤ 256, including for N = 426. Trace one is an affine constraint; centred feature differences live in at most 255 dimensions. This derivation is a known change of coordinates, useful here as an independent arithmetic and solver check. Preparing the features still requires calculating the state.

| Numerical check | Observed |
|---|---:|
| Largest state-norm deviation over 569 rows | 9.99 × 10⁻¹⁶ |
| Largest discrepancy between fidelity and real-feature dot products, train and test | 2.78 × 10⁻¹⁵ |
| Smallest training Gram eigenvalue | −1.34 × 10⁻¹⁴ |
| Training eigenvalues above the absolute threshold 10⁻¹⁰ | 218 |
| Linear SVC on the 256 real features vs precomputed QSVM | 0 differing predictions in 143 |
| Largest difference in their decision scores | 3.71 × 10⁻¹⁴ |

The small negative eigenvalue accords with floating-point round-off. The threshold-dependent numerical rank is not the exact symbolic rank. On row 517, the reduced purity Tr(ρ₀²) was 0.9999443134 after tracing out the other three qubits. For an ideal pure global state this is a small departure from a product across that one cut. It does not assign a causal role to entanglement across the dataset. No correlation settings, separated parties, shots, CHSH statistic or Bell experiment exist in this classifier. For S independent ideal shots estimating one fidelity p through the zero outcome, the sampling variance would be p(1−p)/S. The actual computations use exact complex amplitudes with floating-point rounding.

## Classifier, statistics and cost

With mathematical labels sᵢ ∈ {−1,+1}, the soft-margin primal minimizes ½‖w‖² + CΣξᵢ, with ξᵢ ≥ 0 and sᵢ(w·φᵢ + b) ≥ 1−ξᵢ. Its dual maximizes Σαᵢ − ½ΣᵢⱼαᵢαⱼsᵢsⱼKᵢⱼ, with 0 ≤ αᵢ ≤ C and Σαᵢsᵢ=0. The test margin is ΣαᵢsᵢK(xᵢ,x)+b; SVC maps its sign to the original labels. An SVM margin is uncalibrated. The code passes test labels into evaluation functions for scoring, while the estimator fit consumes only training labels. Permuting the training labels 199 times on the fixed full quantum kernel lowered mean balanced accuracy from 91.90% to 50.03%, with a maximum of 51.89%. This supplies a negative control for genuine label dependence.

For the classical kernel exp(−γ‖x−z‖²), gamma='scale' uses 1/(d Var(X)) for nonzero training variance, where d is feature count and variance is flattened over training entries. Under a common affine map x′=sx+c applied identically across features, Var(X′)=s²Var(X) and squared distances also scale by s². The kernel therefore stays the same for s≠0. Per-column rescaling from PCA scores to angles can change the kernel. This explains the historical 32 vs 37 support vectors in the two wide-demo RBF implementations.

Set malignant to the event of interest (code label 0). Then accuracy = (TP+TN)/N, malignant recall = TP/(TP+FN), specificity = TN/(TN+FP), precision = TP/(TP+FP), and balanced accuracy = (recall+specificity)/2 when both classes occur. The actual full quantum counts TP=45, FN=8, FP=1, TN=89 yield 134/143 correct and 45/53 malignant detected. A zero predicted class can make precision undefined. Clinical prevalences and subgroup-specific rates outside the dataset cannot be inferred from these counts.

For n qubits, N training rows, M test rows and circuit gate count G, straightforward statevector evolution costs order (N+M)G2ⁿ; dense overlaps cost order (N²+MN)2ⁿ. State storage scales as (N+M)2ⁿ complex numbers and kernel storage as N²+MN real numbers, before solver overheads. The dense independent Hadamard oracle uses an additional 4ⁿ entries. Qiskit does not need that dense matrix to apply individual gates. Solver runtime depends on convergence, support vectors, cache and data. A simple exponential state-space dimension is insufficient evidence of computational advantage.
