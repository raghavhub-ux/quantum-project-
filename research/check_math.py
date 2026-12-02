"""Fixed-full-split algebra checks and a shuffled-training-label negative control."""
import json
from pathlib import Path

import numpy as np
from qiskit.quantum_info import partial_trace, Statevector
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

from dataset import load_and_preprocess_data
from quantum_kernel import build_feature_map, create_quantum_kernel


def projector_features(states):
    # Hermitian matrices: real diagonal, then the independent complex upper triangle.
    rho = states[:, :, None] * states[:, None, :].conj()
    i, j = np.triu_indices(states.shape[1], k=1)
    upper = np.sqrt(2) * rho[:, i, j]
    return np.column_stack((rho.diagonal(axis1=1, axis2=2).real, upper.real, upper.imag))


def main():
    data = load_and_preprocess_data(angle_range=(np.pi-.5, np.pi+.5))
    kernel = create_quantum_kernel(build_feature_map())
    train = kernel.states(data["X_train"])
    test = kernel.states(data["X_test"])
    y, truth = data["y_train"], data["y_test"]
    norms = np.linalg.norm(np.vstack([train, test]), axis=1)
    k, kt = abs(train @ train.conj().T)**2, abs(test @ train.conj().T)**2
    features, test_features = projector_features(train), projector_features(test)
    k_error = max(np.abs(k - features @ features.T).max(),
                  np.abs(kt - test_features @ features.T).max())
    np.testing.assert_allclose(norms, 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(k_error, 0, atol=1e-12)
    direct = SVC(kernel="precomputed").fit(k, y)
    linear = SVC(kernel="linear").fit(features, y)
    predictions = direct.predict(kt)
    np.testing.assert_array_equal(predictions, linear.predict(test_features))
    eig = np.linalg.eigvalsh(k)
    if eig.min() < -1e-10 or sum(eig > 1e-10) > train.shape[1]**2:
        raise ValueError("Density-matrix Gram bound failed")
    pure = Statevector(train[0])
    reduced = partial_trace(pure, [1, 2, 3]).data
    # Pre-specified number of randomizations and RNG. Class counts held fixed.
    rng = np.random.default_rng(251202)
    shuffled = [balanced_accuracy_score(truth, SVC(kernel="precomputed")
                .fit(k, rng.permutation(y)).predict(kt)) for _ in range(199)]
    result = dict(shape=list(features.shape), max_norm_error=float(max(abs(norms-1))),
                  max_gram_error=float(k_error), min_gram_eigenvalue=float(eig.min()),
                  numerical_rank_above_1e_minus_10=int(sum(eig > 1e-10)),
                  correct=int(sum(predictions == truth)), linear_prediction_disagreements=0,
                  max_margin_difference=float(max(abs(direct.decision_function(kt) -
                                                      linear.decision_function(test_features)))),
                  first_train_row=int(data["train_ids"][0]),
                  one_qubit_purity=float(np.trace(reduced @ reduced).real),
                  true_balanced_accuracy=float(balanced_accuracy_score(truth, predictions)),
                  shuffled_mean=float(np.mean(shuffled)), shuffled_range=[min(shuffled), max(shuffled)],
                  shuffled_balanced_accuracies=shuffled)
    path = Path(__file__).parent / "evidence" / "math.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print({k:v for k,v in result.items() if k != "shuffled_balanced_accuracies"})


if __name__ == "__main__":
    main()
