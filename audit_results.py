"""Verify the four saved replays and evaluate fixed models outside the original demo."""
import json
import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from quantum_kernel import build_feature_map, create_quantum_kernel

OUT = Path("outputs/audit")
X, y = load_breast_cancer(return_X_y=True)


def read(path):
    return json.loads(path.read_text())


def check_replay(run, old, name):
    """Rebuild the recorded protocol's split and require exact index order and truth."""
    ids = np.arange(len(y))
    if name != "full":
        _, ids = train_test_split(ids, test_size=100, stratify=y, random_state=42)
    train, test = train_test_split(ids, test_size=0.25, stratify=y[ids], random_state=42)
    for key, expected in [("train_ids", train), ("test_ids", test), ("test_truth", y[test])]:
        values = np.asarray(run[key])
        if values.dtype.kind not in "iu":
            raise ValueError(f"{name}: {key} must contain integer values")
        np.testing.assert_array_equal(values, expected)
    for field, value in [("seed", 42), ("n_samples_total", len(ids)), ("n_train", len(train)),
                         ("n_test", len(test)), ("confusion_matrix_order", ["malignant", "benign"]),
                         ("rbf_input", "unscaled PCA" if name == "legacy" else "same angles as QSVM")]:
        if run[field] != value:
            raise ValueError(f"{name}: unexpected {field}")
    bounds = (-np.pi, np.pi) if name in {"wide", "legacy"} else (np.pi - .5, np.pi + .5)
    np.testing.assert_allclose(run["train_angle_interval"], bounds, rtol=0, atol=1e-12)
    for model, key in [("quantum_svm", "quantum_test_predictions"),
                       ("classical_rbf_svm", "classical_test_predictions")]:
        pred = np.asarray(run[key])
        if pred.shape != test.shape or pred.dtype.kind not in "iu" or not np.isin(pred, [0, 1]).all():
            raise ValueError(f"{name}: invalid {key}")
        cm = confusion_matrix(y[test], pred, labels=[0, 1])
        np.testing.assert_array_equal(cm, run[model]["confusion_matrix"])
        np.testing.assert_allclose(cm.trace() / cm.sum(), run[model]["test_accuracy"])
        for field in ("test_accuracy", "train_accuracy", "confusion_matrix", "support_vectors_count"):
            np.testing.assert_allclose(run[model][field], old[model][field])


def verify_replays(out=None):
    out = OUT if out is None else out
    cases = {"demo": "demo/", "full": "full/", "wide": "wide_demo/", "legacy": ""}
    for name, archive in cases.items():
        run = read(out / name / "metrics_summary.json")
        old = read(Path("outputs") / archive / "metrics_summary.json")
        check_replay(run, old, name)
        if "plot_sha256" in run:  # Historical records predate the manifest.
            plots = out / name / "plots"
            names = ("quantum_feature_map_circuit", "quantum_kernel_heatmap",
                     "confusion_matrices_comparison", "accuracy_benchmark")
            hashes = {f"{stem}.png": hashlib.sha256((plots / f"{stem}.png").read_bytes()).hexdigest()
                      for stem in names}
            if hashes != run["plot_sha256"]:
                raise ValueError(f"{name}: plot digest mismatch")
        if "dataset_sha256" in run:
            digest = hashlib.sha256(X.astype("<f8").tobytes() + y.astype("<i8").tobytes()).hexdigest()
            if run["dataset_sha256"] != digest:
                raise ValueError(f"{name}: dataset digest mismatch")
    demo = read(out / "demo/metrics_summary.json")
    full = read(out / "full/metrics_summary.json")
    demo_ids = np.union1d(demo["train_ids"], demo["test_ids"])
    return demo_ids, len(np.intersect1d(full["test_ids"], demo_ids))


def cross_validate(ids):
    # Fixed profiles chosen before this check. No model selection on outer folds.
    folds = StratifiedKFold(5, shuffle=True, random_state=2026)
    kernel = create_quantum_kernel(build_feature_map())
    rows = []
    for fold, (tr, te) in enumerate(folds.split(ids, y[ids]), 1):
        train, test = ids[tr], ids[te]
        scale = StandardScaler().fit(X[train])
        z, zt = scale.transform(X[train]), scale.transform(X[test])
        pca = PCA(n_components=4, random_state=42).fit(z)
        p, pt = pca.transform(z), pca.transform(zt)
        pred = {}
        for label, bounds in [("wide", (-np.pi, np.pi)), ("revised", (np.pi-.5, np.pi+.5))]:
            angles = MinMaxScaler(feature_range=bounds).fit(p)
            a, at = angles.transform(p), angles.transform(pt)
            states, held = kernel.states(a), kernel.states(at)
            svc = SVC(kernel="precomputed").fit(abs(states @ states.conj().T)**2, y[train])
            pred[label] = svc.predict(abs(held @ states.conj().T)**2)
            if label == "revised":
                pred["rbf4"] = SVC().fit(a, y[train]).predict(at)
        pred["rbf30"] = SVC().fit(z, y[train]).predict(zt)
        pred["linear30"] = SVC(kernel="linear").fit(z, y[train]).predict(zt)
        for i, idx in enumerate(test):
            rows.append(dict(row=int(idx), fold=fold, truth=int(y[idx]),
                             **{label: int(values[i]) for label, values in pred.items()}))
    np.testing.assert_array_equal(sorted(r["row"] for r in rows), sorted(ids.tolist()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, default=OUT)
    args = parser.parse_args()
    demo, overlap = verify_replays(args.replay_dir)
    rows = cross_validate(np.setdiff1d(np.arange(len(y)), demo))
    summary = {}
    for name in ("wide", "revised", "rbf4", "rbf30", "linear30"):
        cm = confusion_matrix([r["truth"] for r in rows], [r[name] for r in rows], labels=[0, 1])
        summary[name] = {"correct": int(cm.trace()), "matrix": cm.tolist()}
    result = {"fold_seed": 2026, "demo_rows_in_full_test": overlap, "summary": summary, "predictions": rows}
    (args.replay_dir / "cross_validation.json").write_text(json.dumps(result, indent=2))
    print(overlap, summary)
