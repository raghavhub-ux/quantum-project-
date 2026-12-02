"""Independent, fold-local WDBC factorial benchmark. Run from any directory."""
from itertools import combinations, product
from pathlib import Path
from importlib.metadata import version
from time import perf_counter
import csv
import hashlib
import json
import platform

import numpy as np
from qiskit.circuit.library import zz_feature_map, z_feature_map
from qiskit.quantum_info import Statevector
from scipy.linalg import hadamard
from scipy.stats import binomtest
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "research/evidence"
MID = {"zero": 0., "pi": np.pi}
SPAN = {"wide": 2*np.pi, "narrow": 1.}
GRIDS = [(f"{mid}_{span}_{maps}", MID[mid], SPAN[span], maps == "zz")
         for mid, span, maps in product(MID, SPAN, ("zz", "z"))]
BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1)
PAIRS = list(combinations(range(4), 2))
PARITY = np.array([BITS[:, j] ^ BITS[:, k] for j, k in PAIRS])
H = hadamard(16) / 4


def states(a, zz):
    """Qiskit uses phase P(2x) on a set bit, and P(2φjk) on odd parity."""
    phase = a @ BITS.T
    if zz:
        pair_weights = np.stack([(np.pi-a[:, j])*(np.pi-a[:, k]) for j,k in PAIRS], axis=1)
        phase = phase + pair_weights @ PARITY
    d = np.exp(2j * phase)
    return ((d / 4) @ H) * d


def kernels(a, b, zz):
    s, t = states(a, zz), states(b, zz)
    return abs(s @ s.conj().T)**2, abs(t @ s.conj().T)**2


def prepare(raw, tr, te):
    scaler = StandardScaler().fit(raw[tr])
    z, t = scaler.transform(raw[tr]), scaler.transform(raw[te])
    pca = PCA(n_components=4, random_state=42).fit(z)
    unit = MinMaxScaler().fit(pca.transform(z))
    return z, t, unit.transform(pca.transform(z))-.5, unit.transform(pca.transform(t))-.5


def oracle(a, zz):
    circuit = zz_feature_map(4, reps=2) if zz else z_feature_map(4, reps=2)
    ref = np.stack([Statevector.from_instruction(circuit.assign_parameters(row)).data for row in a])
    s = states(a, zz)
    gram_error = float(abs(abs(s @ s.conj().T)**2 - abs(ref @ ref.conj().T)**2).max())
    norm_error = float(abs(np.linalg.norm(s, axis=1)-1).max())
    if max(gram_error, norm_error) > 1e-11:
        raise ValueError("State norm or independent Qiskit fidelity check failed")
    return gram_error, norm_error


def evaluate(raw, labels, ids, fold_seed):
    rows, checks, selections = [], [], []
    outer = StratifiedKFold(5, shuffle=True, random_state=fold_seed)
    for fold, (tr, te) in enumerate(outer.split(ids, labels[ids]), 1):
        tr, te = ids[tr], ids[te]
        z, t, u, ut = prepare(raw, tr, te)
        y = labels[tr]
        pred, kernels_by_name = {}, {}
        for name, mid, width, zz in GRIDS:
            a, b = mid + width*u, mid + width*ut
            if fold_seed == 2026:
                checks.append(oracle(np.concatenate((a[:6], b[:6])), zz))
            g, gt = kernels(a, b, zz)
            pred[name] = SVC(kernel="precomputed").fit(g,y).predict(gt)
            kernels_by_name[name] = (g,gt)
        pred["rbf4"] = SVC().fit(u, y).predict(ut)
        pred["rbf30"] = SVC().fit(z, y).predict(t)
        pred["linear30"] = SVC(kernel="linear").fit(z,y).predict(t)
        pred["majority"] = np.full(len(te), np.bincount(y).argmax())
        g, gt = kernels_by_name["pi_narrow_zz"]
        shuffled = np.random.default_rng(fold_seed + fold).permutation(y)
        pred["shuffled_training_labels"] = SVC(kernel="precomputed").fit(g,shuffled).predict(gt)
        # Independently tune matched four-PC classical RBF and quantum ZZ on training only.
        # Each gets twelve candidates, scored by mean validation balanced accuracy.
        q_grid = [(name, c) for name,mid,width,zz in GRIDS if zz for c in (.1,1.,10.)]
        r_grid = list(product((.25,1.,4.,16.), (.1,1.,10.)))
        scores = np.zeros((2,12))
        inner = StratifiedKFold(3, shuffle=True, random_state=fold_seed + fold)
        for i,j in inner.split(tr,y):
            _, _, ui, uj = prepare(raw, tr[i], tr[j])
            for k, (name,mid,width,zz) in enumerate([g for g in GRIDS if g[3]]):
                g, gt = kernels(mid+width*ui,mid+width*uj,zz)
                for offset,c in enumerate((.1,1.,10.)):
                    guess = SVC(kernel="precomputed", C=c).fit(g,y[i]).predict(gt)
                    scores[0,3*k+offset] += balanced_accuracy_score(y[j],guess)
            for k,(mult,c) in enumerate(r_grid):
                gamma = mult/(4*ui.var())
                guess = SVC(C=c,gamma=gamma).fit(ui,y[i]).predict(uj)
                scores[1,k] += balanced_accuracy_score(y[j],guess)
        q_choice = q_grid[int(scores[0].argmax())]
        r_choice = r_grid[int(scores[1].argmax())]
        g,gt = kernels_by_name[q_choice[0]]
        pred["nested_zz"] = SVC(kernel="precomputed", C=q_choice[1]).fit(g,y).predict(gt)
        pred["nested_rbf4"] = SVC(C=r_choice[1],gamma=r_choice[0]/(4*u.var())).fit(u,y).predict(ut)
        selections.append({"fold":fold, "quantum":q_choice, "rbf_gamma_multiple_C":r_choice})
        for j,idx in enumerate(te):
            rows.append({"seed":fold_seed,"row":int(idx),"fold":fold,"truth":int(labels[idx]),
                         **{name:int(values[j]) for name,values in pred.items()}})
    if sorted(r["row"] for r in rows) != sorted(ids.tolist()):
        raise ValueError("Outer-fold coverage mismatch")
    return rows, checks, selections


def summarize(rows):
    y = np.array([r["truth"] for r in rows])
    results = {}
    for name in list(rows[0])[4:]:
        p = np.array([r[name] for r in rows])
        cm = confusion_matrix(y, p, labels=[0,1])
        folds = np.array([r["fold"] for r in rows])
        results[name] = {"cm":cm.tolist(),"acc":float(np.mean(p==y)),
                         "balanced":float(balanced_accuracy_score(y,p)),
                         "fold_accuracy":[float(np.mean(p[folds==f]==y[folds==f])) for f in range(1,6)]}
    return results


def main():
    started = perf_counter()
    x,y = load_breast_cancer(return_X_y=True)
    ids, demo = train_test_split(np.arange(len(y)),test_size=100,random_state=42,stratify=y)
    ids = np.sort(ids)
    recorded = json.loads((ROOT / "outputs/audit/demo/metrics_summary.json").read_text())
    if set(demo) != set(recorded["train_ids"] + recorded["test_ids"]):
        raise ValueError("Demo exclusion mismatch")
    old = json.loads((ROOT / "outputs/audit/cross_validation.json").read_text())
    prior = {r["row"]:r for r in old["predictions"]}
    report = {"versions":{p:version(p) for p in ("numpy","qiskit","scipy","scikit-learn","threadpoolctl")},
              "python":platform.python_version(),
              "data_sha256":hashlib.sha256(x.astype("<f8").tobytes()+y.astype("<i8").tobytes()).hexdigest(),
              "excluded":sorted(demo.tolist()),"runs":{}}
    all_rows = []
    for seed in (2026,2027,2028):
        rows,checks,chosen = evaluate(x,y,ids,seed)
        if seed == 2026:
            for r in rows:
                for old_name,new_name in [("wide","zero_wide_zz"),("revised","pi_narrow_zz"),
                                          ("rbf4","rbf4"),("rbf30","rbf30"),("linear30","linear30")]:
                    if r[new_name] != prior[r["row"]][old_name]:
                        raise ValueError("Independent replay disagrees with archived predictions")
            report["max_qiskit_fidelity_error"],report["max_norm_error"] = np.max(checks,axis=0).tolist()
        report["runs"][seed] = {"models":summarize(rows),"inner_selections":chosen}
        all_rows.extend(rows)
    # Conditional casewise uncertainty for the historical full split.
    full = json.loads((ROOT/"outputs/audit/full/metrics_summary.json").read_text())
    truth = np.asarray(full["test_truth"])
    qa,ca = [np.array(full[k])==truth for k in ("quantum_test_predictions","classical_test_predictions")]
    b,c = int((qa&~ca).sum()),int((ca&~qa).sum())
    report["full"] = {"wilson95":{k:list(binomtest(int(a.sum()),len(a)).proportion_ci(method="wilson"))
                                  for k,a in (("quantum",qa),("classical",ca))},
                      "q_only_correct":b,"rbf_only_correct":c,"paired_exact_p":binomtest(b,b+c).pvalue if b+c else 1.}
    report["elapsed_seconds"] = perf_counter()-started
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    with (EVIDENCE/"experiment_predictions.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (EVIDENCE/"experiment_summary.json").write_text(json.dumps(report,indent=2))
    print(f"{len(all_rows)} out-of-fold rows; maximum Qiskit fidelity error {report['max_qiskit_fidelity_error']:.2g}")
    for name,data in report["runs"][2026]["models"].items():
        print(name,data["cm"], round(100*data["acc"],2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
