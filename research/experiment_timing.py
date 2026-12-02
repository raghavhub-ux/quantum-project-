"""CPU timings on the fixed full split, excluding preprocessing, plotting and imports."""
from time import perf_counter
import json
import platform
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from experiment_factorial import EVIDENCE, ROOT, prepare, states


def timed(x, xt, y, measured):
    before = perf_counter()
    train, held = measured(x, xt)
    preparation = perf_counter() - before
    before = perf_counter()
    target = SVC(kernel="rbf" if measured is raw else "precomputed").fit(train,y).predict(held)
    return target, {"prepare_seconds":preparation, "fit_predict_seconds":perf_counter()-before}


def raw(x,xt):
    return x,xt


def gram(a,b):
    return abs(a @ a.conj().T)**2, abs(b @ a.conj().T)**2


def numpy_gram(x,xt):
    return gram(states(x,True),states(xt,True))


def qiskit_gram(x,xt):
    circuit = zz_feature_map(4,reps=2)
    a = np.stack([Statevector.from_instruction(circuit.assign_parameters(row)).data for row in np.vstack((x,xt))])
    return gram(a[:len(x)],a[len(x):])


def main():
    x,y = load_breast_cancer(return_X_y=True)
    train,test = train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=42)
    _,_,a,b = prepare(x,train,test)
    a,b = a+np.pi,b+np.pi
    reference = json.loads((ROOT / "outputs/audit/full/metrics_summary.json").read_text())
    if not np.array_equal(test,reference["test_ids"]):
        raise ValueError("Unexpected split")
    report={"system":platform.platform(),"processor": platform.processor(),"blas_threads":1,"runs":{}}
    for name,func in (("rbf4",raw),("numpy_zz",numpy_gram),("qiskit_zz",qiskit_gram)):
        times=[]
        for ordinal in range(6):
            pred,timing = timed(a,b,y[train],func)
            expected = reference["classical_test_predictions" if func is raw else "quantum_test_predictions"]
            if not np.array_equal(pred,expected):
                raise ValueError("Timed path disagrees with reference")
            if ordinal:
                times.append(timing)
        report["runs"][name]=times
        totals=[sum(row.values()) for row in times]
        print(name, "seconds median,min,max", np.median(totals),min(totals),max(totals))
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    (EVIDENCE/"experiment_timing.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
