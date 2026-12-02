"""Compare the installed benchmark to the UCI depositor file, in row order."""
import csv
import hashlib
import io
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import requests
from sklearn.datasets import load_breast_cancer

SOURCE = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"


def main():
    response = requests.get(SOURCE, timeout=30)
    response.raise_for_status()
    rows = list(csv.reader(io.StringIO(response.content.decode("ascii"))))
    if any(len(row) != 32 or row[1] not in {"B", "M"} for row in rows):
        raise ValueError("Unexpected upstream schema")
    data = load_breast_cancer()
    features = np.array([row[2:] for row in rows], dtype=float)
    diagnoses = np.array([int(row[1] == "B") for row in rows])
    if features.shape != data.data.shape:
        raise ValueError("Upstream and installed data have different shapes")
    mismatch = np.argwhere(features != data.data)
    packaged = files("sklearn.datasets.data").joinpath("breast_cancer.csv").read_bytes()
    evidence = dict(url=response.url, uci_file_sha256=hashlib.sha256(response.content).hexdigest(),
                    packaged_file_sha256=hashlib.sha256(packaged).hexdigest(),
                    shape=list(features.shape), unique_uci_ids=len({row[0] for row in rows}),
                    unique_feature_rows=len(np.unique(features, axis=0)),
                    nonfinite=int((~np.isfinite(features)).sum()),
                    mismatched_labels=int((diagnoses != data.target).sum()),
                    mismatched_features=[dict(row=int(i), feature=str(data.feature_names[j]),
                        uci=float(features[i,j]), sklearn=float(data.data[i,j])) for i,j in mismatch])
    path = Path(__file__).parent / "evidence" / "origin.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2))
    print(f"{len(rows)} UCI rows, {len(mismatch)} feature differences, {evidence['mismatched_labels']} label differences")


if __name__ == "__main__":
    main()
