# Reproduce the audit

Run commands from the project root. The tested machine ran Windows 11 x86-64 and CPython 3.14.4 on an Intel Core i5-11300H CPU. The experiments operate entirely on local CPU memory. The four-qubit state has 16 complex amplitudes; the largest training matrix in the main full run is 426 × 426. Package installation needs a compatible Python package index. Standard runs use the copy of WDBC bundled in scikit-learn and work offline once dependencies are installed.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-audit-win-py314.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m unittest -v
```

In the following commands, use the interpreter from this environment for `python`. The 26 exact pins describe the verified platform. Compatibility outside it requires a fresh run. Separate runs should use separate output paths. These paths keep archived reference evidence available for comparison.

```sh
python main.py --mode demo --no-show --output-dir runs/replay/demo
python main.py --mode full --no-show --output-dir runs/replay/full
python main.py --original-range --no-show --output-dir runs/replay/wide
python main.py --legacy --no-show --output-dir runs/replay/legacy
python audit_results.py --replay-dir runs/replay
python -m research.check_math
python research/experiment_factorial.py
python research/experiment_timing.py
```

The first four commands calculate training and test predictions in memory and write plot PNGs plus a JSON record with hashes, environment, split indices, labels, class order, settings and scores. `audit_results.py` reads those records against the historical JSON in `outputs`, then writes five-fold predictions to the replay directory. The factorial and timing scripts use archived row identities and predictions from `outputs/audit` to validate their independently fitted models. Rerunning research scripts refreshes the generated files in `research/evidence`. The supplied ZIP contains both the comparison records and executed outputs.

To repeat the optional upstream identity check with network access, install `requests==2.33.1` in the audit environment and run `python research/check_origin.py`. This compares the actual UCI CSV fields to the installed numeric array and checks labels in order. The original ZIP download failed TLS verification on this machine; the UCI-hosted raw data URL succeeded with certificate verification enabled. The clinical IDs in the upstream file are excluded from all predictors. [Source identity record](evidence/origin.json)

The principal historical run uses a stratified 25% holdout, seed 42, training-only standardization, four PCA axes, 2 full ZZ layers, an exact Qiskit statevector and SVC with C=1. The default training interval is [π−0.5,π+0.5]. The legacy switch changes both the range and the RBF inputs. Development used the demo outcomes. The audit's three partitions are exploratory and reuse the 469 remaining observations. Parameter grids, selection objective, inner/outer folds, tie handling and timing exclusions are recorded in the [benchmark](BENCHMARK.md).

To find an incorrect result, first compare dataset digest, split IDs and class order. Then compare row-level predictions, followed by full confusion matrices. Timings, paths, and rendered PNG digests can change with the environment; within one recorded run its own digests should agree. Cross-platform solvers and linear-algebra libraries can differ near score ties. A supplied screenshot or aggregate score alone is insufficient to identify a run. CPU execution with exact amplitudes cannot reproduce a hardware experiment or recover unrecorded historical shot noise.
