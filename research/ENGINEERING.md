# Engineering and reproducibility review

The executable is a local Python experiment. The raw input is the 569 × 30 WDBC measurement matrix bundled with scikit-learn. Both predictions come from fitted SVMs. Changing the encoding while holding row selections fixed changes the quantum predictions. The simulator has no hardware job ID, shot count or calibration record. The legacy switch replays the historical inputs using an exact simulator. It cannot recover the original sampler settings.

## Data flow and implementation status

| Stage and source | Actual contract and verification |
|---|---|
| CLI and config, `main.py:37`, `config.py` | Select sample count, seed, wide/revised angles, legacy baseline, destination and display. The four named profiles ran from the normal CLI with plotting enabled and GUI display suppressed. |
| Row selection, `dataset.py:18` | Load numeric WDBC features and class labels, use stratified selection, then partition. IDs denote positions in scikit-learn's ordered array, with malignant = 0. New provenance digest covers feature bytes in C order as little-endian float64 followed by labels as little-endian int64. The digest for these runs is `25e2eb7b7a8745b1bde5ba18bc4969983d2e2f403291ecd5bde4a29ef30c3859`. This is an integrity fingerprint, not patient identity verification. |
| Feature preparation, same module | StandardScaler → PCA → MinMaxScaler. Each learns its quantities on training rows only. Same trained transforms apply to test rows. The full run produces 426 × 4 and 143 × 4 feature arrays. Wide angles use [−π, π]. The revised interval is [π − 0.5, π + 0.5]. Unseen input may extrapolate. |
| Encoding, `quantum_kernel.py:44` | Qiskit builds the parameterized four-qubit state-preparation circuit. Each four-element vector binds to its parameters. The ideal amplitudes have dimension 16. Both train and test state matrices are computed from the feature arrays. |
| Similarities, `quantum_kernel.py:115` | The training Gram matrix is 426 × 426 and the held-out matrix is 143 × 426, with columns in training order. Each entry comes from a complex inner product. A distinct inverse-circuit/Born-probability test checks the orientation and squaring. |
| Classifiers, `models.py:13`, `models.py:75` | The quantum model uses a classical SVC solver on the precomputed matrix. The RBF model fits four angles in matched mode or four unscaled PCA columns in legacy mode. Both train on the same labels, obtain test predictions, then compare with test truth. Test labels enter stratification and scoring. Source tracing found no read of an archived score or prediction in model fitting or inference. |
| Output, `visualization.py:18`, `main.py:72` | Circuit, kernel submatrix, confusion matrices and accuracy bars are rendered from live in-memory objects. JSON includes hyperparameters, package versions, data fingerprint, row IDs, labels, predictions, fitted metrics, timings and image hashes. All four files per profile were generated and their hashes verified. New figures are closed after execution. |
| Replay and follow-up, `audit_results.py:25`, `audit_results.py:80` | Checks archived aggregate fields and reconstructs expected split IDs. Five-fold CV fits fresh preprocessing and classifiers outside the complete 100-row demo subset. The source archive is used as an audit comparator only. This separately implemented evaluation path replicates some estimator setup and should be kept in sync with intentional protocol changes. |

Core simulator classification, numerical comparisons, headless plots, fixed profile reproductions and follow-up CV were executed. Desktop GUI display and all platform/version combinations lack equivalent verification. QPU submission, noise modeling, acquisition of new diagnostic measurements, clinical deployment, a frontend, database and inference service have no implementation here. The report and historical logs are precomputed publications about earlier runs. The CLI does not regenerate the Word or PDF text. Tests use small mathematical fixtures and real dataset subsets; no fixture supplies the models' scientific results.

## Confirmed defects, correction and verification

Line references below are for the repaired sources. Severity describes the impact on this project.

| Severity and location | Reproduction, cause and effect | Repair and evidence |
|---|---|---|
| High for traceability, `audit_results.py:25` | Replacing demo test ID 204 by −365 passed the old verifier. Both select the same label through NumPy negative indexing. Counting unique IDs failed to validate their range or order. A plain assertion also disappeared under optimized Python. | Reconstruct exact seed-42 ordered splits. Check integer IDs, labels, protocol settings, counts, prediction domain, confusion matrices and metrics. Current manifests additionally verify data and all four plot hashes. The negative-ID corruption test now fails as intended. |
| Medium for interpretation, `quantum_kernel.py:44` | The formula in the function docstring had the opposite exponent sign from the compiled positive phase gate, since P(2φ) = exp(iφ) exp(−iφZ). Pair parity implements the analogous ZZ identity. The gates already gave the intended predictions. | Corrected the exponent up to global phase and removed stale Qiskit Machine Learning backend names. Direct circuit evaluation and six train/test compute–uncompute checks pass. |
| Medium for cost, `quantum_kernel.py:115` | A four-train/two-test probe counted state-preparation batches [4, 2, 4]. The full kernel prepared 995 states for 569 rows by encoding the training data again. | Retain training statevectors for both products, then release with the call. Now the probe gives [4, 2]. The full before/after matrices were numerically identical across three measured pairs. |
| Medium for experiment integrity, `main.py:72`, `main.py:101`, `main.py:248` | Previously plots were written into the final folder one at a time before a direct JSON write. A mid-computation failure could leave old metrics beside newly generated figures. Settings and dataset bytes were incompletely identified. | Stage the run, serialize publication with an exclusive lock, replace the summary last, and include plot digests and experiment metadata. The real CLI test ran a valid small experiment, retried with invalid input into the same folder and verified identical saved JSON and plot bytes. A second test forced an OS error at summary publication and verified restoration of a replaced plot and removal of a new one. Recoverable I/O failures trigger rollback. Abrupt process termination during publication remains untested. |
| Medium for boundary correctness, `dataset.py:59` | Selecting 568 rows failed because the unused remainder of one could not form a stratified two-class partition. The old bounds message accepted tiny sample counts with an impossible split or PCA rank. | Only the near-complete case uses stratified sampling without replacement directly. The original selection method remains for historical 100-row runs. The code checks partition sizes, PCA rank bound and angle limits. Tests cover 7, 568, 569, impossible sizes, fractional and Boolean sample counts. |
| Medium for numerical API robustness, `quantum_kernel.py:22`, `models.py:53`, `models.py:115` | Binding NaN failed deep inside Qiskit. A one-class evaluation slice could produce a 1 × 1 confusion matrix or a report error with two supplied class names. | Reject empty, nonfinite, complex and incorrectly shaped angle arrays at entry. Use fixed malignant/benign label order for metrics. Undefined precision or recall is displayed as NaN. Input boundary and single-class metric tests pass. |
| Low for configuration and plotting, `config.py`, `visualization.py:39` | A second dimension setting could diverge from PCA; two other config fields were unused. A bare PNG filename attempted to create an empty directory name. Headless calls retained figures in a long-running interpreter. | Derive qubit count from PCA dimension, centralize revised bounds, remove unused fields, and create the parent path with pathlib. The bare-filename heatmap generated a PNG signature. Headless publication test checks the figure count. External imports of the three old dataclass fields would require updating. |

The former report/code discrepancies and fixed-split overlap are documented in [the previous audit](../AUDIT.md). This round retained the dataset, original class mapping, model objective and named benchmark definitions. Neither the repairs nor the performance benchmark optimized test accuracy.

## Executed tests, timings and records

Baseline suite: 7 passed. Repaired suite: 14 passed. The final suite exercises the real headless entry point, numeric invariants, scalar class corner case, corrupt row-ID detection, rejected feature inputs, sample boundaries, cached state reuse, split integrity, both classifier types and the inverse-circuit oracle. All eight original Python source files compiled. The interpreter reported a consistent dependency set via `python -m pip check`. We collected no line-coverage percentage. See [full test log](verification/tests.log).

| Run under `research/verification` | Train/test | QSVM correct | RBF correct | Exact kernel time in this execution |
|---|---:|---:|---:|---:|
| full | 426/143 | 134 | 137 | 1.173 s |
| demo | 75/25 | 24 | 24 | 0.206 s |
| wide | 75/25 | 15 | 24 | 0.240 s |
| legacy | 75/25 | 15 | 24 | 0.249 s |

All four independent CLI reruns exactly matched the earlier ordered train IDs, test IDs, test labels, both prediction arrays, model scores, support counts and confusion matrices. The five-fold JSON equaled the earlier result including every row and prediction. Each profile has its own console log, `metrics_summary.json` and four images. [Replay comparison](verification/replay_comparison.log) · [CV log](verification/cross_validation.log) · [Source hashes and numerical environment](verification/source_manifest.json)

For the isolated optimization comparison, we prepared the seed-42 full split once, limited BLAS to one thread using threadpoolctl and alternated the order of old and new matrix calls across three paired runs. The old calculation used `kernel.evaluate(train)` and `kernel.evaluate(test, train)`. The new calculation used `compute_kernel_matrices(kernel, train, test)`. Median elapsed times were 1.572 s and 0.898 s, respectively. Maximum absolute differences were 0 for both matrices on each run. This small timing experiment concerns CPU kernel construction on this host only. It excludes plotting, SVC training and disk output. [All paired times](verification/kernel_benchmark.log)

## Independent setup and rerun

Use Windows x86-64 with CPython 3.14.4 to match this environment. This run used an Intel Core i5-11300H, eight logical processors and about 8.36 GB installed RAM. The pipeline requires CPU memory for the data, circuits and dense Gram matrix. No special accelerator or service credentials are required. Requirements for other operating systems are available in the generic requirements file and remain separately testable.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-audit-win-py314.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m unittest -v
.\.venv\Scripts\python main.py --mode full --no-show --output-dir outputs/reproduction/full
.\.venv\Scripts\python main.py --no-show --output-dir outputs/reproduction/demo
.\.venv\Scripts\python main.py --original-range --no-show --output-dir outputs/reproduction/wide
.\.venv\Scripts\python main.py --legacy --no-show --output-dir outputs/reproduction/legacy
.\.venv\Scripts\python audit_results.py --replay-dir outputs/reproduction
```

Keep the supplied archive under `outputs` when running archive-verification tests. The code loads the dataset locally from scikit-learn after installation. Stage-specific clocks measure elapsed seconds and vary by machine. Source hashes identify the local files tested. Git's fetched `origin/main` was `acf6d0abf4912c2cb4d033fe45bdc2b8123633bd`; its ZIP is the historical upstream package. The local branch had no commit, so that upstream hash alone cannot identify these repairs. No authenticated origin for local changes can be inferred from a local hash.

## Reliability, security and remaining limits

Runtime classification uses local data, numerical routines and local file writes. There is no network endpoint, subprocess execution of user parameters, dynamic evaluation of patient data, pickle loading path or database query in these application modules. An OSV batch query returned zero indexed advisories for all 26 pinned name/version pairs on the audit date. This result is limited to advisories indexed by the service at query time. It supplies neither a source-code security certification nor a wheel integrity attestation. No vulnerability exploitation was performed. [Advisory query results](verification/osv.log)

Pre-existing unsigned archives carry whatever provenance their authors recorded. Exact replay of their scores cannot reconstruct unknown historical shot distributions or wall-clock timings. A data checksum identifies an array representation, not an authenticated acquisition path. PNG hashes detect stale or mixed artifacts; they do not certify who produced them. An ordinary OS publication error now rolls back completed file replacements. If rollback itself fails the runner attempts to retain the surviving previous plots in a named recovery directory. A hard stop during the short publication step can leave a stale `.publish.lock` or images whose hashes differ from the last summary. Inspect the lock's recorded PID and check the manifest before clearing an abandoned lock and rerunning. Distinct concurrent experiments should use their own output directories. This remains a local research runner with trusted filesystem paths.

The mathematical kernel scales as 2ⁿ amplitudes per row and a dense N² Gram matrix. Memory and SVC training become a constraint as the sample count grows; only four qubits and the supplied dataset were load-tested here. Hardware behavior, arbitrary circuit families, external patient cohorts, clinician workflows, GUI operation and universal reproducibility across library releases remain outside the executed evidence.
