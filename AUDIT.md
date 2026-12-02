# QSVM pipeline audit

## Verdict

The university report's seed-42 accuracies, confusion matrices, training accuracies and support-vector counts reproduced with exact Qiskit statevectors. The fixed-split results describe this dataset and configuration. The classical RBF classifier gave the higher observed accuracy and malignant recall in both the full split and the follow-up evaluation.

| Evaluation | QSVM correct | RBF correct | Malignant detected, QSVM / RBF |
|---|---:|---:|---|
| Wide demo, matched inputs | 15/25 | 24/25 | 0/9 and 8/9 |
| Revised demo, matched inputs | 24/25 | 24/25 | 8/9 and 8/9 |
| Revised full split, matched inputs | 134/143 | 137/143 | 45/53 and 48/53 |

The wide GitHub demo also gave 15/25 and 24/25. Its classical RBF used unscaled PCA scores and had 32 support vectors. The report's matched-angle wide demo had 37 classical support vectors. Equal accuracies concealed a real difference in the model inputs. The exact replay establishes agreement on the saved classification metrics. The archived GitHub JSON omits shot settings and simulator seed, so its particular kernel entries and elapsed times cannot be independently recovered from that file.

## Findings and repairs

- The downloaded code and the report described different defaults. The CLI now reproduces the university comparison by default, with separate switches for the wide matched-input comparison and the GitHub input convention. Each saved run records the simulator, angle interval, seed, input convention, class order, row IDs, ground truth and paired predictions.
- The downloaded pipeline failed on import. Its quantum kernel delegated fidelity settings to a library default. The simulator now evaluates exact squared statevector overlaps using installed Qiskit primitives. Regression checks compare individual matrix entries against a separately constructed compute–uncompute circuit, including the order of the test rows and training columns. The four-qubit circuit contains 8 H, 20 phase and 24 CX gates at depth 31.
- The split precedes fitting the standardizer, PCA and angle transformation. The fitted training interval permits held-out values beyond its endpoints. The implementation now requests an integer sample count directly and rejects counts outside the dataset size. It reports accuracy differences in percentage points. New ordinary runs write under `outputs/latest` to preserve the supplied experiment records.
- The full split shares all 100 demo observations with its test set. Each individual run has disjoint train and test IDs, but the demo outcome informed the encoding choice. This compromises the independence of the full test as an evaluation of that choice.
- On the full split, both models got 134 rows right, only RBF got 3 additional rows right, and both missed 6. The report's exact paired two-sided p-value of 0.25 follows from these three discordant observations. With the wide encoding, always predicting benign would have scored 16/25, one more than the QSVM.
- The first demo test observation was row 204. Its first three revised fidelities were 0.939437, 0.969579 and 0.803657. The wide, revised-demo and full training-pair median fidelities reproduced as 0.0507, 0.8153 and 0.8784. For figure 5, using each unordered pair once and linear percentile interpolation gives revised-demo quartiles 0.7159 and 0.8936; the printed 0.7158 and 0.8937 differ in the last digit. The full kernel's minimum eigenvalue was approximately −1.34 × 10⁻¹⁴, consistent with round-off.

## Follow-up on the remaining 469 observations

All 100 demo rows were excluded from both training and evaluation. Five stratified folds with shuffle seed 2026 gave each remaining observation one out-of-fold prediction. Each fold fitted its transformations on training rows. Both angle profiles and all model settings were fixed for this check. All classifiers used C = 1. RBF used gamma = scale.

| Model | Out-of-fold accuracy | Malignant recall | Benign classified correctly |
|---|---:|---:|---:|
| Wide QSVM | 269/469 (57.36%) | 30/175 (17.14%) | 239/294 |
| Revised QSVM | 446/469 (95.10%) | 160/175 (91.43%) | 286/294 |
| RBF, same four angles | 454/469 (96.80%) | 168/175 (96.00%) | 286/294 |
| RBF, all 30 standardized features | 457/469 (97.44%) | 169/175 (96.57%) | 288/294 |
| Linear SVM, all 30 standardized features | 456/469 (97.23%) | 168/175 (96.00%) | 288/294 |

The improved encoding also worked outside the demo. The interval changed both midpoint and width, so this experiment cannot attribute the gain to one of them. All folds come from the same Wisconsin dataset. Clinical performance would require external validation. The timings in the archives measure kernel construction with different implementations and cannot support a hardware speedup claim.

## Reproduction

The commands at the top of README.md regenerate the plots, individual predictions and cross-validation results. Verification used Python 3.14.4, Qiskit 2.6.1, NumPy 2.4.4 and scikit-learn 1.9.1. Seven unit and integration tests passed. The audit script checks the four replays against the historical metric files before evaluating the five folds. The university Word and PDF files remain the record of the earlier experiments; this audit supplies the corrections and additional results.
