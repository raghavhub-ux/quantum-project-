# Independent WDBC benchmark

**Finding.** With four qubits, two layers and SVM penalty C = 1, narrowing the angle interval improved classification at both tested midpoints. The revised model reproduced the reported full-split classifications. A fixed classical RBF model using all 30 features had higher observed accuracy than every fixed or nested quantum configuration on each of three five-fold partitions. The relative order of the *tuned four-feature* models varied by partition.

## Design and execution

From the project root run:

```powershell
python research/experiment_factorial.py
python research/experiment_timing.py
```

The scripts read the scikit-learn WDBC data, independently recreate the historical 100-row demo subset, and check its row identities against the archived demo. The classification experiment excludes those 100 rows throughout fitting, hyperparameter selection and prediction. The remaining 469 rows comprise 175 malignant and 294 benign cases. The experiment used stratified five-fold partitions with seeds 2026, 2027 and 2028. The primary partition, seed 2026, matches the previous audit. The other two explore sensitivity to the partition. Every observation receives one held-out prediction per partition. A total of 1,407 prediction rows describe 469 distinct cases.

Each fold fits a standardizer, four-component PCA and training min–max transform anew. Centre *m* and total width *w* define the angles as x = m + w(u − ½), where u is a component's train-scaled value on [0, 1]. Values for held-out cases can extrapolate. Both circuit variants use two layers of H gates and single-qubit phases. The ZZ variant adds all six pairwise phases per layer. The Z control consists of four separate qubits. RBF4 uses the same four rescaled coordinates, with gamma = scale. We use their zero-centred version since a common additive shift and positive scalar width leave this RBF kernel unchanged when gamma is recomputed. RBF30 and Linear30 operate on fold-standardized original measurements. All fixed models use C = 1. The constant majority baseline uses the training-fold majority. A separate negative control randomly permutes the training labels within each fold for the revised QSVM while keeping held-out diagnoses intact.

## Factorial ablation

Percentages are pooled out-of-fold accuracy within each partition. Malignant recall refers to the primary partition. No configuration was selected on an outer fold to produce these fixed-model estimates.

| Circuit | Midpoint | Width (rad) | Accuracy 2026 | Accuracy 2027 | Accuracy 2028 | Malignant detected, 2026 |
|---|---:|---:|---:|---:|---:|---:|
| ZZ | 0 | 2π | 57.36% | 61.41% | 60.13% | 30/175 |
| ZZ | π | 2π | 72.71% | 70.79% | 69.94% | 89/175 |
| ZZ | 0 | 1 | 91.47% | 91.47% | 88.70% | 155/175 |
| ZZ | π | 1 | 95.10% | 94.88% | 95.31% | 160/175 |
| Z | 0 or π | 2π | 74.84% | 75.05% | 75.48% | 97/175 |
| Z | 0 or π | 1 | 94.88% | 95.10% | 95.10% | 159/175 |

At midpoint zero, reducing width improved primary ZZ accuracy by **34.11 percentage points**. At midpoint π it improved accuracy by **22.39 points**. Moving the midpoint from zero to π improved primary ZZ accuracy by 15.35 points for wide inputs and 3.62 points for narrow inputs (unrounded counts). These effects depend on the other parameter. The Z-only control has identical behaviour at both centres because P(2(x+π)) = P(2x). In the ZZ circuit, translating the inputs also modifies the two-variable phases through (π − xᵢ)(π − xⱼ). The data identify an encoding sensitivity; the project has measured no biological cause or general scaling law.

In the narrow π-centred model, removing all pairwise gates changed net correct counts by −1, +1 and −1, respectively. For the primary partition only one row distinguished the two models. At the original wide zero-centred setting, the circuit without pairwise gates did substantially better. The no-pair control challenges any general claim that the entangling blocks caused the reported improvement.

## Classical baselines and matched tuning

| Model | Accuracy 2026 | Accuracy 2027 | Accuracy 2028 | Balanced accuracy 2026 | Malignant detected, 2026 |
|---|---:|---:|---:|---:|---:|
| Majority rule | 62.69% | 62.69% | 62.69% | 50.00% | 0/175 |
| Revised QSVM, shuffled training labels | 62.69% | 62.69% | 62.69% | 50.00% | 0/175 |
| Revised QSVM | 95.10% | 94.88% | 95.31% | 94.35% | 160/175 |
| RBF4 | 96.80% | 96.38% | 96.38% | 96.64% | 168/175 |
| RBF30 | 97.44% | 97.44% | 97.44% | 97.27% | 169/175 |
| Linear30 | 97.23% | 96.38% | 96.80% | 96.98% | 168/175 |
| Tuned four-feature ZZ | 96.59% | 95.95% | 95.95% | 96.35% | 167/175 |
| Tuned four-feature RBF | 96.16% | 96.38% | 95.31% | 95.78% | 165/175 |

The two tuned families each received 12 candidates. ZZ crosses four angle intervals with C ∈ {0.1, 1, 10}. RBF crosses gamma multipliers {0.25, 1, 4, 16} with the same C grid. Three stratified inner folds select the candidate with the highest mean balanced accuracy. Standardization, PCA and angle ranges are refitted in each inner training set. Ties use candidate declaration order. All 15 outer fits selected the narrow π-centred ZZ profile and C = 10. The paired counts of *only tuned ZZ correct / only tuned RBF correct* were 6/4, 3/5 and 4/1. These small, changing margins make a superiority claim untenable. Equal search counts give a clear budget but cannot guarantee equally favourable grids.

## Uncertainty and decision criteria

The historical full split contains 143 test cases and produced 134 and 137 correct predictions for revised ZZ and matched RBF. For a fixed model evaluated on independent cases, Wilson 95% intervals given these counts are 88.47–96.65% and 91.15–98.06%. Under the paired equal-error null, the two-sided exact McNemar p-value for discordant counts 0/3 is 0.25. Both the intervals and p-value are **descriptive** here: all 100 demo cases used in developing the encoding recur in that test. The intervals do not account for data-dependent model design or sampling from new centres.

For the added experiment the empirical range over three partitions describes split sensitivity. The three partitions reuse the same cases and have overlapping training folds. A binomial interval on 1,407 rows, an independent-samples t-test on 15 folds, or an unadjusted search through the eight ablations would understate uncertainty. The result is exploratory, and the team previously saw aggregate results from the same WDBC population. A confirmatory comparison would freeze preprocessing and tuning, register the malignant-sensitivity and paired-error endpoints, and apply both models once to a genuinely independent cohort with equivalent feature definitions. New patients and acquisition sites are needed to assess clinical transfer.

## Independent numerical checks

For computational basis bits b, define S as the sum of bⱼxⱼ over qubits j. For ZZ, add (bⱼ XOR bₖ)(π−xⱼ)(π−xₖ) for each j < k. The independent simulator multiplies the basis amplitude by exp(2iS) after each tensor Hadamard. Starting from uniform amplitudes after the first H layer, it evaluates the second Hadamard as a 16-dimensional Walsh–Hadamard matrix. The fidelity matrix uses the squared magnitude of amplitude overlaps. This implementation shares no state-preparation code with the main pipeline.

For each of eight variants in each primary fold, the script cross-checked the 12-by-12 Gram matrix for the first six training and six test inputs against separate Qiskit Z or ZZ circuits. The largest absolute discrepancy was 6.6 × 10⁻¹⁵; the largest amplitude-vector norm error was 3.4 × 10⁻¹⁶ or less. Independently computed primary predictions for all five models in the previous audit matched the saved row-level results. Replaying the historical full split reproduced each of the 143 predictions for both quantum implementations and the matched classical comparator.

## CPU execution cost

Separate full-split timing used 426 train and 143 test rows after identical preprocessing. Five timed iterations followed one warm-up for each implementation, with one BLAS thread and the interactive session's existing OS load. Numbers include construction of the required matrices and SVC fitting/prediction. Loading, preprocessing, imports and rendering were outside the timer. The classical RBF calculation occurs inside SVC.

| Implementation | Median (ms) | Observed min–max (ms) |
|---|---:|---:|
| Classical RBF4 | 2.44 | 2.30–3.33 |
| NumPy full-ZZ statevectors | 5.83 | 5.10–11.92 |
| Qiskit full-ZZ statevectors | 938.61 | 910.63–1049.59 |

The Qiskit timing uses explicitly bound circuits and one state preparation per case, as in this benchmark script. It measures local software costs. Physical measurements, queuing, finite shots and device noise are outside this experiment. The four-qubit dense vectorized alternative is practical here; its 2ⁿ × 2ⁿ dense Hadamard becomes prohibitive at larger n.

## Evidence files

- [Independent implementation](experiment_factorial.py) and [timing harness](experiment_timing.py).
- [Experiment summary](evidence/experiment_summary.json) includes all 15 model variants per partition, fold accuracies, class-specific confusion matrices, inner-fold selections, dependency versions, digest of ordered data and excluded row identities.
- [Out-of-fold predictions](evidence/experiment_predictions.csv) carry a row ID, partition seed, outer fold and truth with every prediction.
- [CPU timer records](evidence/experiment_timing.json) list local platform information and raw per-iteration durations.
