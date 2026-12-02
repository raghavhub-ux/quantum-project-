# Breast tumour classification with a four-qubit fidelity kernel

B.Tech CSE project, BML Munjal University. We compare two support vector classifiers on Wisconsin Diagnostic Breast Cancer measurements. One computes similarity using a simulated quantum circuit. The other uses a classical radial basis function. The main experiment asks how the numerical encoding of the measurements changes predictions.

## Start here

- [Viva guide](docs/VIVA.md) explains the question, experiment and conclusions.
- [Research assessment](research/ASSESSMENT.md) links the scientific evidence and known limitations.
- [University report](output/pdf/QSVM_BMU_Report.pdf) describes the original experiments.
- [Benchmark](research/BENCHMARK.md) includes later ablations, classical baselines and matched tuning.

## Run locally

For the interactive dashboard, install the dependencies below, run `python dashboard.py` with that interpreter and open **http://127.0.0.1:8765**. Select a verified experiment to inspect the circuit, fidelity matrix, accuracy, confusion matrices and individual predictions. **Run simulation** executes that profile locally and saves its fresh results under `runs/dashboard/`. The server binds to the loopback interface.

The verified environment is Windows x86-64 with CPython 3.14.4. From the repository root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-audit-win-py314.txt
.\.venv\Scripts\python -m unittest -v
.\.venv\Scripts\python main.py --mode demo --no-show
.\.venv\Scripts\python main.py --mode full --no-show --output-dir runs/full
```

The demo uses 100 records; full mode uses all 569. The default output is in `outputs/latest`. Open the generated metrics JSON for row IDs, labels, predictions and class order. The plots folder contains the circuit, kernel heatmap, confusion matrices and accuracy chart. Use `--original-range` for the wide-angle ablation and `--legacy` for the original GitHub comparator. See [reproduction instructions](research/REPRODUCE.md) for all four replays and the nested experiments.

## Repository structure

| Location | Purpose |
|---|---|
| main.py, config.py | Command-line runner and experiment settings |
| dataset.py | Split rows and fit scaling, PCA and angle mapping |
| quantum_kernel.py | Build the ZZ circuit and calculate exact state overlaps |
| models.py, visualization.py | Fit both classifiers, score predictions and draw figures |
| test_pipeline.py, audit_results.py | Regression tests and verification against historical results |
| research/ | Literature, mathematical and engineering audits, experiment code and evidence |
| output/ | University documents, viva materials and original verification logs |
| outputs/, archived_original_outputs/ | Reference metrics and plots used to reproduce historical comparisons |
| docs/ | Viva notes and historical project guide |

## Reading the results

On the fixed full split, the revised quantum classifier got 134/143 correct and the matched RBF got 137/143. All 100 demo rows recur in that test. Excluding the demo, the primary five-fold comparison gave 446/469 and 454/469 respectively. These are retrospective results for published measurements using a CPU simulator. External clinical validation and physical quantum performance remain open.
