# Viva speaking guide

## The question

Given 30 measurements from a breast mass, can a classifier predict its recorded diagnosis? Our specific question was how encoding the measurements as angles affects a four-qubit classifier, and whether the quantum similarity helps compared with an ordinary SVM. Prior researchers already investigated quantum classifiers on this dataset. Our contribution is a controlled, reproducible comparison.

## Follow one sample

1. Start with measurements derived from an image of a fine-needle aspirate. The program reads numerical features, including radius, texture and shape.
2. Set test cases aside. Learn training means and scales, standardize the columns, and use PCA to compress them into four scores. Each score combines several original measurements.
3. Convert the four scores into angles using training minima and maxima. Apply those same fitted operations to a test case.
4. Encode the angles in four simulated qubits. Hadamard gates create superpositions, phase gates encode features, and pair gates encode interactions. Repeat the layer twice.
5. Compare pairs of encoded states. Squared overlap gives similarity from zero to one. Build a training similarity matrix and compare each test case with training cases.
6. Train an SVM using these similarities. The comparison SVM instead uses an RBF similarity that decreases with distance. Both learn from the same training diagnoses.
7. Compare predictions with the withheld diagnoses. Accuracy counts all correct calls. Malignant recall asks what fraction of malignant cases were detected.

## The decisive experiments

Wide angles gave 15/25 correct in the demo and missed all nine malignant cases. Revised angles centred at π with total width one gave 24/25. For the full split, the revised model detected 45/53 malignant cases; RBF detected 48/53. Both correctly classified 89/90 benign cases. Since the original 100 demo records recur in the full test, we also excluded them and tested on the other 469 with five-fold cross-validation. The revised QSVM got 446 right, matched RBF 454 and full-feature RBF 457.

Changing the interval changed both its width and centre. We varied them separately and removed pairwise gates as a control. Narrowing helped at both centres. On the primary partition, removing pair gates from the narrow π-centred circuit changed only one prediction. The experiments support encoding sensitivity; they provide no evidence of a clinical or computational quantum advantage.

## Five-person rehearsal

| Speaker | Explain | Expect this follow-up |
|---|---|---|
| Anay | Motivation, dataset and research gap | What is original about this comparison? |
| Khush | Splits, scaling and four-component PCA | Why fit transformations only on training cases? |
| Agrim | Qubits, gates, phase encoding and fidelity | Which part of training is actually quantum? |
| Veer | RBF baseline, errors and malignant recall | Why can high accuracy hide serious mistakes? |
| Aditya | Reproduction, controls, limitations and demo | Does the study establish a quantum advantage? |

These are presentation assignments. Each person should be able to explain the full workflow and the difference between the 25-case demo, 143-case full holdout and 469-case follow-up.
