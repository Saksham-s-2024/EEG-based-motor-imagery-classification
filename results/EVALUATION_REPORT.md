# EEG Motor Imagery – Evaluation Report

- Dataset: PhysioNet EEG Motor Movement/Imagery (eegmmidb), imagined left vs right hand (runs 4, 8, 12)
- Subjects: 5 (S001–S005), 64 channels, 160 Hz, 3 s epochs, 8–30 Hz band-pass
- EEGNet-SE+EA (improved): 21 sensorimotor channels, 4–40 Hz, per-subject EA; each fold is trained on the training-fold subjects + 3 extra PhysioNet subjects (never test subjects), imagery + executed-movement runs; tested on imagery runs only
- EEGNet training: 1 epochs, AdamW, cosine LR, label smoothing 0.1, seed 42
- Runtime: 0.8 min

Values are mean ± SD across subjects (%). Precision/recall/F1 are macro-averaged over both classes.
ITR uses the Wolpaw formula with a 3 s decision window. 'Above chance' = one-sided binomial test p < 0.05.

## Cross-subject (unseen users, zero calibration, 5-fold GroupKFold)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa | ITR (bits/min) | Above chance |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA | 57.8 ± 6.5 | 54.4 ± 17.6 | 58.1 ± 6.1 | 53.7 ± 12.1 | 61.0 ± 7.5 | 0.161 | 0.55 | 1/5 |
| FBCSP+EA | 59.6 ± 9.3 | 59.6 ± 9.3 | 59.6 ± 9.3 | 59.5 ± 9.3 | 66.5 ± 5.9 | 0.192 | 0.96 | 1/5 |
| EEGNet-SE | 50.2 ± 2.0 | 25.1 ± 1.0 | 50.0 ± 0.0 | 33.4 ± 0.9 | 51.9 ± 4.7 | 0.000 | 0.01 | 0/5 |
| EEGNet-SE+EA | 50.2 ± 2.0 | 25.1 ± 1.0 | 50.0 ± 0.0 | 33.4 ± 0.9 | 51.9 ± 6.4 | 0.000 | 0.01 | 0/5 |
| EEGNet-SE+EA+AdaBN | 51.1 ± 8.5 | 52.0 ± 9.5 | 51.3 ± 8.6 | 49.9 ± 8.1 | 50.4 ± 7.5 | 0.025 | 0.16 | 0/5 |
| EEGNet-SE+EA (improved) | 52.9 ± 7.6 | 53.0 ± 7.8 | 52.8 ± 7.5 | 52.5 ± 7.5 | 53.4 ± 7.0 | 0.057 | 0.25 | 0/5 |

## Uncertainty-aware abstain (EEGNet-SE+EA (improved), pooled cross-subject)

| Confidence threshold | Coverage | Accuracy on accepted trials |
|---|---|---|
| 0.50 | 100.0% | 52.9% |
| 0.55 | 0.0% | nan% |
| 0.60 | 0.0% | nan% |
| 0.65 | 0.0% | nan% |
| 0.70 | 0.0% | nan% |
| 0.75 | 0.0% | nan% |
| 0.80 | 0.0% | nan% |

Figures: `model_comparison.png`, `per_subject_accuracy.png`, `confusion_and_abstain.png`.
Per-subject numbers: `per_subject_metrics.csv`.
