# EEG Motor Imagery – Evaluation Report

- Dataset: PhysioNet EEG Motor Movement/Imagery (eegmmidb), imagined left vs right hand (runs 4, 8, 12)
- Subjects: 30 (S001–S030), 64 channels, 160 Hz, 3 s epochs, 8–30 Hz band-pass
- EEGNet training: 30 epochs, AdamW, cosine LR, label smoothing 0.1, seed 42
- Runtime: 46.9 min

Values are mean ± SD across subjects (%). Precision/recall/F1 are macro-averaged over both classes.
ITR uses the Wolpaw formula with a 3 s decision window. 'Above chance' = one-sided binomial test p < 0.05.

## Within-subject (5-fold CV, needs per-user calibration data)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa | ITR (bits/min) | Above chance |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA | 60.1 ± 13.3 | 60.0 ± 13.5 | 59.9 ± 13.4 | 59.7 ± 13.5 | 62.0 ± 16.5 | 0.198 | 1.79 | 9/30 |
| FBCSP+EA | 55.3 ± 13.9 | 54.9 ± 14.6 | 54.9 ± 14.0 | 53.2 ± 14.9 | 57.1 ± 16.8 | 0.099 | 1.24 | 5/30 |

## Cross-subject (unseen users, zero calibration, 5-fold GroupKFold)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa | ITR (bits/min) | Above chance |
|---|---|---|---|---|---|---|---|---|
| CSP+LDA | 56.5 ± 8.8 | 58.3 ± 17.8 | 56.5 ± 8.8 | 50.1 ± 12.7 | 64.1 ± 13.5 | 0.130 | 0.67 | 7/30 |
| FBCSP+EA | 65.6 ± 8.9 | 65.8 ± 8.9 | 65.6 ± 8.9 | 65.4 ± 9.0 | 70.3 ± 10.9 | 0.312 | 1.94 | 16/30 |
| EEGNet-SE | 51.8 ± 4.5 | 51.8 ± 8.2 | 51.4 ± 4.0 | 46.6 ± 6.6 | 49.7 ± 7.9 | 0.028 | 0.10 | 0/30 |
| EEGNet-SE+EA | 50.1 ± 6.2 | 49.5 ± 12.1 | 49.7 ± 6.1 | 43.7 ± 7.5 | 48.4 ± 8.2 | -0.006 | 0.13 | 1/30 |
| EEGNet-SE+EA+AdaBN | 51.0 ± 8.1 | 50.8 ± 8.9 | 50.9 ± 8.1 | 49.7 ± 8.6 | 48.6 ± 9.7 | 0.018 | 0.23 | 2/30 |

## Uncertainty-aware abstain (EEGNet-SE, pooled cross-subject)

| Confidence threshold | Coverage | Accuracy on accepted trials |
|---|---|---|
| 0.50 | 100.0% | 51.8% |
| 0.55 | 15.3% | 46.6% |
| 0.60 | 0.1% | 100.0% |
| 0.65 | 0.0% | nan% |
| 0.70 | 0.0% | nan% |
| 0.75 | 0.0% | nan% |
| 0.80 | 0.0% | nan% |

Figures: `model_comparison.png`, `per_subject_accuracy.png`, `confusion_and_abstain.png`.
Per-subject numbers: `per_subject_metrics.csv`.
