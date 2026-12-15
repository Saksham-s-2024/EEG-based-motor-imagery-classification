# Deployed model + USP feature evaluation

- Checkpoint: EEGNet-SE trained on S001–S025 (1125 trials), 40 epochs, Euclidean alignment = True
- Hold-out (never seen): S026, S027, S028, S029, S030

## Trial-level hold-out metrics

| Subject | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa |
|---|---|---|---|---|---|---|
| S026 | 53.3% | 52.8% | 52.7% | 52.5% | 52.8% | 0.054 |
| S027 | 62.2% | 62.5% | 62.4% | 62.1% | 65.0% | 0.246 |
| S028 | 57.8% | 57.8% | 57.6% | 57.4% | 50.8% | 0.153 |
| S029 | 86.7% | 88.0% | 86.5% | 86.5% | 90.5% | 0.732 |
| S030 | 71.1% | 71.0% | 71.1% | 71.1% | 71.0% | 0.421 |
| **Pooled** | **66.2%** | **66.2%** | **66.2%** | **66.2%** | **67.8%** | **0.324** |

## USP 2 – Real-time asynchronous streaming (0.5 s hop, evidence threshold 0.62)

| Subject | Recording | Command accuracy | Cue coverage | False activations in rest | Artifact windows blocked | Cursor hits L/R |
|---|---|---|---|---|---|---|
| S026 | 369 s | 64.3% | 51.8% | 56.2% | 9/733 | 47/18 |
| S027 | 369 s | 59.8% | 53.7% | 53.7% | 100/733 | 29/36 |
| S028 | 369 s | 52.4% | 63.6% | 32.7% | 146/733 | 12/48 |
| S029 | 372 s | 90.8% | 80.2% | 62.6% | 19/739 | 96/36 |
| S030 | 372 s | 70.7% | 50.6% | 53.6% | 121/739 | 44/33 |

Overall command accuracy: **69.1%** over 486 committed decision windows; overall rest false-activation rate **51.8%**.

## USP 1 – Explainable neuro-decoding (Integrated Gradients on hold-out trials)

- Trials explained: 225
- Share of decision evidence from sensorimotor cortex: **27.2%** (chance = 32.8% → **0.83x** lift)
- Model agrees with C3/C4 ERD physiology on 58.1% of 191 clearly lateralised trials
- Accuracy by trust level: LOW: 66.2% (n=225)

Figure: `xai_group_brain_maps.png`.

Runtime: 9.6 min
