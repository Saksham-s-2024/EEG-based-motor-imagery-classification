# Deployed model + USP feature evaluation

- Checkpoint: EEGNet-SE trained on 100 subjects (S001–S109, 9007 trials, runs [4, 8, 12, 3, 7, 11]), 40 epochs, Euclidean alignment = True
- Input: 21 channels, 4–40 Hz, 3 s epochs (160 Hz)
- Hold-out (never seen): S026, S027, S028, S029, S030

## Trial-level hold-out metrics

| Subject | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa |
|---|---|---|---|---|---|---|
| S026 | 71.1% | 71.0% | 70.8% | 70.9% | 78.0% | 0.418 |
| S027 | 73.3% | 73.5% | 73.4% | 73.3% | 75.1% | 0.467 |
| S028 | 82.2% | 82.5% | 82.1% | 82.1% | 85.0% | 0.644 |
| S029 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| S030 | 80.0% | 81.7% | 79.2% | 79.3% | 89.5% | 0.592 |
| **Pooled** | **81.3%** | **81.3%** | **81.3%** | **81.3%** | **87.8%** | **0.626** |

## USP 2 – Real-time asynchronous streaming (0.5 s hop, evidence threshold 0.62)

| Subject | Recording | Command accuracy | Cue coverage | False activations in rest | Artifact windows blocked | Cursor hits L/R |
|---|---|---|---|---|---|---|
| S026 | 369 s | 73.3% | 71.6% | 69.1% | 13/733 | 151/8 |
| S027 | 369 s | 66.0% | 61.7% | 55.6% | 103/733 | 26/58 |
| S028 | 369 s | 67.5% | 49.4% | 52.5% | 84/733 | 15/41 |
| S029 | 372 s | 98.0% | 92.0% | 72.9% | 16/739 | 105/83 |
| S030 | 372 s | 76.9% | 48.1% | 54.2% | 145/739 | 50/27 |

Overall command accuracy: **78.6%** over 523 committed decision windows; overall rest false-activation rate **60.9%**.

## USP 1 – Explainable neuro-decoding (Integrated Gradients on hold-out trials)

- Trials explained: 225
- Share of decision evidence from sensorimotor cortex: **100.0%** (chance = 100.0% → **1.00x** lift)
- Model agrees with C3/C4 ERD physiology on 70.2% of 191 clearly lateralised trials
- Accuracy by trust level: HIGH: 81.3% (n=225)

Figure: `xai_group_brain_maps.png`.

Runtime: 30.0 min
