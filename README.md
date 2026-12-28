# EEG based motor imagery classification

**Live demo: https://eeg-motor-imagery.vercel.app**

The demo replays recorded model output for five people the model never saw in training (S026–S030).
It runs entirely in the browser, and the decision threshold is recomputed live. To decode through the
Python server instead, see step 4 below.

Brain-Computer Interface (BCI) framework for real-time EEG signal processing, CSP spatial filtering,
PyTorch EEGNet modeling, and low-latency ONNX / FastAPI deployment, with two standout product features:

1. **Explainable Neuro-Decoding ("glass-box BCI")**: every decision comes with an Integrated-Gradients
   scalp map, a brain-region breakdown, a *neuro-plausibility trust score*, a C3/C4 ERD physiology
   cross-check and a plain-English explanation.
2. **Real-time asynchronous streaming BCI + live dashboard**: continuous EEG is decoded with a sliding
   3 s window every 0.5 s (SQI artifact gate → online Euclidean alignment → EEGNet-SE → evidence
   accumulator with hysteresis) and drives a cursor in a browser dashboard, with live accuracy,
   false-activation rate and ITR.

Built on top of: SQI artifact gatekeeper, uncertainty-aware abstain (3-class: left / right / idle),
zero-click AdaBN calibration, Euclidean alignment, Filter-Bank CSP and SE-attention EEGNet.

## Dataset
PhysioNet EEG Motor Movement/Imagery (eegmmidb), left vs right hand, 160 Hz, 3 s epochs.

| | Deployed EEGNet-SE | Classical CSP / FBCSP baselines |
|---|---|---|
| Channels | 21 sensorimotor | 64 |
| Band-pass | 4–40 Hz | 8–30 Hz |
| Training runs | imagined (4, 8, 12) + executed (3, 7, 11) | imagined (4, 8, 12) |

The deployed model is trained on 100 subjects (9,007 trials) and tested on imagined movement only, from
the held-out subjects S026–S030. S088, S092, S100 and S104 are excluded for sampling-rate or annotation
problems. The signal-quality gate checks all 64 channels at 8–30 Hz.
Data is downloaded automatically by MNE into `data/`.

## Project layout
```
config/config.py          paths, bands, channel lists, hold-out demo subjects
src/data_loader.py        PhysioNet download + loading
src/preprocessing.py      filtering, epoching, SQI gate, Euclidean alignment, ERD markers
src/models/eegnet.py      EEGNet-SE (+ AdaBN, MC-dropout, abstain)
src/models/classical.py   CSP+LDA, CSP+SVM, FBCSP+EA ensemble
src/benchmark.py          full evaluation (within- and cross-subject, all metrics, plots)
src/train_deploy.py       trains the deployed checkpoint, exports ONNX, evaluates USP features
src/explainability.py     USP 1: Integrated Gradients, trust score, topomaps, explanations
src/streaming.py          USP 2: asynchronous streaming decoder + offline session simulator
src/api.py                FastAPI: /predict, /explain, /stream/{subject}, /dashboard, calibration
dashboard/index.html      dashboard, live under FastAPI or as a static replay
dashboard/replay.js       static replay + JS port of the streaming decoder
src/export_demo.py        records the static replay data
test_api.py               end-to-end API verification
results/                  reports, metrics CSVs and figures
```

## Setup and run
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Full benchmark (tests on S001–S030; S031–S109 are extra training data for the improved EEGNet)
python -m src.benchmark --subjects 1-30 --epochs 30

# 2. Train + export the deployed model (100 subjects, ~30 min), evaluate on unseen S026–S030
python -m src.train_deploy --align --epochs 40

# 3. API tests
python test_api.py

# 4. Live demo
uvicorn src.api:app
# open http://127.0.0.1:8000/dashboard  (API docs: http://127.0.0.1:8000/docs)

# 5. Static demo (no Python server; replays recorded model output, this is what gets deployed)
python -m src.export_demo            # re-run after retraining; writes dashboard/demo/*.json
node dashboard/replay.test.mjs       # checks the browser decoder against src/streaming.py
python -m http.server 8123 -d dashboard
# open http://localhost:8123
```

## API
| Endpoint | Purpose |
|---|---|
| `GET /` | health, loaded models, active features |
| `POST /predict` | SQI gate → online EA + AdaBN → uncertainty-aware 3-class decision |
| `POST /explain` | prediction + IG brain map (base64 PNG), region relevance, trust score, ERD check, explanation |
| `GET /stream/{subject}?speed=2&threshold=0.62` | Server-Sent Events: real-time replay through the asynchronous decoder |
| `GET /dashboard` | live neuro-control dashboard |
| `POST /calibration/reset`, `GET /calibration/status` | session calibration state |

## Results
Deployed model on the five held-out subjects, with no per-user training:

| Subject | Trial accuracy | ROC-AUC | Streaming command accuracy | False activations at rest |
|---|---|---|---|---|
| S026 | 71.1% | 78.0% | 73.3% | 69.1% |
| S027 | 73.3% | 75.1% | 66.0% | 55.6% |
| S028 | 82.2% | 85.0% | 67.5% | 52.5% |
| S029 | 100.0% | 100.0% | 98.0% | 72.9% |
| S030 | 80.0% | 89.5% | 76.9% | 54.2% |
| **Overall** | **81.3%** | **87.8%** | **78.6%** | **60.9%** |

- Retraining raised held-out trial accuracy from 66.2% to 81.3%. See
  [the improvement report](report/Accuracy_Improvement_Report.pdf); the original model and results are in
  `results/before_improvement/`.
- Streaming figures use the default evidence threshold of 0.62. The main limitation is false activations:
  the decoder still issues a command in 60.9% of rest windows.
- Full metrics: [`results/deploy_report.md`](results/deploy_report.md).
