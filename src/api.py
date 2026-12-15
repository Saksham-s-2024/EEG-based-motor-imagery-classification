import asyncio
import copy
import json
import os
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config.config import DEMO_HOLDOUT_SUBJECTS, PHYSIONET_CHANNELS, SAMPLING_RATE
from src.explainability import explain_trial
from src.models.eegnet import EEGNet
from src.preprocessing import assess_signal_quality, normalize_epochs, sqi_view
from src.streaming import (HOP, TRACE_CHANNELS, WINDOW, OnlineAligner, StreamingDecoder,
                           load_subject_continuous, window_label)

app = FastAPI(
    title="EEG Motor Imagery Classification API (Production BCI)",
    description=("Operational 3-Class BCI inference engine with SQI gatekeeper, zero-click AdaBN + online "
                 "Euclidean-alignment calibration, uncertainty-aware abstain, explainable neuro-decoding "
                 "(Integrated-Gradients brain maps) and a real-time streaming dashboard.")
)

# Base directory for model artifacts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "eegnet_checkpoint.pth")
META_PATH = os.path.join(BASE_DIR, "eegnet_checkpoint.json")
ONNX_PATH = os.path.join(BASE_DIR, "eegnet.onnx")
DASHBOARD_PATH = os.path.join(BASE_DIR, "dashboard", "index.html")

model_meta = {"euclidean_alignment": False}
if os.path.exists(META_PATH):
    with open(META_PATH) as f:
        model_meta.update(json.load(f))
USE_EA = bool(model_meta.get("euclidean_alignment", False))
# Requests always carry all 64 channels (the SQI gate uses frontal channels); the model reads
# only the channels it was trained on, band-passed like its training data.
MODEL_CHANNELS = list(model_meta.get("channel_names", PHYSIONET_CHANNELS))
MODEL_CH_IDX = [PHYSIONET_CHANNELS.index(c) for c in MODEL_CHANNELS]
MODEL_BAND = tuple(model_meta.get("band_hz", [8.0, 30.0]))


def _load_torch_model():
    if not os.path.exists(CHECKPOINT_PATH):
        return None
    m = EEGNet(channels=len(MODEL_CHANNELS), samples=480, num_classes=2)
    try:
        m.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    except RuntimeError as e:  # stale checkpoint from an older architecture
        print(f"[api] Could not load checkpoint ({e}). Retrain with `python -m src.train_deploy`.")
        return None
    m.eval()
    return m


# 1. PyTorch EEGNet: online AdaBN (mutated in place by /predict) ...
torch_model = _load_torch_model()
# ... and a frozen copy for explanations and streaming sessions
base_model = copy.deepcopy(torch_model) if torch_model is not None else None

# 2. ONNX Session as fallback/alternative runtime
onnx_session = None
input_name = None
if os.path.exists(ONNX_PATH):
    try:
        onnx_session = ort.InferenceSession(ONNX_PATH, providers=['CPUExecutionProvider'])
        input_name = onnx_session.get_inputs()[0].name
    except Exception:
        onnx_session = None

# Online Calibration / Session State
calibration_state = {
    "adapted_trials_count": 0,
    "adabn_active": True,
    "aligner": OnlineAligner(len(MODEL_CHANNELS)) if USE_EA else None,
}


class EEGInferenceRequest(BaseModel):
    # Expects 2D list matching shape: (64 channels, 480 time samples), band-passed to the
    # checkpoint's band_hz (see GET /), PhysioNet channel order
    data: list[list[float]]
    confidence_threshold: float = 0.72
    temperature: float = 1.0
    mc_samples: int = 0
    enable_adabn: bool = True
    adabn_momentum: float = 0.05


class ExplainRequest(BaseModel):
    data: list[list[float]]
    include_topomap: bool = True
    ig_steps: int = 32


def to_model_input(arr: np.ndarray, aligner: OnlineAligner | None) -> np.ndarray:
    """Apply exactly the preprocessing used during training: channel selection, (online EA), z-score."""
    arr = arr[MODEL_CH_IDX]
    x = arr * 1e6 if np.max(np.abs(arr)) < 0.01 else arr
    if aligner is not None:
        x = aligner(x.astype(np.float64))
    return normalize_epochs(x[None])[0]


def _validate(arr: np.ndarray):
    if arr.shape != (64, 480):
        raise HTTPException(status_code=400, detail=f"Expected EEG signal shape (64, 480), got {arr.shape}")


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "EEG Motor Imagery Operational BCI",
        "pytorch_model_loaded": torch_model is not None,
        "onnx_model_loaded": onnx_session is not None,
        "model_meta": {k: v for k, v in model_meta.items() if k not in ("history", "train_subjects")},
        "expected_input": {"shape": [64, 480], "band_hz": list(MODEL_BAND),
                           "model_channels": MODEL_CHANNELS},
        "features": {
            "sqi_gatekeeper": True,
            "uncertainty_abstain_3class": True,
            "zero_click_adabn_calibration": True,
            "online_euclidean_alignment": USE_EA,
            "explainable_neuro_decoding": base_model is not None,
            "realtime_streaming_dashboard": base_model is not None,
        },
        "calibration_status": {
            "adapted_trials_count": calibration_state["adapted_trials_count"],
            "adabn_active": calibration_state["adabn_active"]
        }
    }


@app.get("/calibration/status")
def get_calibration_status():
    return {
        "status": "ok",
        "adapted_trials_count": calibration_state["adapted_trials_count"],
        "adabn_active": calibration_state["adabn_active"]
    }


@app.post("/calibration/reset")
def reset_calibration():
    """
    Resets the online adapted BatchNorm statistics (and the online EA reference covariance)
    back to the base pre-trained checkpoint.
    """
    global torch_model
    fresh = _load_torch_model()
    if fresh is not None:
        torch_model = fresh
    calibration_state["adapted_trials_count"] = 0
    calibration_state["aligner"] = OnlineAligner(len(MODEL_CHANNELS)) if USE_EA else None
    return {
        "status": "success",
        "message": "BatchNorm running statistics reset to base checkpoint weights.",
        "adapted_trials_count": 0
    }


@app.post("/predict")
def predict(request: EEGInferenceRequest):
    arr = np.array(request.data, dtype=np.float32)
    _validate(arr)

    # =========================================================================
    # FEATURE 1: Automated Artifact Rejection & SQI Gatekeeper
    # =========================================================================
    quality = assess_signal_quality(sqi_view(arr, MODEL_BAND))
    if not quality["is_valid"]:
        return {
            "status": "artifact_detected_retrying",
            "prediction": None,
            "class_id": None,
            "confidence": 0.0,
            "signal_quality_score": quality["signal_quality_score"],
            "artifact_detected": True,
            "artifact_type": quality["artifact_type"],
            "details": quality["details"],
            "calibration_trials_adapted": calibration_state["adapted_trials_count"],
            "message": f"Trial rejected due to {quality['artifact_type']}. System suppressed inference to prevent false actuation."
        }

    # Same normalisation (and optional online EA) as training
    x_model = to_model_input(arr, calibration_state["aligner"])

    # =========================================================================
    # FEATURE 2 & 3: Online AdaBN Adaptation & Uncertainty-Aware Inference
    # =========================================================================
    tensor_input = torch.tensor(x_model, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, C, 480)

    if torch_model is not None:
        # Perform online AdaBN calibration on clean incoming test trial
        if request.enable_adabn and calibration_state["adabn_active"]:
            torch_model.adapt_batchnorm_online(tensor_input, momentum=request.adabn_momentum)
            calibration_state["adapted_trials_count"] += 1

        # Uncertainty-Aware 'Abstain / Idle State' Inference (3-Class)
        infer_res = torch_model.predict_with_uncertainty(
            tensor_input,
            temperature=request.temperature,
            confidence_threshold=request.confidence_threshold,
            mc_samples=request.mc_samples,
            adapt_bn=False
        )

        response = {
            "status": infer_res["status"],
            "prediction": infer_res["prediction"],
            "class_id": infer_res["class_id"],
            "is_abstain": infer_res["is_abstain"],
            "confidence": infer_res["confidence"],
            "probabilities": infer_res["probabilities"],
            "predictive_entropy": infer_res["predictive_entropy"],
            "epistemic_uncertainty": infer_res["epistemic_uncertainty"],
            "signal_quality_score": quality["signal_quality_score"],
            "artifact_detected": False,
            "calibration_trials_adapted": calibration_state["adapted_trials_count"]
        }

        if infer_res["is_abstain"]:
            response["message"] = (
                f"Confidence ({infer_res['confidence']:.2f}) below threshold ({request.confidence_threshold}). "
                "User is resting or in idle/transition state. Abstaining to ensure safety."
            )

        return response

    elif onnx_session is not None:
        # Fallback to ONNX Session with Temperature & Confidence Thresholding
        tensor_np = x_model[None, None].astype(np.float32)
        outputs = onnx_session.run(None, {input_name: tensor_np})
        logits = outputs[0][0] / max(1e-4, request.temperature)

        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / exp_logits.sum()

        p0, p1 = float(probs[0]), float(probs[1])
        max_p = max(p0, p1)
        predicted_class = int(np.argmax(probs))
        class_map = {0: "Left Hand", 1: "Right Hand"}

        entropy = float(-(p0 * np.log2(p0 + 1e-12) + p1 * np.log2(p1 + 1e-12)))

        if max_p < request.confidence_threshold:
            status = "idle_or_uncertain"
            pred_label = "IDLE / UNCERTAIN"
            out_class_id = -1
            is_abstain = True
        else:
            status = "confident"
            pred_label = class_map[predicted_class]
            out_class_id = predicted_class
            is_abstain = False

        return {
            "status": status,
            "prediction": pred_label,
            "class_id": out_class_id,
            "is_abstain": is_abstain,
            "confidence": round(max_p, 4),
            "probabilities": {
                "Left Hand": round(p0, 4),
                "Right Hand": round(p1, 4)
            },
            "predictive_entropy": round(entropy, 4),
            "signal_quality_score": quality["signal_quality_score"],
            "artifact_detected": False,
            "calibration_trials_adapted": 0
        }
    else:
        raise HTTPException(status_code=500, detail="No inference model (PyTorch or ONNX) available.")


# =============================================================================
# USP FEATURE 1: Explainable Neuro-Decoding ("Glass-box BCI")
# =============================================================================
@app.post("/explain")
def explain(request: ExplainRequest):
    """Prediction + Integrated-Gradients brain map, region breakdown, neuro-plausibility
    trust score, C3/C4 ERD physiology cross-check and a plain-English explanation."""
    if base_model is None:
        raise HTTPException(status_code=500, detail="PyTorch model not loaded.")
    arr = np.array(request.data, dtype=np.float32)
    _validate(arr)
    quality = assess_signal_quality(sqi_view(arr, MODEL_BAND))
    if not quality["is_valid"]:
        return {"status": "artifact_detected_retrying", "artifact_type": quality["artifact_type"],
                "signal_quality_score": quality["signal_quality_score"],
                "explanation": f"No explanation: trial rejected by SQI gate ({quality['artifact_type']})."}
    # EA reference for a single stand-alone trial: use the session aligner state without updating it
    aligner = calibration_state["aligner"]
    if aligner is not None and aligner.n > 0:
        x = arr[MODEL_CH_IDX]
        x = x * 1e6 if np.max(np.abs(x)) < 0.01 else x
        x_model = normalize_epochs((aligner._W @ x)[None].astype(np.float32))[0]
    else:
        x_model = to_model_input(arr, None)
    res = explain_trial(base_model, x_model, raw_epoch=arr, with_topomap=request.include_topomap,
                        steps=max(4, min(request.ig_steps, 128)), channel_names=MODEL_CHANNELS)
    res["status"] = "ok"
    res["signal_quality_score"] = quality["signal_quality_score"]
    return res


# =============================================================================
# USP FEATURE 2: Real-time Asynchronous Streaming BCI + Live Dashboard
# =============================================================================
@lru_cache(maxsize=8)
def _cached_stream(subject: int) -> dict:
    return load_subject_continuous(subject, band=MODEL_BAND)


@app.get("/dashboard")
def dashboard():
    return FileResponse(DASHBOARD_PATH, media_type="text/html")


@app.get("/demo/subjects")
def demo_subjects():
    return {"holdout_subjects": DEMO_HOLDOUT_SUBJECTS,
            "trained_on": model_meta.get("train_subjects"),
            "note": "Hold-out subjects were never seen during training of the deployed checkpoint."}


@app.get("/stream/{subject}")
async def stream(subject: int, speed: float = 1.0, threshold: float = 0.62, smoothing: float = 0.35,
                 explain_every: int = 4, start_s: float = 0.0):
    """Server-Sent Events stream: replays a subject's continuous EEG in real time
    (x `speed`) through the asynchronous decoder."""
    if base_model is None:
        raise HTTPException(status_code=500, detail="PyTorch model not loaded.")
    if not 1 <= subject <= 109:
        raise HTTPException(status_code=400, detail="PhysioNet subjects are 1-109.")
    speed = float(np.clip(speed, 0.25, 8.0))
    stream_data = await asyncio.to_thread(_cached_stream, subject)
    model = copy.deepcopy(base_model)
    dec = StreamingDecoder(model, align=USE_EA, threshold=threshold, smoothing=smoothing,
                           channel_names=MODEL_CHANNELS, band=MODEL_BAND)
    data, labels = stream_data["data"], stream_data["labels"]
    ch_idx = [stream_data["ch_names"].index(c) for c in TRACE_CHANNELS]
    cue_names = {-1: "REST", 0: "LEFT HAND", 1: "RIGHT HAND"}
    start = max(WINDOW, int(start_s * SAMPLING_RATE))

    async def gen():
        for i, end in enumerate(range(start, data.shape[1] + 1, HOP)):
            win = data[:, end - WINDOW:end]
            true_lab = window_label(labels, end)
            res = await asyncio.to_thread(dec.step, win, true_lab)
            x_model = res.pop("x_model")
            current_cue = int(labels[end - 1])
            evt = {
                "t": round(end / SAMPLING_RATE, 2),
                "duration": round(data.shape[1] / SAMPLING_RATE, 1),
                "cue": cue_names[current_cue],
                "window_label": None if true_lab is None else cue_names[true_lab],
                **res,
                "traces": {c: (data[k, end - HOP:end:2] * 1e6).round(2).tolist()
                           for c, k in zip(TRACE_CHANNELS, ch_idx)},
                "stats": dec.summary(),
            }
            if x_model is not None and explain_every > 0 and i % explain_every == 0:
                expl = await asyncio.to_thread(explain_trial, model, x_model, win, True, 16, MODEL_CHANNELS)
                evt["xai"] = {k: expl[k] for k in ("explanation", "trust", "top_electrodes",
                                                   "region_relevance", "topomap_png_base64")}
            yield f"data: {json.dumps(evt)}\n\n"
            await asyncio.sleep(HOP / SAMPLING_RATE / speed)
        yield f"data: {json.dumps({'done': True, 'stats': dec.summary()})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
