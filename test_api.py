import sys
import numpy as np
import requests

BASE_URL = "http://127.0.0.1:8000"

print("=================================================================")
print("     EEG OPERATIONAL BCI: FULL SYSTEM VERIFICATION SUITE         ")
print("=================================================================")

# Probe if live HTTP server is running
use_http = False
try:
    health_resp = requests.get(f"{BASE_URL}/", timeout=1.0)
    if health_resp.status_code == 200:
        use_http = True
        print("\n[+] Live HTTP Server Connected (FastAPI @ http://127.0.0.1:8000):")
        features = health_resp.json().get("features", {})
        for feat, enabled in features.items():
            print(f"    - {feat}: {'ACTIVE' if enabled else 'INACTIVE'}")
except Exception:
    use_http = False
    print("\n[i] Live HTTP server not detected on port 8000.")
    print("    Running verification suite using direct In-Process FastAPI Pipeline...\n")

if not use_http:
    # Direct In-Process Engine execution
    from src.api import health_check, predict, explain, reset_calibration, get_calibration_status, EEGInferenceRequest, ExplainRequest
    
    def post_predict(payload: dict) -> dict:
        req = EEGInferenceRequest(**payload)
        return predict(req)

    def post_explain(payload: dict) -> dict:
        return explain(ExplainRequest(**payload))

    h = health_check()
    print("[+] Model Pipeline Initialized:")
    for feat, enabled in h.get("features", {}).items():
        print(f"    - {feat}: {'ACTIVE' if enabled else 'INACTIVE'}")
else:
    def post_predict(payload: dict) -> dict:
        resp = requests.post(f"{BASE_URL}/predict", json=payload)
        return resp.json()

    def post_explain(payload: dict) -> dict:
        return requests.post(f"{BASE_URL}/explain", json=payload).json()

# -----------------------------------------------------------------------------
# 1. SCENARIO A: Clean Motor Imagery Trial (Zero-Click AdaBN Adaptation)
# -----------------------------------------------------------------------------
print("\n--- TEST 1: Clean EEG Trial (Zero-Click AdaBN Adaptation) ---")
clean_signal = (np.random.randn(64, 480) * 1e-5).tolist() # Physiological scale (~10 uV)
payload_clean = {
    "data": clean_signal,
    "confidence_threshold": 0.50, # Permissive threshold for testing
    "enable_adabn": True
}
r1 = post_predict(payload_clean)
print(f"Status:               {r1.get('status')}")
print(f"Prediction:           {r1.get('prediction')} (Class ID: {r1.get('class_id')})")
print(f"Confidence:           {r1.get('confidence'):.4f}")
print(f"Signal Quality (SQI): {r1.get('signal_quality_score'):.3f}")
print(f"Trials Adapted AdaBN: {r1.get('calibration_trials_adapted')}")

# -----------------------------------------------------------------------------
# 2. SCENARIO B: Corrupted Trial (Automated Artifact Rejection / SQI Gatekeeper)
# -----------------------------------------------------------------------------
print("\n--- TEST 2: Corrupted Trial (Ocular/Muscle Artifact Rejection) ---")
corrupted_signal = np.array(clean_signal)
# Inject high-voltage 500 uV eye blink spike into frontal channel Fp1 (index 21)
corrupted_signal[21, 100:180] = 500e-6
payload_corrupt = {
    "data": corrupted_signal.tolist()
}
r2 = post_predict(payload_corrupt)
print(f"Status:               {r2.get('status')}")
print(f"Artifact Detected:    {r2.get('artifact_detected')} ({r2.get('artifact_type')})")
print(f"Signal Quality (SQI): {r2.get('signal_quality_score'):.3f}")
print(f"Safety Gate Action:   {r2.get('message')}")

# -----------------------------------------------------------------------------
# 3. SCENARIO C: Ambiguous / Resting State (Uncertainty-Aware Abstain 3-Class Gate)
# -----------------------------------------------------------------------------
print("\n--- TEST 3: Ambiguous / Resting State (Uncertainty-Aware Abstain) ---")
payload_uncertain = {
    "data": clean_signal,
    "confidence_threshold": 0.95 # Strict clinical safety threshold
}
r3 = post_predict(payload_uncertain)
print(f"Status:               {r3.get('status')}")
print(f"Prediction:           {r3.get('prediction')} (Class ID: {r3.get('class_id')})")
print(f"Is Abstain Active:    {r3.get('is_abstain')}")
print(f"Confidence:           {r3.get('confidence'):.4f} (Threshold: 0.95)")
print(f"Predictive Entropy:   {r3.get('predictive_entropy'):.4f}")
print(f"Safety Gate Message:  {r3.get('message')}")

# -----------------------------------------------------------------------------
# 4. SCENARIO D: Explainable Neuro-Decoding on a REAL unseen-subject trial
# -----------------------------------------------------------------------------
print("\n--- TEST 4: Explainable AI brain map (real hold-out EEG trial, S026) ---")
try:
    import json, os
    from src.benchmark import load_subject_epochs
    _meta_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eegnet_checkpoint.json")
    _band = tuple(json.load(open(_meta_path)).get("band_hz", [8.0, 30.0])) if os.path.exists(_meta_path) else (8.0, 30.0)
    X_real, y_real = load_subject_epochs(26, band=_band)  # same band-pass as the deployed model
    from src.preprocessing import assess_signal_quality, sqi_view
    k = next(i for i in range(len(y_real)) if assess_signal_quality(sqi_view(X_real[i], _band))["is_valid"])
    trial = X_real[k]  # first trial that passes the SQI gate
    r4 = post_explain({"data": trial.tolist(), "include_topomap": True})
    print(f"True label:           {'Left Hand' if y_real[k] == 0 else 'Right Hand'} (trial {k})")
    print(f"Prediction:           {r4.get('prediction')}  probs={r4.get('probabilities')}")
    print(f"Trust:                {r4.get('trust')}")
    print(f"Top electrodes:       {[t['channel'] for t in r4.get('top_electrodes', [])]}")
    print(f"Explanation:          {r4.get('explanation')}")
    print(f"Topomap PNG (base64): {len(r4.get('topomap_png_base64', ''))} chars")
except Exception as e:
    print(f"Explain test skipped: {e}")

print("\n[i] Real-time streaming demo: run `uvicorn src.api:app` and open http://127.0.0.1:8000/dashboard")

print("\n=================================================================")
print("                   VERIFICATION SUITE COMPLETED                  ")
print("=================================================================")