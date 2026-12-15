"""
USP Feature 2: Real-time Asynchronous BCI Streaming Engine + Live Neuro-Control Dashboard.

A "self-paced" BCI does not know when the user starts imagining a movement. This
engine decodes a *continuous* EEG stream exactly the way a real headset would feed it:

  continuous EEG ──► sliding 3 s window every 0.5 s
                 ──► SQI artifact gate (reject blinks / saturation / flat lines)
                 ──► online Euclidean Alignment (running covariance, label-free)
                 ──► EEGNet-SE probabilities
                 ──► evidence accumulator (leaky integrator) + hysteresis
                 ──► LEFT / RIGHT / IDLE command ──► cursor velocity

It reports async-BCI metrics that matter for a real product: accuracy of committed
commands, false activations while the user is resting, time-to-decision and ITR.
"""
import numpy as np
import torch
from scipy.linalg import eigh

from config.config import HIGH_CUT, LOW_CUT, PHYSIONET_CHANNELS, SAMPLING_RATE
from src.preprocessing import assess_signal_quality, normalize_epochs, sqi_view

WINDOW = 480          # 3.0 s
HOP = 80              # 0.5 s
TRACE_CHANNELS = ["FC3", "C3", "CP3", "Cz", "FC4", "C4", "CP4"]


def load_subject_continuous(subject: int, band: tuple[float, float] = (LOW_CUT, HIGH_CUT)) -> dict:
    """Continuous, band-passed EEG for a subject plus a per-sample cue label
    (-1 = rest/T0, 0 = left-hand cue/T1, 1 = right-hand cue/T2)."""
    from src.data_loader import load_subject_raw
    from src.preprocessing import preprocess_raw

    raw = preprocess_raw(load_subject_raw(subject), l_freq=band[0], h_freq=band[1])
    data = raw.get_data().astype(np.float32)
    labels = np.full(data.shape[1], -1, dtype=np.int8)
    sf = raw.info["sfreq"]
    for ann in raw.annotations:
        desc = ann["description"]
        if "T1" in desc or "T2" in desc:
            a = int(round(ann["onset"] * sf))
            b = min(data.shape[1], a + int(round(ann["duration"] * sf)))
            labels[a:b] = 0 if "T1" in desc else 1
    return {"data": data, "labels": labels, "ch_names": raw.ch_names, "sfreq": sf}


class OnlineAligner:
    """Running Euclidean Alignment: R_t = mean covariance of all windows seen so far."""

    def __init__(self, n_channels: int, warmup: int = 4):
        self.sum_cov = np.zeros((n_channels, n_channels))
        self.n = 0
        self.warmup = warmup
        self._W = None

    def __call__(self, x_uV: np.ndarray) -> np.ndarray:
        cov = (x_uV @ x_uV.T) / x_uV.shape[1]
        self.sum_cov += cov
        self.n += 1
        if self.n <= self.warmup or self._W is None or self.n % 4 == 0:
            R = self.sum_cov / self.n
            R = R + 1e-6 * np.trace(R) / len(R) * np.eye(len(R))
            w, V = eigh(R)
            self._W = (V * (1.0 / np.sqrt(np.maximum(w, 1e-12)))) @ V.T
        return (self._W @ x_uV).astype(np.float32)


class StreamingDecoder:
    def __init__(self, model: torch.nn.Module, align: bool = True, smoothing: float = 0.35,
                 threshold: float = 0.62, cursor_gain: float = 0.18, n_channels: int = 64,
                 channel_names: list[str] | None = None, band: tuple[float, float] | None = None):
        """Windows arrive with all 64 channels (the SQI gate uses frontal channels too);
        only `channel_names` (default: all 64) are fed to the model."""
        self.model = model
        self.align = align
        self.band = band  # band of the incoming windows; the SQI gate always sees 8-30 Hz
        self.ch_idx = None if channel_names is None else [PHYSIONET_CHANNELS.index(c) for c in channel_names]
        n_model = n_channels if self.ch_idx is None else len(self.ch_idx)
        self.aligner = OnlineAligner(n_model) if align else None
        self.alpha = smoothing
        self.threshold = threshold
        self.gain = cursor_gain
        self.evidence = 0.5
        self.cursor = 0.0
        self.command = "IDLE"
        self.stats = {"windows": 0, "artifacts": 0, "cue_windows": 0, "cue_commands": 0, "cue_correct": 0,
                      "rest_windows": 0, "rest_false_activations": 0, "hits_left": 0, "hits_right": 0,
                      "wrong_target_hits": 0}

    def prepare(self, window_volts: np.ndarray) -> np.ndarray:
        if self.ch_idx is not None:
            window_volts = window_volts[self.ch_idx]
        x = window_volts * 1e6 if np.max(np.abs(window_volts)) < 0.01 else window_volts
        if self.aligner is not None:
            x = self.aligner(x.astype(np.float64))
        return normalize_epochs(x[None])[0]

    @torch.no_grad()
    def step(self, window_volts: np.ndarray, true_label: int | None = None) -> dict:
        """true_label: 0/1 if the window lies inside a cue, -1 if inside rest, None if mixed."""
        self.stats["windows"] += 1
        q = assess_signal_quality(sqi_view(window_volts, self.band))
        out = {"sqi": q["signal_quality_score"], "artifact": None}
        if not q["is_valid"]:
            # Safety: never act on corrupted EEG; let evidence decay to neutral
            self.stats["artifacts"] += 1
            self.evidence = 0.5 + (self.evidence - 0.5) * 0.5
            self.command = "IDLE"
            out.update({"artifact": q["artifact_type"], "p_right": None, "x_model": None})
        else:
            x = self.prepare(window_volts)
            logits = self.model(torch.tensor(x)[None, None])
            p_right = float(torch.softmax(logits, dim=1)[0, 1])
            self.evidence = (1 - self.alpha) * self.evidence + self.alpha * p_right
            if self.evidence >= self.threshold:
                self.command = "RIGHT"
            elif self.evidence <= 1 - self.threshold:
                self.command = "LEFT"
            elif abs(self.evidence - 0.5) < (self.threshold - 0.5) * 0.6:  # hysteresis band
                self.command = "IDLE"
            out.update({"p_right": round(p_right, 4), "x_model": x})

        hit = None
        if self.command != "IDLE":
            self.cursor += self.gain * (self.evidence - 0.5) * 2 / (self.threshold - 0.5) * 0.5
        else:
            self.cursor *= 0.92  # drift back to centre when idle
        if abs(self.cursor) >= 1.0:
            hit = "RIGHT" if self.cursor > 0 else "LEFT"
            self.stats["hits_right" if hit == "RIGHT" else "hits_left"] += 1
            if true_label in (0, 1) and (hit == "RIGHT") != (true_label == 1):
                self.stats["wrong_target_hits"] += 1
            self.cursor = 0.0

        # online scoring against the ground-truth cue (only for metrics / dashboard)
        if true_label in (0, 1):
            self.stats["cue_windows"] += 1
            if self.command != "IDLE":
                self.stats["cue_commands"] += 1
                self.stats["cue_correct"] += int((self.command == "RIGHT") == (true_label == 1))
        elif true_label == -1:
            self.stats["rest_windows"] += 1
            self.stats["rest_false_activations"] += int(self.command != "IDLE")

        out.update({"evidence": round(self.evidence, 4), "command": self.command,
                    "cursor": round(float(np.clip(self.cursor, -1, 1)), 4), "target_hit": hit})
        return out

    def summary(self) -> dict:
        s = self.stats
        acc = s["cue_correct"] / s["cue_commands"] if s["cue_commands"] else float("nan")
        cov = s["cue_commands"] / s["cue_windows"] if s["cue_windows"] else float("nan")
        far = s["rest_false_activations"] / s["rest_windows"] if s["rest_windows"] else float("nan")
        return {**s,
                "command_accuracy": round(acc, 4) if acc == acc else None,
                "cue_coverage": round(cov, 4) if cov == cov else None,
                "rest_false_activation_rate": round(far, 4) if far == far else None}


def window_label(labels: np.ndarray, end: int, purity: float = 0.9) -> int | None:
    seg = labels[end - WINDOW:end]
    for lab in (0, 1, -1):
        if np.mean(seg == lab) >= purity:
            return int(lab)
    return None


def simulate_session(model: torch.nn.Module, subject: int, align: bool = True, threshold: float = 0.62,
                     smoothing: float = 0.35, stream: dict | None = None,
                     channel_names: list[str] | None = None, band: tuple[float, float] = (LOW_CUT, HIGH_CUT)) -> dict:
    """Offline, faster-than-real-time replay of a full recording for evaluation."""
    stream = stream or load_subject_continuous(subject, band=band)
    dec = StreamingDecoder(model, align=align, threshold=threshold, smoothing=smoothing,
                           channel_names=channel_names, band=band)
    data, labels = stream["data"], stream["labels"]
    for end in range(WINDOW, data.shape[1] + 1, HOP):
        dec.step(data[:, end - WINDOW:end], window_label(labels, end))
    res = dec.summary()
    res["subject"] = subject
    res["duration_s"] = round(data.shape[1] / SAMPLING_RATE, 1)
    return res
