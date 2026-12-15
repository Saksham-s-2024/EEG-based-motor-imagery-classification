"""
USP Feature 1: Explainable Neuro-Decoding ("Glass-box BCI").

For every decision the model makes, this module answers *why*:
  1. Integrated Gradients (Sundararajan et al., 2017) attribution of the EEGNet
     decision onto every electrode and every time-point.
  2. Brain-region breakdown (left / right / midline motor cortex vs frontal-ocular,
     temporal and parieto-occipital areas) and a Neuro-Plausibility Trust Score:
     how much of the evidence comes from sensorimotor cortex, relative to chance.
  3. Physiology cross-check: mu/beta Event-Related Desynchronisation (ERD)
     lateralisation over C3/C4 — does the textbook neuroscience agree with the AI?
  4. A scalp topographic map (PNG, base64) and a plain-English explanation that
     a clinician or end-user can read.
"""
import base64
import io

import numpy as np
import torch

from config.config import PHYSIONET_CHANNELS, SAMPLING_RATE
from src.preprocessing import compute_neuro_explainability

CLASS_NAMES = {0: "Left Hand", 1: "Right Hand"}

LEFT_MOTOR = ["FC5", "FC3", "FC1", "C5", "C3", "C1", "CP5", "CP3", "CP1"]
RIGHT_MOTOR = ["FC2", "FC4", "FC6", "C2", "C4", "C6", "CP2", "CP4", "CP6"]
MID_MOTOR = ["FCz", "Cz", "CPz"]


def region_of(ch: str) -> str:
    if ch in LEFT_MOTOR:
        return "left_motor_cortex"
    if ch in RIGHT_MOTOR:
        return "right_motor_cortex"
    if ch in MID_MOTOR:
        return "midline_motor_cortex"
    if ch.startswith(("FT", "TP", "T")):
        return "temporal"
    if ch.startswith(("Fp", "AF", "F")):
        return "frontal_ocular"
    return "parieto_occipital"


REGIONS = [region_of(c) for c in PHYSIONET_CHANNELS]
MOTOR_MASK = np.array([r.endswith("motor_cortex") for r in REGIONS])
MOTOR_CHANCE_SHARE = float(MOTOR_MASK.mean())  # 21 / 64 electrodes


def motor_chance_share(ch_names: list[str]) -> float:
    """Share of the model's input electrodes that lie over sensorimotor cortex (1.0 for a motor-only model)."""
    return float(np.mean([region_of(c).endswith("motor_cortex") for c in ch_names]))


def integrated_gradients(model: torch.nn.Module, x: torch.Tensor, target: int | None = None,
                         steps: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """
    x: normalised input (1, 1, C, T). Returns (attribution (C, T), softmax probs (2,)).
    Baseline = all-zeros signal (the mean of a z-scored epoch = 'no brain activity').
    """
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    if target is None:
        target = int(np.argmax(probs))
    baseline = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device).view(-1, 1, 1, 1)
    path = (baseline + alphas * (x - baseline)).detach().requires_grad_(True)
    out = model(path)[:, target].sum()
    grads = torch.autograd.grad(out, path)[0]
    attr = ((x - baseline) * grads.mean(dim=0, keepdim=True))[0, 0]
    return attr.detach().cpu().numpy(), probs


def channel_relevance(attr: np.ndarray) -> np.ndarray:
    rel = np.abs(attr).sum(axis=-1)
    return rel / (rel.sum() + 1e-12)


def region_breakdown(rel: np.ndarray, ch_names: list[str] = PHYSIONET_CHANNELS) -> dict:
    out = {}
    for r, v in zip([region_of(c) for c in ch_names], rel):
        out[r] = out.get(r, 0.0) + float(v)
    return {k: round(v, 4) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def trust_score(rel: np.ndarray, ch_names: list[str] = PHYSIONET_CHANNELS) -> dict:
    mask = np.array([region_of(c).endswith("motor_cortex") for c in ch_names])
    motor_share = float(rel[mask].sum())
    if mask.all():
        # Motor-only model: every electrode it can read is over sensorimotor cortex, so the
        # evidence is motor-cortex-based by construction (no eye/frontal channels to exploit).
        return {"motor_cortex_share": round(motor_share, 4), "lift_vs_uniform": 1.0,
                "neuro_plausibility_score": 1.0, "trust_level": "HIGH", "by_design": True}
    lift = motor_share / float(mask.mean())
    # map lift (1.0 = uniform, >=2.0 = strongly motor-focused) onto 0..1
    score = float(np.clip((lift - 0.8) / 1.2, 0.0, 1.0))
    if score >= 0.6:
        level = "HIGH"
    elif score >= 0.3:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {"motor_cortex_share": round(motor_share, 4), "lift_vs_uniform": round(lift, 3),
            "neuro_plausibility_score": round(score, 3), "trust_level": level, "by_design": False}


def render_topomap(rel: np.ndarray, title: str = "", ch_names: list[str] = PHYSIONET_CHANNELS) -> str:
    """Scalp map of electrode relevance, returned as base64 PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    info = mne.create_info(list(ch_names), SAMPLING_RATE, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("slate", ["#eae0d2", "#d7c9ae", "#a68763", "#2d2d2d"])
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=110, facecolor="#eae0d2")
    mne.viz.plot_topomap(rel, info, axes=ax, show=False, cmap=cmap, contours=4, sensors=True)
    if title:
        ax.set_title(title.upper(), fontsize=8, family="monospace", color="#2d2d2d")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#eae0d2")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def explain_trial(model: torch.nn.Module, x_norm: np.ndarray, raw_epoch: np.ndarray | None = None,
                  with_topomap: bool = True, steps: int = 32, channel_names: list[str] | None = None) -> dict:
    """
    x_norm: model-ready epoch (C, T) (normalised / aligned exactly like training).
    raw_epoch: the un-normalised epoch used for the physiological ERD check; it must be in the
               64-channel PhysioNet order (C3 = index 8, C4 = index 12) or in the model's channel order.
    channel_names: names of the model's C input channels (default: the 64 PhysioNet channels).
    """
    ch_names = list(channel_names) if channel_names is not None else list(PHYSIONET_CHANNELS)
    if len(ch_names) != x_norm.shape[0]:
        raise ValueError(f"{len(ch_names)} channel names for an input with {x_norm.shape[0]} channels")
    ch_regions = [region_of(c) for c in ch_names]
    xt = torch.tensor(x_norm, dtype=torch.float32)[None, None]
    attr, probs = integrated_gradients(model, xt, steps=steps)
    pred = int(np.argmax(probs))
    rel = channel_relevance(attr)
    order = np.argsort(rel)[::-1]
    top = [{"channel": ch_names[i], "region": ch_regions[i], "relevance": round(float(rel[i]), 4)}
           for i in order[:5]]
    time_profile = np.abs(attr).sum(axis=0)
    bins = time_profile.reshape(12, -1).sum(axis=1)
    bins = bins / (bins.sum() + 1e-12)
    peak_bin = int(np.argmax(bins))
    trust = trust_score(rel, ch_names)
    regions = region_breakdown(rel, ch_names)

    erd_src = raw_epoch if raw_epoch is not None else x_norm
    erd_names = PHYSIONET_CHANNELS if np.squeeze(erd_src).shape[0] == len(PHYSIONET_CHANNELS) else ch_names
    erd = (compute_neuro_explainability(erd_src, c3_idx=erd_names.index("C3"), c4_idx=erd_names.index("C4"))
           if "C3" in erd_names and "C4" in erd_names else {})
    lat = 0.6 * erd.get("mu_erd_laterality_log_c3_c4", 0.0) + 0.4 * erd.get("beta_erd_laterality_log_c3_c4", 0.0)
    physio_class = None if abs(lat) < 0.08 else (0 if lat > 0 else 1)
    agrees = None if physio_class is None else bool(physio_class == pred)

    name = CLASS_NAMES[pred]
    contra = "right" if pred == 0 else "left"
    motor_sentence = (
        "The model reads only the 21 sensorimotor electrodes (FC/C/CP), so all of its evidence comes from "
        "motor cortex by design." if trust.get("by_design") else
        f"{trust['motor_cortex_share'] * 100:.0f}% of the evidence came from sensorimotor cortex "
        f"({trust['lift_vs_uniform']:.1f}x what a random electrode set would give) → trust {trust['trust_level']}.")
    sentences = [
        f"Predicted {name.upper()} with {probs[pred] * 100:.0f}% confidence.",
        motor_sentence,
        "Most influential electrodes: " + ", ".join(t["channel"] for t in top[:3]) + ".",
        f"Evidence peaked {peak_bin * 0.25:.2f}-{(peak_bin + 1) * 0.25:.2f} s after the cue.",
    ]
    if agrees is True:
        sentences.append(f"Physiology agrees: mu/beta power dropped over the {contra} motor cortex "
                         f"(contralateral ERD), the classic signature of {name.lower()} imagery.")
    elif agrees is False:
        sentences.append("Physiology disagrees: C3/C4 ERD lateralisation points the other way — "
                         "treat this decision with caution.")
    else:
        sentences.append("C3/C4 ERD is bilateral (no clear lateralisation) for this trial.")
    if regions.get("frontal_ocular", 0) > 0.35:
        sentences.append("Warning: frontal/ocular electrodes carry a large share of the evidence "
                         "(possible eye-movement contamination).")

    result = {
        "prediction": name,
        "class_id": pred,
        "probabilities": {"Left Hand": round(float(probs[0]), 4), "Right Hand": round(float(probs[1]), 4)},
        "trust": trust,
        "region_relevance": regions,
        "top_electrodes": top,
        "temporal_relevance_250ms_bins": [round(float(b), 4) for b in bins],
        "erd_physiology": {**erd, "physiology_predicts": None if physio_class is None else CLASS_NAMES[physio_class],
                           "agrees_with_model": agrees},
        "channel_relevance": {c: round(float(v), 4) for c, v in zip(ch_names, rel)},
        "explanation": " ".join(sentences),
    }
    if with_topomap:
        result["topomap_png_base64"] = render_topomap(rel, f"Evidence map → {name}", ch_names)
    return result
