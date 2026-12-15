"""
Train the deployable EEGNet-SE checkpoint, export ONNX, and evaluate the two USP features
on hold-out subjects that the model has never seen.

    python -m src.train_deploy --train 1-25 --holdout 26-30 --epochs 40 --align

Outputs
  eegnet_checkpoint.pth / eegnet_checkpoint.json / eegnet.onnx
  results/deploy_report.md, results/xai_group_brain_maps.png, results/streaming_session_metrics.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from config.config import PHYSIONET_CHANNELS, SAMPLING_RATE
from src.benchmark import (RESULTS_DIR, compute_metrics, get_device, load_subject_epochs, parse_subjects,
                           predict_eegnet, prep_for_net, train_eegnet, wolpaw_itr)
from src.explainability import (CLASS_NAMES, MOTOR_CHANCE_SHARE, channel_relevance, explain_trial,
                                integrated_gradients, region_breakdown, trust_score)
from src.streaming import HOP, simulate_session

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(BASE_DIR, "eegnet_checkpoint.pth")
META = os.path.join(BASE_DIR, "eegnet_checkpoint.json")


def xai_group_analysis(model, holdout_data: dict, align: bool) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    rel_by_class = {0: [], 1: []}
    rows = []
    model_cpu = model.to("cpu")
    for s, (X, y) in holdout_data.items():
        Xn = prep_for_net(X, align)
        for i in range(len(y)):
            expl = explain_trial(model_cpu, Xn[i], raw_epoch=X[i], with_topomap=False, steps=16)
            rel = np.array([expl["channel_relevance"][c] for c in PHYSIONET_CHANNELS])
            rel_by_class[int(y[i])].append(rel)
            rows.append({"subject": s, "true": int(y[i]), "pred": expl["class_id"],
                         "motor_share": expl["trust"]["motor_cortex_share"],
                         "trust": expl["trust"]["neuro_plausibility_score"],
                         "trust_level": expl["trust"]["trust_level"],
                         "physio_agrees": expl["erd_physiology"]["agrees_with_model"],
                         **{f"region_{k}": v for k, v in expl["region_relevance"].items()}})
    df = pd.DataFrame(rows)
    df["correct"] = df.true == df.pred

    info = mne.create_info(PHYSIONET_CHANNELS, SAMPLING_RATE, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    for ax, c in zip(axes[:2], (0, 1)):
        mean_rel = np.mean(rel_by_class[c], axis=0)
        mne.viz.plot_topomap(mean_rel, info, axes=ax, show=False, cmap="magma", contours=4)
        ax.set_title(f"Evidence map: {CLASS_NAMES[c]} trials\n(mean IG relevance, unseen subjects)", fontsize=10)
    region_cols = [c for c in df.columns if c.startswith("region_")]
    means = df[region_cols].mean().sort_values(ascending=True)
    n_ch = {r: 0 for r in region_cols}
    from src.explainability import REGIONS
    for r in REGIONS:
        n_ch["region_" + r] += 1
    axes[2].barh([m.replace("region_", "").replace("_", " ") for m in means.index], means.values * 100,
                 color="#4C72B0", label="share of evidence")
    axes[2].scatter([n_ch[m] / 64 * 100 for m in means.index], range(len(means)), color="crimson",
                    marker="|", s=300, label="share of electrodes (chance)")
    axes[2].set_xlabel("% of decision evidence")
    axes[2].set_title("Where does the AI look? (region breakdown)", fontsize=10)
    axes[2].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "xai_group_brain_maps.png"), dpi=150)
    plt.close()

    agree = df.physio_agrees.dropna()
    trust_acc = df.groupby("trust_level")["correct"].agg(["mean", "count"]).to_dict(orient="index")
    return {
        "n_trials": len(df),
        "mean_motor_share": float(df.motor_share.mean()),
        "motor_chance_share": MOTOR_CHANCE_SHARE,
        "motor_lift": float(df.motor_share.mean() / MOTOR_CHANCE_SHARE),
        "physiology_agreement_rate": float(agree.mean()) if len(agree) else None,
        "physiology_lateralised_trials": int(len(agree)),
        "accuracy_by_trust_level": trust_acc,
        "region_means": {k.replace("region_", ""): float(v) for k, v in df[region_cols].mean().items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="1-25")
    ap.add_argument("--holdout", default="26-30")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--align", action="store_true", help="Euclidean alignment per subject")
    ap.add_argument("--threshold", type=float, default=0.62)
    args = ap.parse_args()
    train_subs, hold_subs = parse_subjects(args.train), parse_subjects(args.holdout)
    device = get_device()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    data = {s: load_subject_epochs(s) for s in train_subs + hold_subs}
    Xtr = np.concatenate([prep_for_net(data[s][0], args.align) for s in train_subs])
    ytr = np.concatenate([data[s][1] for s in train_subs])
    print(f"Training EEGNet-SE on {len(train_subs)} subjects ({len(ytr)} trials), align={args.align}", flush=True)
    model = train_eegnet(Xtr, ytr, args.epochs, device).to("cpu").eval()
    torch.save(model.state_dict(), CKPT)
    meta = {"architecture": "EEGNet-SE (F1=8, D=2, F2=16, SE attention)", "channels": 64, "samples": 480,
            "sfreq": SAMPLING_RATE, "band_hz": [8, 30], "euclidean_alignment": bool(args.align),
            "normalization": "per-epoch z-score", "train_subjects": train_subs, "holdout_subjects": hold_subs,
            "epochs": args.epochs, "trained_at": time.strftime("%Y-%m-%d %H:%M")}
    with open(META, "w") as f:
        json.dump(meta, f, indent=2)
    from src.export_onnx import export_to_onnx
    export_to_onnx()

    # ---- 1. Trial-level hold-out metrics -----------------------------------
    trial_rows = []
    for s in hold_subs:
        X, y = data[s]
        p = predict_eegnet(model, prep_for_net(X, args.align), "cpu")
        trial_rows.append({"subject": s, **compute_metrics(y, (p >= 0.5).astype(int), p)})
    trial_df = pd.DataFrame(trial_rows)
    yall = np.concatenate([data[s][1] for s in hold_subs])
    pall = np.concatenate([predict_eegnet(model, prep_for_net(data[s][0], args.align), "cpu") for s in hold_subs])
    pooled = compute_metrics(yall, (pall >= 0.5).astype(int), pall)

    # ---- 2. Streaming (asynchronous) BCI simulation -------------------------
    stream_rows = [simulate_session(model, s, align=args.align, threshold=args.threshold) for s in hold_subs]
    stream_df = pd.DataFrame(stream_rows)
    stream_df.to_csv(os.path.join(RESULTS_DIR, "streaming_session_metrics.csv"), index=False)

    # ---- 3. Explainability group analysis ------------------------------------
    xai = xai_group_analysis(model, {s: data[s] for s in hold_subs}, args.align)

    # ---- Report ---------------------------------------------------------------
    L = ["# Deployed model + USP feature evaluation", "",
         f"- Checkpoint: EEGNet-SE trained on S{train_subs[0]:03d}–S{train_subs[-1]:03d} ({len(ytr)} trials), "
         f"{args.epochs} epochs, Euclidean alignment = {args.align}",
         f"- Hold-out (never seen): {', '.join(f'S{s:03d}' for s in hold_subs)}", "",
         "## Trial-level hold-out metrics", "",
         "| Subject | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa |", "|---|---|---|---|---|---|---|"]
    for _, r in trial_df.iterrows():
        L.append(f"| S{int(r.subject):03d} | {r.accuracy*100:.1f}% | {r.precision*100:.1f}% | {r.recall*100:.1f}% | "
                 f"{r.f1*100:.1f}% | {r.roc_auc*100:.1f}% | {r.kappa:.3f} |")
    L.append(f"| **Pooled** | **{pooled['accuracy']*100:.1f}%** | **{pooled['precision']*100:.1f}%** | "
             f"**{pooled['recall']*100:.1f}%** | **{pooled['f1']*100:.1f}%** | **{pooled['roc_auc']*100:.1f}%** | "
             f"**{pooled['kappa']:.3f}** |")
    L += ["", f"## USP 2 – Real-time asynchronous streaming (0.5 s hop, evidence threshold {args.threshold})", "",
          "| Subject | Recording | Command accuracy | Cue coverage | False activations in rest | Artifact windows blocked | Cursor hits L/R |",
          "|---|---|---|---|---|---|---|"]
    for _, r in stream_df.iterrows():
        fmt = lambda v: "n/a" if v is None or v != v else f"{v*100:.1f}%"
        L.append(f"| S{int(r.subject):03d} | {r.duration_s:.0f} s | {fmt(r.command_accuracy)} | {fmt(r.cue_coverage)} | "
                 f"{fmt(r.rest_false_activation_rate)} | {int(r.artifacts)}/{int(r.windows)} | "
                 f"{int(r.hits_left)}/{int(r.hits_right)} |")
    tot_cmd = stream_df.cue_commands.sum()
    L += ["", f"Overall command accuracy: **{stream_df.cue_correct.sum() / max(1, tot_cmd) * 100:.1f}%** over "
              f"{int(tot_cmd)} committed decision windows; overall rest false-activation rate "
              f"**{stream_df.rest_false_activations.sum() / max(1, stream_df.rest_windows.sum()) * 100:.1f}%**.", "",
          "## USP 1 – Explainable neuro-decoding (Integrated Gradients on hold-out trials)", "",
          f"- Trials explained: {xai['n_trials']}",
          f"- Share of decision evidence from sensorimotor cortex: **{xai['mean_motor_share']*100:.1f}%** "
          f"(chance = {xai['motor_chance_share']*100:.1f}% → **{xai['motor_lift']:.2f}x** lift)",
          f"- Model agrees with C3/C4 ERD physiology on {xai['physiology_agreement_rate']*100:.1f}% of "
          f"{xai['physiology_lateralised_trials']} clearly lateralised trials" if xai['physiology_agreement_rate'] is not None else "",
          "- Accuracy by trust level: " + ", ".join(f"{k}: {v['mean']*100:.1f}% (n={v['count']})"
                                                   for k, v in xai["accuracy_by_trust_level"].items()),
          "", "Figure: `xai_group_brain_maps.png`.", f"", f"Runtime: {(time.time()-t0)/60:.1f} min"]
    with open(os.path.join(RESULTS_DIR, "deploy_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(RESULTS_DIR, "deploy_report.json"), "w") as f:
        json.dump({"trial_metrics": trial_rows, "pooled": pooled, "streaming": stream_rows, "xai": xai},
                  f, indent=2, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
