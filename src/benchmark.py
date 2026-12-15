"""
Full evaluation benchmark for the EEG Motor Imagery (Left vs Right hand) pipeline.

Protocols
---------
A. Within-subject (subject-dependent): stratified 5-fold CV inside each subject.
   Models: CSP+LDA, FBCSP+EA (Filter-Bank CSP + Euclidean Alignment + shrinkage LDA).
B. Cross-subject (subject-independent, calibration-free): 5-fold GroupKFold over
   subjects, so every test subject is completely unseen during training.
   Models: CSP+LDA, FBCSP+EA, EEGNet-SE, EEGNet-SE+EA, EEGNet-SE+EA+AdaBN.

Metrics (per test subject, then mean +/- std across subjects, plus pooled):
   accuracy, precision (macro), recall (macro), F1 (macro), ROC-AUC, Cohen's kappa,
   Wolpaw ITR (bits/min), and the number of subjects significantly above chance
   (one-sided binomial test, p < 0.05).

Usage:
   python -m src.benchmark --subjects 1-30 --epochs 30
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold

import mne

from config.config import (ALL_SUBJECTS, HIGH_CUT, LOW_CUT, MOTOR_EXECUTION_RUNS, MOTOR_IMAGERY_RUNS,
                           NET_CHANNELS, NET_HIGH_CUT, NET_LOW_CUT, PHYSIONET_CHANNELS)
from src.data_loader import load_subject_raw
from src.models.classical import FilterBankCSPEnsemble, build_csp_lda_pipeline
from src.models.eegnet import EEGNet
from src.preprocessing import euclidean_align, extract_epochs, normalize_epochs, preprocess_raw

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")
TRIAL_SECONDS = 3.0  # decision window length used for ITR
SEED = 42


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def parse_subjects(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load_subject_epochs(sub: int, runs: list[int] = MOTOR_IMAGERY_RUNS,
                        band: tuple[float, float] = (LOW_CUT, HIGH_CUT)) -> tuple[np.ndarray, np.ndarray]:
    """0-3 s epochs (all 64 channels) for one subject, run-set and band-pass; cached as .npz."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if list(runs) == list(MOTOR_IMAGERY_RUNS) and tuple(band) == (LOW_CUT, HIGH_CUT):
        name = f"S{sub:03d}.npz"  # original cache name
    else:
        tag = "mi" if list(runs) == list(MOTOR_IMAGERY_RUNS) else "me" if list(runs) == list(MOTOR_EXECUTION_RUNS) \
            else "r" + "-".join(map(str, runs))
        name = f"S{sub:03d}_{tag}_{band[0]:g}-{band[1]:g}Hz.npz"
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"]
    raw = preprocess_raw(load_subject_raw(sub, runs=runs), l_freq=band[0], h_freq=band[1])
    _, X, y = extract_epochs(raw)
    X = X.astype(np.float32)
    np.savez_compressed(path, X=X, y=y)
    return X, y


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def wolpaw_itr(acc: float, n_classes: int = 2, seconds: float = TRIAL_SECONDS) -> float:
    p = float(np.clip(acc, 1e-9, 1 - 1e-9))
    if p <= 1.0 / n_classes:
        return 0.0
    bits = np.log2(n_classes) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n_classes - 1))
    return float(bits * 60.0 / seconds)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    n_correct = int(np.sum(np.asarray(y_true) == np.asarray(y_pred)))
    p_val = binomtest(n_correct, len(y_true), 0.5, alternative="greater").pvalue
    return {
        "accuracy": acc,
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": auc,
        "kappa": cohen_kappa_score(y_true, y_pred),
        "itr_bits_min": wolpaw_itr(acc),
        "p_value": p_val,
        "above_chance": bool(p_val < 0.05),
        "n_trials": len(y_true),
    }


# -----------------------------------------------------------------------------
# EEGNet helpers (in-memory, no DataLoader overhead)
# -----------------------------------------------------------------------------
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS is deliberately skipped: on Apple Silicon the grouped/depthwise convs of
    # EEGNet do not train correctly under MPS (chance-level train accuracy), CPU does.
    return torch.device("cpu")


def prep_for_net(X: np.ndarray, align: bool) -> np.ndarray:
    Xp = euclidean_align(X) if align else X
    return normalize_epochs(Xp)


NET_CH_IDX = [PHYSIONET_CHANNELS.index(c) for c in NET_CHANNELS]
IMPROVED_NET = "EEGNet-SE+EA (improved)"


def load_improved_net_data(sub: int, with_execution: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Inputs for the improved EEGNet: 21 sensorimotor channels, 4-40 Hz, per-subject EA.
    Each run-set (imagery / execution) is aligned separately. Returns lists of (X, y) blocks."""
    Xs, ys = [], []
    for runs in ([MOTOR_IMAGERY_RUNS, MOTOR_EXECUTION_RUNS] if with_execution else [MOTOR_IMAGERY_RUNS]):
        X, y = load_subject_epochs(sub, runs=runs, band=(NET_LOW_CUT, NET_HIGH_CUT))
        Xs.append(prep_for_net(X[:, NET_CH_IDX], align=True))
        ys.append(y)
    return Xs, ys


def train_eegnet(X: np.ndarray, y: np.ndarray, epochs: int, device, seed: int = SEED,
                 batch_size: int = 32, lr: float = 1e-3) -> EEGNet:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EEGNet(channels=X.shape[1], samples=X.shape[2], num_classes=2).to(device)
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.long)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:
                continue
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            # light augmentation: random time shift + amplitude scaling
            shift = int(np.random.randint(-16, 17))
            xb = torch.roll(xb, shifts=shift, dims=-1) * (1.0 + 0.1 * torch.randn(len(idx), 1, 1, 1, device=device))
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


@torch.no_grad()
def predict_eegnet(model: EEGNet, X: np.ndarray, device) -> np.ndarray:
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    probs = []
    for i in range(0, len(Xt), 64):
        probs.append(torch.softmax(model(Xt[i:i + 64].to(device)), dim=1).cpu().numpy())
    return np.concatenate(probs)[:, 1]


def adabn_copy(model: EEGNet, X: np.ndarray, device) -> EEGNet:
    """Unsupervised AdaBN: re-estimate BatchNorm stats on the unlabeled test subject."""
    m = EEGNet(channels=X.shape[1], samples=X.shape[2], num_classes=2).to(device)
    m.load_state_dict(model.state_dict())
    m.eval()
    for bn in [m.batchnorm1, m.batchnorm2, m.batchnorm3]:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average
        bn.train()
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        m(Xt)
    m.eval()
    return m


# -----------------------------------------------------------------------------
# Protocols
# -----------------------------------------------------------------------------
def within_subject(data: dict, n_folds: int = 5) -> list[dict]:
    rows = []
    for sub, (X, y) in data.items():
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
        preds = {"CSP+LDA": np.zeros(len(y)), "FBCSP+EA": np.zeros(len(y))}
        probs = {k: np.zeros(len(y)) for k in preds}
        for tr, te in skf.split(X, y):
            csp = build_csp_lda_pipeline()
            csp.fit(X[tr], y[tr])
            preds["CSP+LDA"][te] = csp.predict(X[te])
            probs["CSP+LDA"][te] = csp.predict_proba(X[te])[:, 1]
            fb = FilterBankCSPEnsemble()
            fb.fit(X[tr], y[tr])
            preds["FBCSP+EA"][te] = fb.predict(X[te])
            probs["FBCSP+EA"][te] = fb.predict_proba(X[te])[:, 1]
        for name in preds:
            m = compute_metrics(y, preds[name].astype(int), probs[name])
            rows.append({"protocol": "within_subject", "model": name, "subject": sub, **m})
        print(f"  [within] S{sub:03d}  CSP+LDA={rows[-2]['accuracy']*100:5.1f}%  "
              f"FBCSP+EA={rows[-1]['accuracy']*100:5.1f}%", flush=True)
    return rows


def cross_subject(data: dict, epochs: int, device, n_folds: int = 5, improved: bool = True,
                  extra_subjects: list[int] | None = None, with_execution: bool = True) -> tuple[list[dict], dict]:
    """improved=True adds the improved EEGNet. Its training set per fold = the training-fold subjects
    plus `extra_subjects` (never test subjects), with imagery + optional execution runs."""
    subs = np.array(list(data.keys()))
    rows = []
    store = {}  # pooled predictions for plots
    gkf = GroupKFold(n_splits=min(n_folds, len(subs)))
    # Pre-compute network inputs (per-subject EA is unsupervised and label-free)
    net_raw = {s: prep_for_net(data[s][0], align=False) for s in subs}
    net_ea = {s: prep_for_net(data[s][0], align=True) for s in subs}
    extra_subjects = [s for s in (extra_subjects or []) if s not in set(subs.tolist())]
    imp = {}
    if improved:
        for s in list(subs) + extra_subjects:
            imp[int(s)] = load_improved_net_data(int(s), with_execution)

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(subs, groups=subs)):
        tr_subs, te_subs = subs[tr_idx], subs[te_idx]
        t0 = time.time()
        Xtr = np.concatenate([data[s][0] for s in tr_subs])
        ytr = np.concatenate([data[s][1] for s in tr_subs])

        csp = build_csp_lda_pipeline().fit(Xtr, ytr)
        # FBCSP+EA: align each training subject separately, then fit on sub-bands
        fb = FilterBankCSPEnsemble()
        band_lists = [fb._prepare_subbands(data[s][0], apply_ea=True) for s in tr_subs]
        fb.fit_from_subbands([np.concatenate([bl[b] for bl in band_lists]) for b in range(len(fb.bands))], ytr)

        net_plain = train_eegnet(np.concatenate([net_raw[s] for s in tr_subs]), ytr, epochs, device)
        net_align = train_eegnet(np.concatenate([net_ea[s] for s in tr_subs]), ytr, epochs, device)
        net_imp = None
        if improved:
            tr_imp = [int(s) for s in tr_subs] + extra_subjects
            net_imp = train_eegnet(np.concatenate([x for s in tr_imp for x in imp[s][0]]),
                                   np.concatenate([y for s in tr_imp for y in imp[s][1]]), epochs, device)

        for s in te_subs:
            X, y = data[s]
            out = {}
            out["CSP+LDA"] = csp.predict_proba(X)[:, 1]
            out["FBCSP+EA"] = fb.predict_proba(X, apply_ea=True)[:, 1]
            out["EEGNet-SE"] = predict_eegnet(net_plain, net_raw[s], device)
            out["EEGNet-SE+EA"] = predict_eegnet(net_align, net_ea[s], device)
            out["EEGNet-SE+EA+AdaBN"] = predict_eegnet(adabn_copy(net_align, net_ea[s], device), net_ea[s], device)
            if net_imp is not None:  # test on imagery runs only, all trials kept
                y_imp = imp[int(s)][1][0]
                assert np.array_equal(y_imp, y), "label mismatch between 8-30 Hz and 4-40 Hz epochs"
                out[IMPROVED_NET] = predict_eegnet(net_imp, imp[int(s)][0][0], device)
            for name, p in out.items():
                pred = (p >= 0.5).astype(int)
                rows.append({"protocol": "cross_subject", "model": name, "subject": int(s),
                             **compute_metrics(y, pred, p)})
                store.setdefault(name, {"y": [], "p": []})
                store[name]["y"].append(y)
                store[name]["p"].append(p)
        print(f"  [cross] fold {fold + 1}: test subjects {list(map(int, te_subs))} done in "
              f"{time.time() - t0:.0f}s", flush=True)

    for name in store:
        store[name] = {k: np.concatenate(v) for k, v in store[name].items()}
    return rows, store


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "kappa", "itr_bits_min"]


def summarise(df: pd.DataFrame, pooled: dict) -> pd.DataFrame:
    out = []
    for (proto, model), g in df.groupby(["protocol", "model"], sort=False):
        row = {"protocol": proto, "model": model, "n_subjects": len(g),
               "subjects_above_chance": int(g["above_chance"].sum())}
        for c in METRIC_COLS:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_std"] = g[c].std()
        row["best_subject_acc"] = g["accuracy"].max()
        if proto == "cross_subject" and model in pooled:
            yp, pp = pooled[model]["y"], pooled[model]["p"]
            pm = compute_metrics(yp, (pp >= 0.5).astype(int), pp)
            row["pooled_accuracy"] = pm["accuracy"]
            row["pooled_f1"] = pm["f1"]
        out.append(row)
    return pd.DataFrame(out)


def abstain_curve(y, p, thresholds=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)):
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    rows = []
    for th in thresholds:
        mask = conf >= th
        acc = float(np.mean(pred[mask] == y[mask])) if mask.any() else float("nan")
        rows.append({"threshold": th, "coverage": float(mask.mean()), "accuracy_on_accepted": acc})
    return rows


def make_plots(df: pd.DataFrame, pooled: dict, best_net: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    # 1. Model comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, proto in zip(axes, ["within_subject", "cross_subject"]):
        g = df[df.protocol == proto]
        if g.empty:
            continue
        melted = g.melt(id_vars=["model"], value_vars=["accuracy", "precision", "f1"],
                        var_name="metric", value_name="score")
        sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax, errorbar="sd", capsize=0.1)
        ax.axhline(0.5, ls="--", c="grey", lw=1)
        ax.set_title(proto.replace("_", "-").title() + " (mean ± SD over subjects)")
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # 2. Per-subject accuracy (cross-subject best net vs FBCSP within-subject)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    a = df[(df.protocol == "cross_subject") & (df.model == best_net)].set_index("subject")["accuracy"]
    b = df[(df.protocol == "within_subject") & (df.model == "FBCSP+EA")].set_index("subject")["accuracy"]
    subs = sorted(set(a.index) | set(b.index))
    x = np.arange(len(subs))
    ax.bar(x - 0.2, [a.get(s, np.nan) for s in subs], 0.4, label=f"{best_net} (cross-subject, zero calibration)")
    ax.bar(x + 0.2, [b.get(s, np.nan) for s in subs], 0.4, label="FBCSP+EA (within-subject, calibrated)")
    ax.axhline(0.5, ls="--", c="grey", lw=1, label="chance")
    ax.set_xticks(x, [f"S{s:03d}" for s in subs], rotation=60)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.2, 1.0)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Per-subject accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "per_subject_accuracy.png"), dpi=150)
    plt.close()

    # 3. Confusion matrix (pooled) for best net + abstain curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    y, p = pooled[best_net]["y"], pooled[best_net]["p"]
    cm = confusion_matrix(y, (p >= 0.5).astype(int), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=axes[0],
                xticklabels=["Left", "Right"], yticklabels=["Left", "Right"])
    axes[0].set_title(f"{best_net}: pooled confusion (cross-subject)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    curve = pd.DataFrame(abstain_curve(y, p))
    axes[1].plot(curve.coverage * 100, curve.accuracy_on_accepted * 100, "o-")
    for _, r in curve.iterrows():
        axes[1].annotate(f"τ={r.threshold:.2f}", (r.coverage * 100, r.accuracy_on_accepted * 100),
                         textcoords="offset points", xytext=(4, 4), fontsize=8)
    axes[1].set_xlabel("Coverage: % of trials the BCI acts on")
    axes[1].set_ylabel("Accuracy on accepted trials (%)")
    axes[1].set_title("Uncertainty-aware abstain: safety vs coverage")
    axes[1].invert_xaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_and_abstain.png"), dpi=150)
    plt.close()


def write_markdown(summary: pd.DataFrame, curve: list[dict], args, elapsed: float, best_net: str):
    pct = lambda m, s: f"{m * 100:.1f} ± {s * 100:.1f}"
    lines = [
        "# EEG Motor Imagery – Evaluation Report",
        "",
        f"- Dataset: PhysioNet EEG Motor Movement/Imagery (eegmmidb), imagined left vs right hand (runs 4, 8, 12)",
        f"- Subjects: {len(args.subject_list)} (S{min(args.subject_list):03d}–S{max(args.subject_list):03d}), "
        f"64 channels, 160 Hz, 3 s epochs, 8–30 Hz band-pass",
        (f"- {IMPROVED_NET}: 21 sensorimotor channels, 4–40 Hz, per-subject EA; each fold is trained on the "
         f"training-fold subjects + {len(args.extra_list)} extra PhysioNet subjects (never test subjects), "
         f"imagery{' + executed-movement' if args.exec_runs else ''} runs; tested on imagery runs only"
         if args.improved else ""),
        f"- EEGNet training: {args.epochs} epochs, AdamW, cosine LR, label smoothing 0.1, seed {SEED}",
        f"- Runtime: {elapsed / 60:.1f} min",
        "",
        "Values are mean ± SD across subjects (%). Precision/recall/F1 are macro-averaged over both classes.",
        "ITR uses the Wolpaw formula with a 3 s decision window. 'Above chance' = one-sided binomial test p < 0.05.",
        "",
    ]
    for proto, title in [("within_subject", "Within-subject (5-fold CV, needs per-user calibration data)"),
                         ("cross_subject", "Cross-subject (unseen users, zero calibration, 5-fold GroupKFold)")]:
        g = summary[summary.protocol == proto]
        if g.empty:
            continue
        lines += [f"## {title}", "",
                  "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Kappa | ITR (bits/min) | Above chance |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append(
                f"| {r.model} | {pct(r.accuracy_mean, r.accuracy_std)} | {pct(r.precision_mean, r.precision_std)} | "
                f"{pct(r.recall_mean, r.recall_std)} | {pct(r.f1_mean, r.f1_std)} | "
                f"{pct(r.roc_auc_mean, r.roc_auc_std)} | {r.kappa_mean:.3f} | {r.itr_bits_min_mean:.2f} | "
                f"{r.subjects_above_chance}/{r.n_subjects} |")
        lines.append("")
    lines += [f"## Uncertainty-aware abstain ({best_net}, pooled cross-subject)", "",
              "| Confidence threshold | Coverage | Accuracy on accepted trials |", "|---|---|---|"]
    for r in curve:
        lines.append(f"| {r['threshold']:.2f} | {r['coverage'] * 100:.1f}% | {r['accuracy_on_accepted'] * 100:.1f}% |")
    lines += ["", "Figures: `model_comparison.png`, `per_subject_accuracy.png`, `confusion_and_abstain.png`.",
              "Per-subject numbers: `per_subject_metrics.csv`."]
    with open(os.path.join(RESULTS_DIR, "EVALUATION_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-30")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--skip-within", action="store_true")
    ap.add_argument("--improved", action=argparse.BooleanOptionalAction, default=True,
                    help="also evaluate the improved EEGNet (21 ch, 4-40 Hz, more subjects, execution runs)")
    ap.add_argument("--extra-subjects", default="31-109",
                    help="extra training-only subjects for the improved EEGNet (bad subjects are skipped)")
    ap.add_argument("--exec-runs", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    args.subject_list = parse_subjects(args.subjects)
    args.extra_list = [s for s in parse_subjects(args.extra_subjects) if s in ALL_SUBJECTS] if args.improved else []
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = get_device()
    t0 = time.time()

    print(f"Loading {len(args.subject_list)} subjects...", flush=True)
    data = {s: load_subject_epochs(s) for s in args.subject_list}
    print(f"  total trials: {sum(len(v[1]) for v in data.values())}  device: {device}", flush=True)

    rows = []
    if not args.skip_within:
        print("Protocol A: within-subject", flush=True)
        rows += within_subject(data)
    print("Protocol B: cross-subject", flush=True)
    cross_rows, pooled = cross_subject(data, args.epochs, device, improved=args.improved,
                                       extra_subjects=args.extra_list, with_execution=args.exec_runs)
    rows += cross_rows

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "per_subject_metrics.csv"), index=False)
    summary = summarise(df, pooled)
    summary.to_csv(os.path.join(RESULTS_DIR, "summary_metrics.csv"), index=False)

    nets = summary[(summary.protocol == "cross_subject") & summary.model.str.startswith("EEGNet")]
    best_net = nets.sort_values("accuracy_mean", ascending=False).iloc[0].model
    curve = abstain_curve(pooled[best_net]["y"], pooled[best_net]["p"])
    make_plots(df, pooled, best_net)
    elapsed = time.time() - t0
    write_markdown(summary, curve, args, elapsed, best_net)
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump({"summary": summary.to_dict(orient="records"), "abstain_curve": curve,
                   "best_cross_subject_net": best_net}, f, indent=2, default=float)
    print(open(os.path.join(RESULTS_DIR, "EVALUATION_REPORT.md")).read())


if __name__ == "__main__":
    main()
