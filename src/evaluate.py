import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from src.data_loader import load_subject_raw
from src.preprocessing import preprocess_raw, extract_epochs, EEGDataset, assess_signal_quality
from src.models.eegnet import EEGNet
from src.models.classical import build_csp_lda_pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "eegnet_checkpoint.pth")
CONFUSION_PATH = os.path.join(BASE_DIR, "confusion_matrices.png")


def evaluate_eegnet(model, dataloader, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(batch_y.numpy())

    return np.array(all_targets), np.array(all_preds), np.array(all_probs)


def evaluate_adabn(model, dataloader, device, momentum: float = 0.1):
    """
    Evaluates Unsupervised Test-Time BatchNorm Adaptation (AdaBN).
    Adapts running mean and variance on target subject trials without ground-truth labels.
    """
    # Clone model to avoid mutating original weights
    adapted_model = EEGNet(channels=64, samples=480, num_classes=2)
    adapted_model.load_state_dict(model.state_dict())
    adapted_model.to(device)

    # 1. Unsupervised Adaptation Phase: update BN statistics over unlabeled test stream
    adapted_model.eval()
    for m in [adapted_model.batchnorm1, adapted_model.batchnorm2, adapted_model.batchnorm3]:
        m.train()
        m.momentum = momentum

    with torch.no_grad():
        for batch_X, _ in dataloader:
            batch_X = batch_X.to(device)
            _ = adapted_model(batch_X)

    # 2. Evaluation Phase with adapted statistics
    adapted_model.eval()
    y_true, adabn_preds, adabn_probs = evaluate_eegnet(adapted_model, dataloader, device)
    return y_true, adabn_preds, adabn_probs


def evaluate_selective_abstain(model, dataloader, device, thresholds: list[float] = [0.50, 0.60, 0.70, 0.75, 0.80]):
    """
    Evaluates Uncertainty-Aware 3-Class Abstain Gate across confidence thresholds.
    Shows the trade-off between Decision Coverage and Clinical Precision.
    """
    model.eval()
    all_targets, all_probs, all_preds = [], [], []

    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            logits = model(batch_X)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(batch_y.numpy())

    all_targets = np.concatenate(all_targets)
    all_probs = np.concatenate(all_probs, axis=0) # (N, 2)
    confidences = np.max(all_probs, axis=1)
    raw_preds = np.argmax(all_probs, axis=1)

    results = []
    for th in thresholds:
        accepted_mask = (confidences >= th)
        coverage = float(np.mean(accepted_mask) * 100.0)
        if np.sum(accepted_mask) > 0:
            acc = float(np.mean(raw_preds[accepted_mask] == all_targets[accepted_mask]) * 100.0)
            accepted_count = int(np.sum(accepted_mask))
            abstained_count = int(len(all_targets) - accepted_count)
        else:
            acc = 0.0
            accepted_count = 0
            abstained_count = len(all_targets)

        results.append({
            "threshold": th,
            "coverage_pct": round(coverage, 1),
            "accepted_acc_pct": round(acc, 2),
            "accepted_trials": accepted_count,
            "abstained_trials": abstained_count
        })
    return results


def evaluate_sqi(X: np.ndarray):
    """
    Screens all epochs using the automated Signal Quality Index (SQI) Gatekeeper.
    """
    scores, valid_count, artifact_counts = [], 0, {}
    for i in range(len(X)):
        res = assess_signal_quality(X[i])
        scores.append(res["signal_quality_score"])
        if res["is_valid"]:
            valid_count += 1
        else:
            art = res["artifact_type"] or "unknown"
            artifact_counts[art] = artifact_counts.get(art, 0) + 1

    return {
        "total_epochs": len(X),
        "clean_epochs": valid_count,
        "clean_pct": round(valid_count / max(1, len(X)) * 100.0, 1),
        "mean_sqi": round(float(np.mean(scores)), 3),
        "artifact_breakdown": artifact_counts
    }


def plot_confusion_matrices(y_true, eegnet_preds, csp_preds):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # EEGNet Confusion Matrix
    cm_eegnet = confusion_matrix(y_true, eegnet_preds)
    sns.heatmap(cm_eegnet, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Left Hand', 'Right Hand'], yticklabels=['Left Hand', 'Right Hand'])
    axes[0].set_title('EEGNet Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True Label')

    # CSP + LDA Confusion Matrix
    cm_csp = confusion_matrix(y_true, csp_preds)
    sns.heatmap(cm_csp, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=['Left Hand', 'Right Hand'], yticklabels=['Left Hand', 'Right Hand'])
    axes[1].set_title('CSP + LDA Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True Label')

    plt.tight_layout()
    plt.savefig(CONFUSION_PATH)
    print(f"Saved confusion matrices plot to '{CONFUSION_PATH}'.")


if __name__ == "__main__":
    device = torch.device("cpu")  # MPS mis-trains EEGNet grouped convs
    
    # 1. Evaluate on unseen Holdout Subject (Subject 5)
    val_subject = 5
    raw_val = load_subject_raw(subject_id=val_subject)
    raw_val_clean = preprocess_raw(raw_val)
    _, X_val, y_val = extract_epochs(raw_val_clean)

    # Load trained EEGNet
    eegnet = EEGNet(channels=64, samples=480, num_classes=2)
    eegnet.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    eegnet.to(device)

    val_dataset = EEGDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    y_true, eegnet_preds, eegnet_probs = evaluate_eegnet(eegnet, val_loader, device)

    # 2. Fit and Evaluate CSP + LDA Baseline on Subject 1-4 train data vs Subject 5
    print("\nTraining CSP + LDA baseline across Subjects 1-4...")
    train_X_list, train_y_list = [], []
    for sub in [1, 2, 3, 4]:
        raw = load_subject_raw(subject_id=sub)
        raw_clean = preprocess_raw(raw)
        _, X, y = extract_epochs(raw_clean)
        train_X_list.append(X)
        train_y_list.append(y)

    X_train_multi = np.concatenate(train_X_list, axis=0)
    y_train_multi = np.concatenate(train_y_list, axis=0)

    csp_lda = build_csp_lda_pipeline()
    csp_lda.fit(X_train_multi, y_train_multi)
    csp_preds = csp_lda.predict(X_val)

    # 3. Print Evaluation Reports
    print("\n================ EEGNET BASELINE EVALUATION REPORT (Subject 5) ================")
    print(classification_report(y_true, eegnet_preds, target_names=['Left Hand', 'Right Hand']))
    print(f"ROC-AUC Score: {roc_auc_score(y_true, eegnet_probs):.4f}")

    print("\n================ CSP + LDA EVALUATION REPORT (Subject 5) ================")
    print(classification_report(y_true, csp_preds, target_names=['Left Hand', 'Right Hand']))

    # 4. Feature 1: Signal Quality Index (SQI) Screening
    print("\n================ SIGNAL QUALITY INDEX (SQI) GATEKEEPER REPORT ================")
    sqi_report = evaluate_sqi(X_val)
    print(f"Total Epochs Screened: {sqi_report['total_epochs']}")
    print(f"Clean Trials Accepted: {sqi_report['clean_epochs']} ({sqi_report['clean_pct']}%)")
    print(f"Mean SQI Score:        {sqi_report['mean_sqi']}")
    if sqi_report['artifact_breakdown']:
        print("Detected Artifact Flags:")
        for art, cnt in sqi_report['artifact_breakdown'].items():
            print(f"  - {art}: {cnt} trials")
    else:
        print("No critical high-voltage artifacts detected in holdout set.")

    # 5. Feature 3: Unsupervised Test-Time Calibration (AdaBN)
    print("\n================ UNSUPERVISED TEST-TIME AdaBN CALIBRATION ================")
    y_adabn, adabn_preds, adabn_probs = evaluate_adabn(eegnet, val_loader, device)
    adabn_acc = float(np.mean(adabn_preds == y_adabn) * 100.0)
    std_acc = float(np.mean(eegnet_preds == y_true) * 100.0)
    print(f"Zero-Shot Baseline Accuracy (Frozen BN): {std_acc:.2f}%")
    print(f"AdaBN Online Adapted Accuracy (Zero-Click): {adabn_acc:.2f}%")
    print(f"Delta Performance Gain:                  {adabn_acc - std_acc:+.2f}%")

    # 6. Feature 2: Uncertainty-Aware 3-Class Abstain (Selective Classification)
    print("\n================ UNCERTAINTY-AWARE ABSTAIN GATE (3-CLASS OPERATIONAL BCI) ================")
    print(f"{'Threshold':>10} | {'Coverage':>10} | {'Accepted Acc':>14} | {'Accepted':>10} | {'Abstained':>10}")
    print("-" * 65)
    abstain_metrics = evaluate_selective_abstain(eegnet, val_loader, device)
    for row in abstain_metrics:
        print(f"{row['threshold']:>10.2f} | {row['coverage_pct']:>9.1f}% | {row['accepted_acc_pct']:>13.2f}% | {row['accepted_trials']:>10} | {row['abstained_trials']:>10}")

    # Plot & Save
    plot_confusion_matrices(y_true, eegnet_preds, csp_preds)