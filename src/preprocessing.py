import mne
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.stats import kurtosis
from scipy.linalg import fractional_matrix_power
from scipy.signal import butter, sosfiltfilt
from config.config import LOW_CUT, HIGH_CUT, SAMPLING_RATE, SENSORIMOTOR_ROI_CHANNELS
from src.data_loader import load_subject_raw


def assess_signal_quality(
    epoch: np.ndarray,
    sfreq: float = SAMPLING_RATE,
    ptp_max_uV: float = 300.0,
    ptp_min_uV: float = 0.5,
    kurtosis_threshold: float = 6.0,
    frontal_channel_indices: list[int] = None
) -> dict:
    """
    Automated Pre-Inference Signal Quality Index (SQI) Gatekeeper.
    Evaluates a single EEG epoch of shape (channels, times) or (1, channels, times).
    
    Detects and rejects corrupted trials using:
      1. Peak-to-Peak Amplitude saturation / flatline checks.
      2. Kurtosis screening for high-frequency spikes and ocular pops.
      3. Frontal/EOG channel correlation and power dominance (eye blinks).

    Returns:
      dict containing:
        - 'is_valid' (bool): True if trial is clean enough for inference.
        - 'signal_quality_score' (float): 0.0 (corrupted) to 1.0 (pristine).
        - 'status' (str): 'clean' or 'artifact_detected_retrying'.
        - 'artifact_type' (str | None): identified artifact category if rejected.
        - 'details' (dict): numerical diagnostics (ptp, kurtosis, variance ratio).
    """
    arr = np.squeeze(epoch)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D epoch array of shape (channels, times), got {arr.shape}")

    n_channels, n_times = arr.shape
    
    # Identify scale (Volts vs microvolts vs normalized z-score)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs < 0.01:
        # Raw EEG in Volts (PhysioNet native scale: ~10^-5 V)
        data_uV = arr * 1e6
        is_normalized = False
    elif max_abs <= 10.0:
        # Normalized / standardized features (mean ~ 0, std ~ 1)
        data_uV = arr
        is_normalized = True
    else:
        # Already in microvolts (uV)
        data_uV = arr
        is_normalized = False

    # 1. Peak-to-Peak Amplitude per channel
    ptp_per_ch = np.ptp(data_uV, axis=-1)
    max_ptp = float(np.max(ptp_per_ch))
    min_ptp = float(np.min(ptp_per_ch))
    mean_ptp = float(np.mean(ptp_per_ch))

    # 2. Kurtosis per channel (Fisher kurtosis: Normal dist = 0.0)
    kurt_per_ch = kurtosis(data_uV, axis=-1, fisher=True)
    max_kurt = float(np.max(kurt_per_ch))
    mean_kurt = float(np.mean(kurt_per_ch))

    # 3. Channel variance and flatline count
    var_per_ch = np.var(data_uV, axis=-1)
    flatline_channels = int(np.sum(ptp_per_ch < (0.05 if is_normalized else ptp_min_uV)))

    # 4. Frontal ocular blink evaluation
    if frontal_channel_indices is None:
        # Default PhysioNet 10-20 frontal indices: Fp1=21, Fp2=23 (or first 2 if n_channels < 24)
        frontal_channel_indices = [21, 23] if n_channels > 23 else [0, min(1, n_channels - 1)]

    valid_frontal = [idx for idx in frontal_channel_indices if idx < n_channels]
    if len(valid_frontal) >= 2:
        fp1_data = data_uV[valid_frontal[0]]
        fp2_data = data_uV[valid_frontal[1]]
        std_fp1, std_fp2 = np.std(fp1_data), np.std(fp2_data)
        if std_fp1 > 1e-9 and std_fp2 > 1e-9:
            frontal_corr = float(np.corrcoef(fp1_data, fp2_data)[0, 1])
        else:
            frontal_corr = 0.0
        frontal_ptp = float(np.mean([ptp_per_ch[idx] for idx in valid_frontal]))
    else:
        frontal_corr = 0.0
        frontal_ptp = mean_ptp

    median_ptp = float(np.median(ptp_per_ch)) if np.median(ptp_per_ch) > 1e-9 else 1.0
    frontal_dominance_ratio = float(frontal_ptp / median_ptp)

    # Threshold checks
    effective_max_ptp = (10.0 if is_normalized else ptp_max_uV)
    artifact_type = None
    is_valid = True

    if flatline_channels >= max(1, int(0.05 * n_channels)):
        is_valid = False
        artifact_type = "flatline_channel_disconnection"
    elif max_ptp > effective_max_ptp:
        is_valid = False
        artifact_type = "amplitude_saturation"
    elif max_kurt > kurtosis_threshold:
        is_valid = False
        artifact_type = "spiky_transient_spike"
    elif frontal_dominance_ratio > 3.0 and frontal_corr > 0.65 and max_kurt > 4.0:
        is_valid = False
        artifact_type = "ocular_blink"

    # Compute continuous Signal Quality Index (SQI) [0.0 - 1.0]
    ptp_penalty = min(1.0, max(0.0, (max_ptp - (4.0 if is_normalized else 120.0)) / (effective_max_ptp if is_normalized else 250.0)))
    kurt_penalty = min(1.0, max(0.0, (max_kurt - 2.0) / (kurtosis_threshold - 1.0)))
    flat_penalty = min(1.0, flatline_channels / max(1.0, 0.05 * n_channels))

    raw_sqi = 1.0 - (0.45 * ptp_penalty + 0.40 * kurt_penalty + 0.15 * flat_penalty)
    raw_sqi = float(np.clip(raw_sqi, 0.05, 0.99))

    if not is_valid:
        # Cap score below 0.50 if rejected
        final_sqi = round(min(raw_sqi, 0.48), 3)
        status = "artifact_detected_retrying"
    else:
        final_sqi = round(max(raw_sqi, 0.70), 3)
        status = "clean"

    return {
        "is_valid": is_valid,
        "signal_quality_score": final_sqi,
        "status": status,
        "artifact_type": artifact_type,
        "details": {
            "max_ptp_uV": round(max_ptp, 2),
            "mean_ptp_uV": round(mean_ptp, 2),
            "max_kurtosis": round(max_kurt, 2),
            "mean_kurtosis": round(mean_kurt, 2),
            "frontal_correlation": round(frontal_corr, 3),
            "frontal_dominance_ratio": round(frontal_dominance_ratio, 2),
            "flatline_channel_count": flatline_channels
        }
    }


def filter_clean_epochs(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Applies SQI Gatekeeper across a batch of epochs, filtering out artifacted trials.
    """
    clean_X, clean_y, quality_reports = [], [], []
    for idx in range(len(X)):
        report = assess_signal_quality(X[idx])
        quality_reports.append(report)
        if report["is_valid"]:
            clean_X.append(X[idx])
            clean_y.append(y[idx])
    return np.array(clean_X), np.array(clean_y), quality_reports


def preprocess_raw(raw: mne.io.Raw, l_freq: float = LOW_CUT, h_freq: float = HIGH_CUT) -> mne.io.Raw:
    """
    Applies zero-phase bandpass filtering (8-30 Hz) and notch filtering (50/60 Hz)
    to isolate Mu and Beta sensorimotor rhythms while eliminating grid noise.
    """
    raw_filtered = raw.copy()
    
    # 1. Bandpass Filter (8 - 30 Hz)
    raw_filtered.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', verbose=False)
    
    # 2. Notch Filter (50 Hz and 60 Hz)
    raw_filtered.notch_filter(freqs=[50.0, 60.0], verbose=False)
    
    return raw_filtered


def extract_epochs(raw: mne.io.Raw, tmin: float = 0.0, tmax: float = 3.0) -> tuple[mne.Epochs, np.ndarray, np.ndarray]:
    """
    Extracts 3-second motor imagery epochs around cue onset markers (T1 and T2).
    Maps T1 (Left Hand) -> Class 0, T2 (Right Hand) -> Class 1.
    """
    # Extract event array from annotations
    events, event_dict = mne.events_from_annotations(raw, verbose=False)
    
    # Identify annotation keys corresponding to motor imagery (T1 and T2)
    # T1 = Left Hand, T2 = Right Hand
    target_event_id = {}
    for key, val in event_dict.items():
        if 'T1' in key:
            target_event_id['Left_Hand'] = val
        elif 'T2' in key:
            target_event_id['Right_Hand'] = val

    if not target_event_id:
        raise ValueError("No T1 or T2 motor imagery events found in annotations.")

    # Slice epochs from tmin (0s) to tmax (3s) post-cue
    epochs = mne.Epochs(
        raw,
        events,
        event_id=target_event_id,
        tmin=tmin,
        tmax=tmax - (1.0 / SAMPLING_RATE), # Exactly 480 samples at 160 Hz
        baseline=None,
        preload=True,
        verbose=False
    )
    
    # Convert event labels to 0-indexed binary targets (0: Left Hand, 1: Right Hand)
    # MNE events use integer event codes in column 2
    raw_labels = epochs.events[:, 2]
    unique_ids = sorted(list(target_event_id.values()))
    label_map = {unique_ids[0]: 0, unique_ids[1]: 1}
    
    y = np.array([label_map[code] for code in raw_labels])
    X = epochs.get_data() # Array shape: (n_epochs, n_channels, n_times)
    
    return epochs, X, y


def euclidean_align(X: np.ndarray) -> np.ndarray:
    """
    Euclidean Covariance Alignment (EA) for Cross-Subject & Cross-Session Transfer.
    Reference: He & Wu, 2019 (IEEE Trans. Biomed. Eng.).
    Computes the mean spatial covariance matrix R across a subject/session and
    aligns each trial via R^(-1/2) @ X_i so every subject shares the identity
    covariance geometry.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n_trials, n_channels, n_times = X_arr.shape
    if n_trials == 0:
        return X_arr
    # Scale to microvolts internally if signal is in Volts (~1e-5)
    if np.max(np.abs(X_arr)) < 0.01:
        X_arr = X_arr * 1e6

    covs = np.array([(x @ x.T) / max(1, n_times) for x in X_arr])
    R = np.mean(covs, axis=0)
    reg = 1e-6 * np.trace(R) / max(1, n_channels)
    R = R + reg * np.eye(n_channels)
    R_inv_sqrt = np.real(fractional_matrix_power(R, -0.5))
    return np.array([R_inv_sqrt @ x for x in X_arr], dtype=np.float32)


def bandpass_epochs(X: np.ndarray, l_freq: float, h_freq: float, sfreq: float = SAMPLING_RATE) -> np.ndarray:
    """
    Applies a 4th-order zero-phase Butterworth bandpass filter across epochs
    of shape (N, Channels, Times) to isolate a specific Mu/Beta sub-band.
    """
    sos = butter(4, [l_freq, h_freq], btype='band', fs=sfreq, output='sos')
    return sosfiltfilt(sos, X, axis=-1).astype(np.float32)


def sqi_view(window: np.ndarray, band: tuple[float, float] | None) -> np.ndarray:
    """The SQI gate's thresholds were calibrated on 8-30 Hz EEG. If the model's input uses another
    band (e.g. 4-40 Hz), re-filter a copy of the window to 8-30 Hz for the gate only."""
    if band is None or (float(band[0]), float(band[1])) == (LOW_CUT, HIGH_CUT):
        return window
    return bandpass_epochs(np.asarray(window, dtype=np.float64)[None], LOW_CUT, HIGH_CUT)[0]


def get_sensorimotor_roi_indices(ch_names: list[str], roi_names: list[str] = SENSORIMOTOR_ROI_CHANNELS) -> list[int]:
    """
    Returns channel indices corresponding to the 21-channel primary sensorimotor
    cortex ROI (Fronto-Central FC, Central C, Centro-Parietal CP).
    """
    return [ch_names.index(c) for c in roi_names if c in ch_names]


def normalize_epochs(X: np.ndarray) -> np.ndarray:
    """
    Standardizes each epoch (N, Channels, Times) to zero mean and unit variance
    so neural networks operate at O(1) scale instead of ~1e-5 V raw units.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    mean = np.mean(X_arr, axis=(1, 2), keepdims=True)
    std = np.std(X_arr, axis=(1, 2), keepdims=True) + 1e-8
    return (X_arr - mean) / std


def compute_neuro_explainability(epoch: np.ndarray, sfreq: float = SAMPLING_RATE, c3_idx: int = 8, c4_idx: int = 12) -> dict:
    """
    Extracts neurophysiological Event-Related Desynchronization (ERD) explainability
    markers from a single 64-channel EEG epoch:
      - Mu (8-12 Hz) & Beta (13-30 Hz) log-power lateralization between C3 (left motor
        cortex) and C4 (right motor cortex).
      - Contralateral dominance interpretation:
          * Left Hand imagination -> Right Cortex (C4) ERD drop -> C3 power > C4 power.
          * Right Hand imagination -> Left Cortex (C3) ERD drop -> C4 power > C3 power.
    """
    arr = np.squeeze(np.asarray(epoch, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[0] <= max(c3_idx, c4_idx):
        return {}

    if np.max(np.abs(arr)) < 0.01:
        arr = arr * 1e6

    mu_sig = sosfiltfilt(butter(4, [8.0, 12.0], btype='band', fs=sfreq, output='sos'), arr, axis=-1)
    beta_sig = sosfiltfilt(butter(4, [13.0, 30.0], btype='band', fs=sfreq, output='sos'), arr, axis=-1)

    mu_c3 = float(np.var(mu_sig[c3_idx]) + 1e-12)
    mu_c4 = float(np.var(mu_sig[c4_idx]) + 1e-12)
    beta_c3 = float(np.var(beta_sig[c3_idx]) + 1e-12)
    beta_c4 = float(np.var(beta_sig[c4_idx]) + 1e-12)

    # Positive laterality => lower C4 power (Right Motor Cortex ERD -> Left Hand cue)
    # Negative laterality => lower C3 power (Left Motor Cortex ERD -> Right Hand cue)
    mu_laterality = float(np.log(mu_c3 / mu_c4))
    beta_laterality = float(np.log(beta_c3 / beta_c4))
    combined = 0.6 * mu_laterality + 0.4 * beta_laterality

    if abs(combined) < 0.08:
        hemisphere = "Balanced / Bilateral Baseline"
    elif combined > 0:
        hemisphere = "Right Motor Cortex ERD (C4) -> Left Hand Pattern"
    else:
        hemisphere = "Left Motor Cortex ERD (C3) -> Right Hand Pattern"

    return {
        "mu_erd_laterality_log_c3_c4": round(mu_laterality, 4),
        "beta_erd_laterality_log_c3_c4": round(beta_laterality, 4),
        "c3_mu_power_uV2": round(mu_c3, 3),
        "c4_mu_power_uV2": round(mu_c4, 3),
        "dominant_hemisphere": hemisphere
    }


class EEGDataset(Dataset):
    """
    PyTorch Dataset wrapper converting 3D numpy arrays (Epochs, Channels, Times)
    into normalized 4D Tensors (Epochs, 1, Channels, Times) for EEGNet.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, align: bool = False, normalize: bool = True):
        X_proc = euclidean_align(X) if align else np.asarray(X, dtype=np.float32)
        if normalize:
            X_proc = normalize_epochs(X_proc)
        # Add single channel dimension: (B, C, T) -> (B, 1, C, T)
        self.X = torch.tensor(X_proc, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


if __name__ == "__main__":
    # Test Phase 2 Preprocessing & Epoching pipeline on Subject 1
    test_subject = 1
    print(f"Executing Preprocessing & Epoch Extraction for Subject {test_subject}...")
    
    raw = load_subject_raw(subject_id=test_subject)
    raw_clean = preprocess_raw(raw)
    epochs, X, y = extract_epochs(raw_clean)
    
    # Wrap in PyTorch Dataset & DataLoader
    dataset = EEGDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Inspect shape
    sample_batch_X, sample_batch_y = next(iter(dataloader))
    
    print("\n================ PREPROCESSING & EPOCH SUMMARY ================")
    print(f"Total Epochs Extracted:  {len(y)}")
    print(f"Class Distribution:      Class 0 (Left Hand): {(y == 0).sum()} | Class 1 (Right Hand): {(y == 1).sum()}")
    print(f"Numpy Array Shape (X):   {X.shape}  -> (Epochs, Channels, Times)")
    print(f"PyTorch Batch Shape:    {sample_batch_X.shape} -> (Batch, 1, Channels, Times)")
    print(f"PyTorch Label Shape:    {sample_batch_y.shape}")
    print("===============================================================\n")