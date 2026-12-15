import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# PhysioNet Dataset Config
# Runs 4, 8, 12 correspond to Motor Imagery: Imagined Left Hand (T1) vs Imagined Right Hand (T2)
MOTOR_IMAGERY_RUNS = [4, 8, 12]
# Runs 3, 7, 11 correspond to Motor Execution: Executed Left Fist (T1) vs Executed Right Fist (T2)
MOTOR_EXECUTION_RUNS = [3, 7, 11]

# 10-Subject Cohort (S001 - S010)
SUBJECT_COHORT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Target Sampling Rate (PhysioNet native rate is 160 Hz)
SAMPLING_RATE = 160

# Signal Filtering Frequencies
LOW_CUT = 8.0   # Hz (Mu rhythm lower bound)
HIGH_CUT = 30.0 # Hz (Beta rhythm upper bound)

# Filter Bank CSP (FBCSP) Mu/Beta sub-bands
FBCSP_BANDS = [(8, 12), (12, 16), (16, 20), (20, 26), (26, 32)]

# 21-Channel Sensorimotor Cortex ROI (Fronto-Central, Central, Centro-Parietal)
SENSORIMOTOR_ROI_CHANNELS = [
    'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6',
    'C5',  'C3',  'C1',  'Cz',  'C2',  'C4',  'C6',
    'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6'
]

# Classification Event Mapping
EVENT_ID = {
    'Rest': 1,      # T0
    'Left_Hand': 2, # T1
    'Right_Hand': 3 # T2
}

# Native PhysioNet eegmmidb channel order (after mne eegbci.standardize)
PHYSIONET_CHANNELS = [
    'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
    'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'Fp1', 'Fpz', 'Fp2', 'AF7', 'AF3', 'AFz',
    'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FT8', 'T7', 'T8',
    'T9', 'T10', 'TP7', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3',
    'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2', 'Iz'
]

# Held-out subjects never used to train the deployed checkpoint (used for live demo)
DEMO_HOLDOUT_SUBJECTS = [26, 27, 28, 29, 30]

# -----------------------------------------------------------------------------
# Improved EEGNet configuration (hold-out accuracy 66.2% -> 81.3%, see
# report/Accuracy_Improvement_Report.pdf). Classical CSP/FBCSP models keep 8-30 Hz.
# -----------------------------------------------------------------------------
# Subjects with a different sampling rate / broken annotations in eegmmidb
BAD_SUBJECTS = [88, 92, 100, 104]
ALL_SUBJECTS = [s for s in range(1, 110) if s not in BAD_SUBJECTS]
# EEGNet learns its own spectral filters, so it gets a wider band than CSP
NET_LOW_CUT = 4.0
NET_HIGH_CUT = 40.0
# EEGNet only sees the 21 sensorimotor electrodes (smaller, faster, motor-focused)
NET_CHANNELS = SENSORIMOTOR_ROI_CHANNELS
# Executed-movement runs (3/7/11) are added as extra *training* data; testing is imagery-only
NET_TRAIN_WITH_EXECUTION_RUNS = True
