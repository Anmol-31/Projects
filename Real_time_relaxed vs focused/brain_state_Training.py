"""
=====================================================================
EEG BRAIN STATE MONITORING – OFFLINE TRAINING (LOCAL DATA)
=====================================================================

This script trains a machine-learning model to classify EEG brain
states as RELAXED or FOCUSED using:

• Locally downloaded PhysioNet EEG EDF files
• Frontal EEG electrodes (Fp1/Fp2 preferred, F3/F4 fallback)
• MNE for EEG signal processing
• Classical ML (SVM)

IMPORTANT:
- Dataset is NOT downloaded in this script
- You must already have EDF files on your system
"""

# =====================================================================
# 1. IMPORT LIBRARIES
# =====================================================================

import mne
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
import os

# =====================================================================
# 2. GLOBAL PARAMETERS
# =====================================================================

SAMPLING_RATE = 256        # Hz
EPOCH_LENGTH = 4.0         # seconds

BANDS = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30)
}

# =====================================================================
# 3. PATH TO LOCAL PHYSIONET DATA
# =====================================================================


DATA_DIR = "S001"

edf_files = [
    os.path.join(DATA_DIR, f)
    for f in os.listdir(DATA_DIR)
    if f.endswith(".edf")
]

if len(edf_files) == 0:
    raise RuntimeError("No EDF files found in DATA_DIR")

# =====================================================================
# 4. LOAD EDF FILES INTO MNE
# =====================================================================

raw_list = []

for file in edf_files:
    raw = mne.io.read_raw_edf(file, preload=True, verbose=False)
    raw_list.append(raw)

# Combine all recordings into one Raw object
raw = mne.concatenate_raws(raw_list)

print(f"Loaded {len(edf_files)} EDF files")

# =====================================================================
# 5. ROBUST FRONTAL CHANNEL SELECTION 
# =====================================================================

"""
Channel names in EDF files often contain punctuation like '.', '..'
Example: 'Fp1.', 'F3..'

We normalize channel names by removing:
- spaces
- dots
- case differences

Then we map back to the original channel names.
"""

def normalize_ch_name(ch):
    """Normalize channel name for robust matching."""
    return ch.lower().replace(".", "").replace(" ", "")

# Build normalization map
ch_map = {normalize_ch_name(ch): ch for ch in raw.ch_names}

# Preferred frontal channel pairs (in order)
preferred_pairs = [
    ("fp1", "fp2"),   # best
    ("f3", "f4"),     # fallback
    ("fp1", "fpz"),   # last-resort frontal
    ("fpz", "fp2")
]

for left, right in preferred_pairs:
    if left in ch_map and right in ch_map:
        raw.pick([ch_map[left], ch_map[right]])
        print(f"Using channels: {ch_map[left]}, {ch_map[right]}")
        break
else:
    raise RuntimeError(
        "No suitable frontal channel pair found.\n"
        f"Available channels: {raw.ch_names}"
    )


# =====================================================================
# 6. RESAMPLE AND FILTER EEG
# =====================================================================

raw.resample(SAMPLING_RATE)

raw.filter(l_freq=0.5, h_freq=40)
raw.notch_filter(freqs=50)

# =====================================================================
# 7. EXTRACT EVENTS (TASK LABELS)
# =====================================================================

events, event_id = mne.events_from_annotations(raw)

"""
Typical PhysioNet EEGBCI annotations:
    T0 -> rest
    T1 -> left-hand imagery
    T2 -> right-hand imagery
"""

TASK_LABEL_MAP = {
    "T0": "RELAXED",
    "T1": "FOCUSED",
    "T2": "FOCUSED"
}

# =====================================================================
# 8. EPOCHING (WINDOWING EEG)
# =====================================================================

epochs = mne.Epochs(
    raw,
    events,
    event_id={k: event_id[k] for k in TASK_LABEL_MAP if k in event_id},
    tmin=0,
    tmax=EPOCH_LENGTH,
    baseline=None,
    preload=True,
    verbose=False
)

# =====================================================================
# 9. COMPUTE POWER SPECTRAL DENSITY (MODERN MNE API)
# =====================================================================

"""
MNE no longer exposes psd_welch as a standalone function.
PSD is now computed directly from Epochs objects.
"""

psd_obj = epochs.compute_psd(
    method="welch",
    fmin=4,
    fmax=30,
    n_fft=512,
    verbose=False
)

# Extract numerical data
psds = psd_obj.get_data()     # shape: (n_epochs, n_channels, n_freqs)
freqs = psd_obj.freqs         # frequency values


# =====================================================================
# 10. FEATURE EXTRACTION
# =====================================================================

def band_power(psd, freqs, band):
    """Return mean power in a frequency band."""
    idx = (freqs >= band[0]) & (freqs <= band[1])
    return psd[:, :, idx].mean(axis=-1)

theta = band_power(psds, freqs, BANDS["theta"])
alpha = band_power(psds, freqs, BANDS["alpha"])
beta  = band_power(psds, freqs, BANDS["beta"])

theta_avg = theta.mean(axis=1)
alpha_avg = alpha.mean(axis=1)
beta_avg  = beta.mean(axis=1)

X = np.column_stack([
    theta_avg,
    alpha_avg,
    beta_avg,
    alpha_avg / (beta_avg + 1e-6),
    theta_avg / (beta_avg + 1e-6)
])

# =====================================================================
# 11. CREATE LABEL VECTOR
# =====================================================================

y = []
for code in epochs.events[:, 2]:
    for name, eid in event_id.items():
        if eid == code:
            y.append(TASK_LABEL_MAP.get(name))
            break

y = np.array(y)

# =====================================================================
# 12. TRAIN MACHINE-LEARNING MODEL
# =====================================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = SVC(kernel="rbf", probability=True)
model.fit(X_scaled, y)

# =====================================================================
# 13. SAVE MODEL FOR DEPLOYMENT
# =====================================================================

joblib.dump(model, "eeg_focus_model.pkl")
joblib.dump(scaler, "eeg_scaler.pkl")

print("✅ Training complete.")
print("Saved: eeg_focus_model.pkl, eeg_scaler.pkl")
