"""
=====================================================================
EEG BRAIN STATE MONITORING – OFFLINE TESTING WITH GUI
=====================================================================
"""

import mne
import numpy as np
import joblib
import os
import threading
import time
from scipy.signal import welch
import tkinter as tk
from tkinter import filedialog, messagebox

# =====================================================================
# 1. LOAD MODEL & SCALER
# =====================================================================

model = joblib.load("eeg_focus_model.pkl")
scaler = joblib.load("eeg_scaler.pkl")

# =====================================================================
# 2. SYSTEM PARAMETERS
# =====================================================================

SAMPLING_RATE = 256
WINDOW_SECONDS = 4
SAMPLES = SAMPLING_RATE * WINDOW_SECONDS

BANDS = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30)
}

# =====================================================================
# 3. FEATURE FUNCTIONS
# =====================================================================

def band_power(psd, freqs, band):
    idx = (freqs >= band[0]) & (freqs <= band[1])
    return np.mean(psd[idx])

def extract_features(fp1, fp2):
    eeg = (fp1 + fp2) / 2
    freqs, psd = welch(
        eeg,
        fs=SAMPLING_RATE,
        nperseg=SAMPLING_RATE * 2
    )

    theta = band_power(psd, freqs, BANDS["theta"])
    alpha = band_power(psd, freqs, BANDS["alpha"])
    beta  = band_power(psd, freqs, BANDS["beta"])

    return np.array([
        theta,
        alpha,
        beta,
        alpha / (beta + 1e-6),
        theta / (beta + 1e-6)
    ])

# =====================================================================
# 4. OFFLINE EEG INFERENCE FUNCTION
# =====================================================================

def run_offline_inference(folder_path, update_callback):

    edf_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.endswith(".edf")
    ]

    if not edf_files:
        messagebox.showerror("Error", "No EDF files found")
        return

    raw_list = []
    for file in edf_files:
        raw = mne.io.read_raw_edf(file, preload=True, verbose=False)
        raw_list.append(raw)

    raw = mne.concatenate_raws(raw_list)

    # ---- Robust frontal channel selection ----
    def norm(ch): return ch.lower().replace(".", "").replace(" ", "")
    ch_map = {norm(ch): ch for ch in raw.ch_names}

    for left, right in [("fp1", "fp2"), ("f3", "f4")]:
        if left in ch_map and right in ch_map:
            raw.pick([ch_map[left], ch_map[right]])
            break
    else:
        messagebox.showerror("Error", "No frontal EEG channels found")
        return

    # ---- Preprocessing ----
    raw.resample(SAMPLING_RATE)
    raw.filter(0.5, 40, verbose=False)
    raw.notch_filter(50, verbose=False)

    data = raw.get_data()
    n_samples = data.shape[1]

    step = SAMPLES
    window_idx = 0

    for start in range(0, n_samples - SAMPLES, step):

        fp1 = data[0, start:start + SAMPLES]
        fp2 = data[1, start:start + SAMPLES]

        features = extract_features(fp1, fp2)
        features = scaler.transform(features.reshape(1, -1))

        state = model.predict(features)[0]
        confidence = np.max(model.predict_proba(features))

        update_callback(window_idx, state, confidence)

        window_idx += 1
        time.sleep(0.3)   # smooth GUI updates

# =====================================================================
# 5. GUI APPLICATION
# =====================================================================

class EEGApp:

    def __init__(self, root):
        self.root = root
        self.root.title("EEG Brain State Monitor (Offline)")
        self.root.geometry("520x300")

        tk.Label(
            root,
            text="EEG Brain State Monitoring",
            font=("Helvetica", 16, "bold")
        ).pack(pady=10)

        self.status_label = tk.Label(
            root,
            text="Select an EDF folder to begin",
            font=("Helvetica", 12)
        )
        self.status_label.pack(pady=10)

        self.state_label = tk.Label(
            root,
            text="—",
            font=("Helvetica", 28, "bold"),
            fg="gray"
        )
        self.state_label.pack(pady=10)

        self.conf_label = tk.Label(
            root,
            text="Confidence: —",
            font=("Helvetica", 12)
        )
        self.conf_label.pack(pady=5)

        tk.Button(
            root,
            text="Select EDF Folder & Start",
            font=("Helvetica", 12),
            command=self.start_inference
        ).pack(pady=20)

    def start_inference(self):
        folder = filedialog.askdirectory()
        if not folder:
            return

        self.status_label.config(text="Running offline inference...")
        self.state_label.config(text="Processing...", fg="blue")

        thread = threading.Thread(
            target=run_offline_inference,
            args=(folder, self.update_gui),
            daemon=True
        )
        thread.start()

    def update_gui(self, idx, state, confidence):
        color = "green" if state == "RELAXED" else "red"
        self.state_label.config(text=state, fg=color)
        self.conf_label.config(
            text=f"Confidence: {confidence:.2f}"
        )
        self.status_label.config(
            text=f"Window #{idx} processed"
        )

# =====================================================================
# 6. RUN GUI
# =====================================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = EEGApp(root)
    root.mainloop()
