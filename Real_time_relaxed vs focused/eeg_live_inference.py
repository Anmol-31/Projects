"""
=====================================================================
EEG BRAIN STATE MONITORING – REAL-TIME GUI (PLUX / BITALINO)
=====================================================================
"""

import mne
import numpy as np
import joblib
import threading
import subprocess
import time
from scipy.signal import welch
from pylsl import StreamInlet, resolve_stream
import tkinter as tk

# =====================================================================
# 1. LOAD TRAINED MODEL & SCALER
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
# 4. REAL-TIME EEG THREAD
# =====================================================================

class EEGStreamThread(threading.Thread):

    def __init__(self, gui_callback):
        super().__init__(daemon=True)
        self.gui_callback = gui_callback
        self.running = True
        self.fp1 = []
        self.fp2 = []

    def run(self):
        print("🔍 Waiting for EEG LSL stream...")
        streams = resolve_stream("type", "EEG")
        inlet = StreamInlet(streams[0])
        print("✅ EEG stream connected")

        while self.running:
            sample, _ = inlet.pull_sample()
            self.fp1.append(sample[0])
            self.fp2.append(sample[1])

            if len(self.fp1) >= SAMPLES:
                fp1 = np.array(self.fp1[-SAMPLES:])
                fp2 = np.array(self.fp2[-SAMPLES:])

                # ---- MNE preprocessing ----
                info = mne.create_info(
                    ch_names=["Fp1", "Fp2"],
                    sfreq=SAMPLING_RATE,
                    ch_types="eeg"
                )
                raw = mne.io.RawArray(
                    np.vstack([fp1, fp2]),
                    info,
                    verbose=False
                )
                raw.filter(0.5, 40, verbose=False)
                raw.notch_filter(50, verbose=False)

                eeg = raw.get_data()

                # ---- Feature + ML ----
                features = extract_features(eeg[0], eeg[1])
                features = scaler.transform(features.reshape(1, -1))

                state = model.predict(features)[0]
                confidence = np.max(model.predict_proba(features))

                self.gui_callback(state, confidence)

                time.sleep(0.2)

    def stop(self):
        self.running = False

# =====================================================================
# 5. GUI APPLICATION
# =====================================================================

class EEGApp:

    def __init__(self, root):
        self.root = root
        self.root.title("EEG Brain State Monitor (Real-Time)")
        self.root.geometry("520x300")

        tk.Label(
            root,
            text="Real-Time EEG Brain State",
            font=("Helvetica", 16, "bold")
        ).pack(pady=10)

        self.state_label = tk.Label(
            root,
            text="—",
            font=("Helvetica", 30, "bold"),
            fg="gray"
        )
        self.state_label.pack(pady=15)

        self.conf_label = tk.Label(
            root,
            text="Confidence: —",
            font=("Helvetica", 12)
        )
        self.conf_label.pack(pady=5)

        self.status_label = tk.Label(
            root,
            text="Waiting for EEG stream...",
            font=("Helvetica", 10)
        )
        self.status_label.pack(pady=5)

        self.start_btn = tk.Button(
            root,
            text="Start Monitoring",
            font=("Helvetica", 12),
            command=self.start
        )
        self.start_btn.pack(pady=15)

        self.stop_btn = tk.Button(
            root,
            text="Stop",
            font=("Helvetica", 12),
            state="disabled",
            command=self.stop
        )
        self.stop_btn.pack()

        self.eeg_thread = None

    def start(self):
        self.status_label.config(text="Connecting to EEG...")
        self.eeg_thread = EEGStreamThread(self.update_gui)
        self.eeg_thread.start()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

    def stop(self):
        if self.eeg_thread:
            self.eeg_thread.stop()
        self.status_label.config(text="Stopped")
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def update_gui(self, state, confidence):
        color = "green" if state == "RELAXED" else "red"
        self.state_label.config(text=state, fg=color)
        self.conf_label.config(
            text=f"Confidence: {confidence:.2f}"
        )
        self.status_label.config(text="Live EEG connected")

# =====================================================================
# 6. START PLUX STREAMER & GUI
# =====================================================================

if __name__ == "__main__":

    # Auto-start PLUX LSL (macOS)
    PLUX_LSL_PATH = "/Applications/PLUX/PLUX_LSL.app/Contents/MacOS/PLUX_LSL"
    try:
        subprocess.Popen([PLUX_LSL_PATH])
        time.sleep(4)
    except Exception:
        pass

    root = tk.Tk()
    app = EEGApp(root)
    root.mainloop()
