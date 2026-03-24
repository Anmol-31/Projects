import os
import sys
import numpy as np
import warnings
import urllib.request
import mne
from scipy.stats import skew, kurtosis
from scipy.signal import welch

# Suppress warnings for clean console output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')
mne.set_log_level('ERROR')

BASE_URL = "https://physionet.org/files/capslpdb/1.0.0/"

def fetch_clinical_data(file_list, data_dir="physionet_cap_data"):
    """Downloads specific clinical EDF files from PhysioNet."""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    local_paths = []
    for filename in file_list:
        local_path = os.path.join(data_dir, filename)
        if not os.path.exists(local_path):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(BASE_URL + filename, local_path)
        local_paths.append(local_path)
    return local_paths

def process_and_extract_features(file_paths, fs=100, epoch_duration=30.0):
    """Loads EDFs, isolates C4, filters, and extracts the 57 features."""
    X_features, y_labels = [], []
    
    for file_path in file_paths:
        label = 0 if os.path.basename(file_path).startswith('n') else 1
        
        try:
            raw = mne.io.read_raw_edf(file_path, preload=True)
            # Find the C4 channel
            target_ch = next((ch for ch in ['C4-A1', 'F4-C4', 'C4-P4', 'EEG C4-A1', 'C4'] if ch in raw.ch_names), None)
            
            if not target_ch:
                print(f"[!] Skipping {os.path.basename(file_path)}: No C4 equivalent found.")
                continue
                
            raw.pick_channels([target_ch])
            if raw.info['sfreq'] != fs:
                raw.resample(fs)
                
            # Slice into epochs
            epochs = mne.make_fixed_length_epochs(raw, duration=epoch_duration, preload=True)
            data = epochs.get_data()
            
            # Filter and Extract features per epoch
            for epoch_data in data:
                epoch = epoch_data[0]
                
                # 1. Apply 7th-Order Butterworth Filter
                epoch_2d = epoch.reshape(1, -1)
                iir_params = dict(order=7, ftype='butter', output='sos')
                filtered_epoch = mne.filter.filter_data(
                    epoch_2d, sfreq=fs, l_freq=0.5, h_freq=40.0, 
                    method='iir', iir_params=iir_params)[0]
                
                # 2. Extract Features
                features = extract_57_features(filtered_epoch, fs)
                X_features.append(features)
                y_labels.append(label)
                
            print(f"[✓] Processed {os.path.basename(file_path)}")
            
        except Exception as e:
            print(f"[X] Error processing {os.path.basename(file_path)}: {e}")
            
    return np.array(X_features), np.array(y_labels)

def extract_57_features(epoch, fs):
    """Calculates Statistical, Hjorth, and Spectral features."""
    features = []
    
    # Statistical
    features.extend([np.mean(epoch), np.var(epoch), skew(epoch), kurtosis(epoch), np.median(epoch), np.std(epoch)])
    
    # Zero Crossing
    features.append(((epoch[:-1] * epoch[1:]) < 0).sum())
    
    # Hjorth
    activity = np.var(epoch)
    deriv1 = np.diff(epoch)
    deriv2 = np.diff(deriv1)
    var_deriv1 = np.var(deriv1)
    if activity > 0 and var_deriv1 > 0:
        mobility = np.sqrt(var_deriv1 / activity)
        complexity = np.sqrt(np.var(deriv2) / var_deriv1) / mobility
    else:
        mobility, complexity = 0, 0
    features.extend([activity, mobility, complexity])
    
    # Spectral Power
    freqs, psd = welch(epoch, fs, nperseg=int(fs*2))
    bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 12), 'sigma': (12, 16), 'beta': (16, 30), 'gamma': (30, 40)}
    total_power = np.sum(psd)
    for low, high in bands.values():
        idx = np.logical_and(freqs >= low, freqs <= high)
        rel_power = np.sum(psd[idx]) / total_power if total_power > 0 else 0
        features.append(rel_power)
        
    # Pad to 57
    while len(features) < 57:
        features.append(0.0)
        
    return np.array(features[:57])