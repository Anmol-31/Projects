import os

# ==========================================
# 0. CRITICAL FIX FOR MAC OS (Prevents Freezing)
# ==========================================
# This must be the VERY FIRST code in the file
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
try:
    import tensorflow as tf
    # Hide GPU from TensorFlow to prevent the "Lock blocking" crash
    tf.config.set_visible_devices([], 'GPU')
except Exception:
    pass

import streamlit as st
import numpy as np
import wfdb
import pickle
import random
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ==========================================
# 1. PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Cardiac Arrhythmia AI", layout="wide")

st.markdown("""
    <style>
    .result-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CONFIGURATION (Update paths if needed)
# ==========================================
BASE_PATH = r'/Users/anmolupadhyay/ML and AI/Project_Cardiac_arrest/data/'
MODEL_PATH = 'ecg_arrhythmia_model.h5'
CLASSES_PATH = 'classes.pkl'

DISEASE_NAMES = {
    'CD': 'Conduction Disturbance',
    'HYP': 'Hypertrophy',
    'MI': 'Myocardial Infarction',
    'NORM': 'Normal / Healthy',
    'STTC': 'ST/T Change (Ischemia)'
}

# ==========================================
# 3. FUNCTIONS
# ==========================================
@st.cache_resource
def load_resources():
    try:
        model = load_model(MODEL_PATH)
        with open(CLASSES_PATH, 'rb') as f:
            classes = pickle.load(f)
        return model, classes
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None, None

def get_random_patient_id():
    records_dir = os.path.join(BASE_PATH, 'records100')
    if not os.path.exists(records_dir):
        st.error("❌ Data folder not found.")
        return None
    
    # Pick random folder and file
    subfolders = [f for f in os.listdir(records_dir) if not f.startswith('.')]
    random_sub = random.choice(subfolders)
    folder_path = os.path.join(records_dir, random_sub)
    files = [f for f in os.listdir(folder_path) if f.endswith('.dat')]
    
    if not files: return None
    return os.path.join(folder_path, random.choice(files).replace('.dat', ''))

# ==========================================
# 4. MAIN APP LOGIC
# ==========================================

# Sidebar
with st.sidebar:
    st.title("🎛 Control Panel")
    if st.button("🎲 Load New Patient", type="primary"):
        st.session_state['current_patient'] = get_random_patient_id()

# Load Model
model, classes = load_resources()

if not model:
    st.stop() # Stop if model didn't load

st.title("🫀 AI Cardiac Arrhythmia Detection")

# Check if patient exists in session
if 'current_patient' not in st.session_state:
    st.info("👈 Click **'Load New Patient'** in the sidebar to start.")
    st.stop()

patient_path = st.session_state['current_patient']

# --- STEP 1: LOAD DATA ---
try:
    signal, meta = wfdb.rdsamp(patient_path)
    # Ensure shape is (1000, 12)
    if signal.shape[0] > 1000: signal = signal[:1000, :]
except Exception as e:
    st.error(f"Error reading patient data: {e}")
    st.stop()

# --- STEP 2: DISPLAY LAYOUT ---
col1, col2 = st.columns([2, 1])

# Left Column: The ECG Graph
with col1:
    st.subheader(f"Patient Signal (ID: {os.path.basename(patient_path)})")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(signal[:, 1], color='#e63946', linewidth=1.2) # Lead II
    ax.set_title("Lead II ECG Waveform")
    ax.set_xlabel("Time (Samples)")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

# Right Column: The AI Results
with col2:
    st.subheader("🤖 AI Diagnosis")
    
    # This status text helps debug if it freezes
    status_placeholder = st.empty()
    status_placeholder.text("⏳ AI is thinking...")

    try:
        # Prepare data for model
        input_data = np.array([signal])
        
        # --- PREDICTION HAPPENS HERE ---
        prediction = model.predict(input_data, verbose=0)
        probs = prediction[0]
        
        # Clear the "thinking" text
        status_placeholder.empty()

        # Find top result
        top_idx = np.argmax(probs)
        top_class = classes[top_idx]
        top_conf = probs[top_idx] * 100
        
        # Display Badge
        if top_class == 'NORM':
            st.success(f"## ✅ NORMAL\nConfidence: {top_conf:.1f}%")
        else:
            disease_full = DISEASE_NAMES.get(top_class, top_class)
            st.error(f"## ⚠️ {disease_full}\nConfidence: {top_conf:.1f}%")

        # Display Details
        st.markdown("---")
        st.markdown("**Detailed Analysis:**")
        
        for i, code in enumerate(classes):
            p = probs[i]
            if p > 0.01: # Only show relevant ones (>1%)
                name = DISEASE_NAMES.get(code, code)
                st.write(f"**{name}**")
                st.progress(float(p))
                st.caption(f"{p*100:.1f}% probability")

    except Exception as e:
        status_placeholder.error(f"Prediction Failed: {e}")