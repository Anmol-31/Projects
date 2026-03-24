import numpy as np
import pickle
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
from EEG import fetch_clinical_data, process_and_extract_features

print("=============================================")
print(" SYSTEM TESTING PHASE: EVALUATING NEW DATA   ")
print("=============================================")

# 1. Define UNSEEN Testing Subjects (Subjects 5 and 6)
test_files = ['n5.edf', 'n6.edf', 'ins5.edf', 'ins6.edf']

# 2. Fetch and Process the New Data
local_files = fetch_clinical_data(test_files)
X_test_raw, y_test = process_and_extract_features(local_files)

print(f"\nExtracted {len(X_test_raw)} total epochs from new patients.")

# 3. Load the Saved Scaler and Transform the new data
print("\nLoading pre-fitted scaler...")
with open('eeg_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

X_test_scaled = scaler.transform(X_test_raw)

# 4. Load the Trained Model
print("Loading trained Deep Neural Network...")
model = load_model('insomnia_dnn_model.keras')

# 5. Run Inference on the New Patients
print("Running diagnostic inference...")
predictions = np.argmax(model.predict(X_test_scaled, verbose=0), axis=-1)

# 6. Generate the Final Performance Report
accuracy = np.mean(predictions == y_test) * 100

print("\n=====================================================")
print("                 FINAL SYSTEM REPORT                 ")
print("=====================================================")
print(f"Accuracy on Unseen Clinical Data: {accuracy:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, predictions, target_names=['Healthy (CL)', 'Insomnia (I)']))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("=====================================================")