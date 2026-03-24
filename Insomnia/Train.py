import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
from EEG import fetch_clinical_data, process_and_extract_features

print("=============================================")
print(" SYSTEM TRAINING PHASE: BUILDING THE MODEL   ")
print("=============================================")

# 1. Define Training Subjects (Subjects 1 to 4)
train_files = ['n1.edf', 'n2.edf', 'n3.edf', 'n4.edf', 
               'ins1.edf', 'ins2.edf', 'ins3.edf', 'ins4.edf']

# 2. Fetch and Process Data
local_files = fetch_clinical_data(train_files)
X_train_raw, y_train = process_and_extract_features(local_files)

print(f"\nExtracted {len(X_train_raw)} total training epochs.")

# 3. Standardize Features and SAVE THE SCALER
print("Standardizing features and saving scaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)

# We must save the scaler so the test script scales new data using the EXACT SAME math
with open('eeg_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# 4. Build and Train the DNN Classifier
print("Training the Deep Neural Network...")
model = Sequential([
    Dense(150, activation='relu', input_shape=(57,)),
    Dropout(0.2),
    Dense(150, activation='relu'),
    Dropout(0.2),
    Dense(150, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.001), 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# Train the model on the entire training dataset
model.fit(X_train_scaled, y_train, epochs=20, batch_size=32, verbose=1)

# 5. Save the compiled model architecture and weights
model.save('insomnia_dnn_model.keras')
print("\n[SUCCESS] Model saved as 'insomnia_dnn_model.keras'.")
print("[SUCCESS] Scaler saved as 'eeg_scaler.pkl'.")