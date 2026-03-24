import pandas as pd
import numpy as np
import wfdb
import ast
import os
import pickle 
from sklearn.preprocessing import MultiLabelBinarizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, BatchNormalization, MaxPooling1D, GlobalAveragePooling1D, Dense
from tensorflow.keras.optimizers import Adam

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Your specific path
path = r'/Users/anmolupadhyay/ML and AI/Project_Cardiac_arrest/data/'
sampling_rate = 100 

# Check path
if not os.path.exists(path + 'ptbxl_database.csv'):
    print(f"❌ ERROR: Database not found at {path}")
    print("Please check if the folder exists.")
    exit()
else:
    print(f"✅ Found database at {path}")

# ==========================================
# 2. LOAD METADATA
# ==========================================
print("Loading Database...")
df = pd.read_csv(path + 'ptbxl_database.csv', index_col='ecg_id')
df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))

# Load diagnostic superclasses
agg_df = pd.read_csv(path + 'scp_statements.csv', index_col=0)
agg_df = agg_df[agg_df.diagnostic == 1]

def aggregate_diagnostic(y_dic):
    tmp = []
    for key in y_dic.keys():
        if key in agg_df.index:
            cls = agg_df.loc[key].diagnostic_class
            tmp.append(cls)
    return list(set(tmp))

df['superdiagnostic'] = df.scp_codes.apply(aggregate_diagnostic)

# ==========================================
# 3. LOAD SIGNALS
# ==========================================
def load_raw_data(df, sampling_rate, path):
    print("Loading ECG signals... (This takes 2-5 minutes)")
    if sampling_rate == 100:
        data = [wfdb.rdsamp(os.path.join(path, f)) for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(os.path.join(path, f)) for f in df.filename_hr]
    data = np.array([signal for signal, meta in data])
    return data

try:
    X = load_raw_data(df, sampling_rate, path)
except Exception as e:
    print(f"❌ ERROR loading signals: {e}")
    exit()

# ==========================================
# 4. PREPARE LABELS & SPLIT
# ==========================================
mlb = MultiLabelBinarizer()
y = mlb.fit_transform(df['superdiagnostic'])
print("Classes:", mlb.classes_) 

X_train = X[df.strat_fold <= 8]
y_train = y[df.strat_fold <= 8]
X_val = X[df.strat_fold == 9]
y_val = y[df.strat_fold == 9]
X_test = X[df.strat_fold == 10]
y_test = y[df.strat_fold == 10]

# ==========================================
# 5. BUILD & TRAIN MODEL
# ==========================================
model = Sequential()
model.add(Conv1D(filters=64, kernel_size=6, activation='relu', input_shape=(1000, 12)))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=3))
model.add(Conv1D(filters=64, kernel_size=6, activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=3))
model.add(Conv1D(filters=64, kernel_size=6, activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=3))
model.add(GlobalAveragePooling1D())
model.add(Dense(5, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['binary_accuracy'])

print("Starting Training...")
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=32)

print("Evaluating on Test Set...")
score = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {score[1]*100:.2f}%")

# ==========================================
# 6. SAVE MODEL (This is the new part)
# ==========================================
print("Saving your model files...")

# Save the Brain (The Neural Network)
model.save('ecg_arrhythmia_model.h5')
print("✅ Saved: ecg_arrhythmia_model.h5")

# Save the Labels (The Names of Diseases)
with open('classes.pkl', 'wb') as f:
    pickle.dump(mlb.classes_, f)
print("✅ Saved: classes.pkl")

print("\n--- COMPLETE ---")
print("You can now close this script.")
print("The file 'ecg_arrhythmia_model.h5' is ready for future use.")