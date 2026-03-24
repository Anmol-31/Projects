# ================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ================================

# pandas is used to handle tabular data (rows and columns like Excel)
import pandas as pd

# numpy is used for numerical operations (math behind the scenes)
import numpy as np


# ================================
# STEP 2: LOAD THE DATASET
# ================================

# Read the dataset file into a pandas DataFrame
# A DataFrame is like an Excel sheet inside Python
data = pd.read_csv("parkinsons_updrs.data")


# ================================
# STEP 3: QUICK DATA INSPECTION
# ================================

# Display the first 5 rows of the dataset
# This helps us understand what the data looks like
data.head()

# (IMPORTANT)
# This line does NOT change the data
# It only shows a preview


# ================================
# STEP 4: DEFINE INPUTS (X) AND OUTPUT (y)
# ================================

# y is the target variable
# This is what we want the model to predict
y = data["total_UPDRS"]

# X contains all input features
# We remove:
# 1. total_UPDRS (target itself, otherwise cheating)
# 2. motor_UPDRS (very closely related, causes data leakage)
X = data.drop(columns=["total_UPDRS", "motor_UPDRS"])


# ================================
# STEP 5: SPLIT DATA INTO TRAIN AND TEST
# ================================

# Import function to split data
from sklearn.model_selection import train_test_split

# Split data into:
# 80% training data (model learns from this)
# 20% testing data (model is evaluated on this)
# random_state ensures same split every time (reproducibility)
X_train, X_test, y_train, y_test = train_test_split(
    X,          # input features
    y,          # target values
    test_size=0.2,   # 20% data for testing
    random_state=42  # fixed random seed
)


# ================================
# STEP 6: CREATE LINEAR REGRESSION MODEL
# ================================

# Import Linear Regression model
from sklearn.linear_model import LinearRegression

# Create an empty Linear Regression model
# At this point, the model has learned NOTHING
model = LinearRegression()


# ================================
# STEP 7: TRAIN THE MODEL
# ================================

# Train the model using training data
# The model learns the relationship between X_train and y_train
model.fit(X_train, y_train)

# Internally:
# - It calculates coefficients (weights)
# - Fits the best possible straight line
# - Minimizes prediction error using least squares


# ================================
# STEP 8: MAKE PREDICTIONS
# ================================

# Use the trained model to predict values for test data
# Model has NEVER seen X_test before
y_pred = model.predict(X_test)


# ================================
# STEP 9: EVALUATE MODEL PERFORMANCE
# ================================

# Import evaluation metrics
from sklearn.metrics import mean_squared_error, r2_score

# Mean Squared Error (MSE)
# Measures average squared difference between actual and predicted values
mse = mean_squared_error(y_test, y_pred)

# R-squared (R² Score)
# Measures how much variance in target is explained by the model
r2 = r2_score(y_test, y_pred)

# Print evaluation results
print("Mean Squared Error:", mse)
print("R² Score:", r2)


# ================================
# STEP 10: INTERPRET MODEL COEFFICIENTS
# ================================

# Each coefficient represents how much a feature affects the prediction
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

# Display feature importance
print(coefficients)

import pickle

with open("parkinson_model.pkl", "wb") as file:
    pickle.dump(model, file)
