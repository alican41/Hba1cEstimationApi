import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os
import json

# 1. Load Data
dataset_path = 'hba1c_augmented_10000.csv'
if not os.path.exists(dataset_path):
    print(f"Dataset {dataset_path} not found.")
    exit(1)

print(f"Loading dataset from {dataset_path}")
df = pd.read_csv(dataset_path)

# Ensure columns match previous logic
feature_columns = ['age', 'bmi', 'heart_rate', 'glucose_fasting', 'glucose_postprandial']
target_column = 'hba1c'

# Double check if columns exist
for col in feature_columns + [target_column]:
    if col not in df.columns:
        print(f"Column {col} missing in dataset.")
        exit(1)

X = df[feature_columns]
y = df[target_column]

# 2. Split Data
# Using a standard 80-20 split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training on {len(X_train)} samples, evaluating on {len(X_test)} samples.")

# 3. Train Model
print("Training CatBoost model...")
model = CatBoostRegressor(verbose=0, random_state=42, allow_writing_files=False)
model.fit(X_train, y_train)

# 4. Predict
predictions = model.predict(X_test)

# 5. Metrics
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)

print("\nEvaluation Metrics on Augmented Dataset (10000 samples):")
print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")

# Save model and columns just in case
model.save_model("hba1c_augmented_10000.cbm")
with open("hba1c_augmented_10000_columns.json", "w") as f:
    json.dump(feature_columns, f)

print("\nModel saved to hba1c_augmented_10000.cbm")
