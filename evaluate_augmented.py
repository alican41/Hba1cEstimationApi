import pandas as pd
from catboost import CatBoostRegressor
import json
import os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# 1. Load model and columns
model_path = 'hba1chigh_finalv3.cbm'
columns_path = 'hba1chigh_finalv3_columns.json'
dataset_path = 'hba1c_augmented_1000.csv'

if not os.path.exists(model_path) or not os.path.exists(dataset_path):
    print("Model or dataset not found.")
    exit(1)

with open(columns_path, 'r') as f:
    feature_columns = json.load(f)

print(f"Loading model from {model_path}")
model = CatBoostRegressor()
model.load_model(model_path)

# 2. Load dataset
print(f"Loading dataset from {dataset_path}")
df = pd.read_csv(dataset_path)

# 3. Prepare features and target
# The augmented dataset already has the correct column names as used in feature extraction logic
# but let's ensure they match the model's feature_columns exact names
X = df[feature_columns]
y_true = df['hba1c']

print("Feature sample:")
print(X.head())

# 4. Predict
predictions = model.predict(X)

# 5. Metrics
r2 = r2_score(y_true, predictions)
mae = mean_absolute_error(y_true, predictions)
mse = mean_squared_error(y_true, predictions)
rmse = np.sqrt(mse)

print("\nEvaluation Metrics on Augmented Dataset (1000 samples):")
print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")

# 6. Save comparison
results = pd.DataFrame({
    'age': df['age'],
    'glucose_fasting': df['glucose_fasting'],
    'Actual_HbA1c': y_true,
    'Predicted_HbA1c': predictions,
    'Difference': y_true - predictions
})

output_file = 'hba1c_augmented_results_1000.xlsx'
results.to_excel(output_file, index=False)
print(f"\nDetailed comparison results saved to {output_file}")
print("\nFirst 5 rows of comparison:")
print(results.head())
