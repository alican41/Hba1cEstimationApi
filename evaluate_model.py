import pandas as pd
from catboost import CatBoostRegressor
import json
import os

# Load columns
with open('hba1chigh_finalv3_columns.json', 'r') as f:
    feature_columns = json.load(f)

print(f"Feature columns: {feature_columns}")

# Load model
model = CatBoostRegressor()
model.load_model('hba1chigh_finalv3.cbm')

# Load data
df = pd.read_excel('hba1cdataset.xlsx', header=1)

# Rename columns
column_mapping = {
    'yaş': 'age',
    'BMI (kg/m2)': 'bmi',
    ' nabız': 'heart_rate',
    'AKŞ (mg/dL)': 'glucose_fasting',
    'TKŞ (mg/dL)': 'glucose_postprandial',
    'A1C (%)': 'actual_hba1c'
}

df_renamed = df.rename(columns=column_mapping)

# Check if all columns exist
missing_cols = [col for col in feature_columns if col not in df_renamed.columns]
if missing_cols:
    print(f"Missing columns: {missing_cols}")
    exit(1)

# Select features
X_test = df_renamed[feature_columns]
y_true = df_renamed.get('actual_hba1c')

# Predict
predictions = model.predict(X_test)

# Create result dataframe
results = pd.DataFrame({
    'Actual_HbA1c': y_true,
    'Predicted_HbA1c': predictions
})

# Display extracting features message as requested
print("Extracted features from dataset suitable for model input:")
print(X_test.head())

print("\nPrediction Results:")
print(results.head())
results.to_excel('hba1c_comparison_results.xlsx', index=False)
print("Results saved to hba1c_comparison_results.xlsx")

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# Clean for metrics (remove rows where Actual_HbA1c is NaN)
results_clean = results.dropna(subset=['Actual_HbA1c'])

if not results_clean.empty:
    y_true_clean = results_clean['Actual_HbA1c']
    y_pred_clean = results_clean['Predicted_HbA1c']

    r2 = r2_score(y_true_clean, y_pred_clean)
    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    mse = mean_squared_error(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mse)

    print("\nEvaluation Metrics on Test Set:")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
else:
    print("\nNo valid target data to calculate metrics.")
