import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.mixture import GaussianMixture
import os

# 1. Load Data
dataset_path = 'hba1cdataset.xlsx'
if not os.path.exists(dataset_path):
    print(f"Error: {dataset_path} not found.")
    exit(1)

print("Loading dataset...")
df = pd.read_excel(dataset_path, header=1)

# 2. Rename and Select Columns
column_mapping = {
    'yaş': 'age',
    'BMI (kg/m2)': 'bmi',
    ' nabız': 'heart_rate',
    'AKŞ (mg/dL)': 'glucose_fasting',
    'TKŞ (mg/dL)': 'glucose_postprandial',
    'A1C (%)': 'hba1c'
}

df_renamed = df.rename(columns=column_mapping)
columns_to_keep = ['age', 'bmi', 'heart_rate', 'glucose_fasting', 'glucose_postprandial', 'hba1c']

# Check if columns exist
missing_cols = [col for col in columns_to_keep if col not in df_renamed.columns]
if missing_cols:
    print(f"Error: Missing columns {missing_cols}")
    exit(1)

data = df_renamed[columns_to_keep]
print(f"Original data shape: {data.shape}")

# 3. Impute Missing Values
print("Imputing missing values...")
imputer = IterativeImputer(max_iter=10, random_state=42)
data_imputed_array = imputer.fit_transform(data)
data_imputed = pd.DataFrame(data_imputed_array, columns=columns_to_keep)

# Check bounds after imputation
data_imputed[data_imputed < 0] = 0
print("Imputation complete.")

# 4. Generate Synthetic Data
target_count = 10000
current_count = len(data_imputed)

if current_count < target_count:
    print(f"Generating synthetic data to reach {target_count} rows...")
    
    # Fit GMM
    n_components = 5 
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
    gmm.fit(data_imputed)
    
    n_samples_needed = target_count - current_count
    synthetic_data_array, _ = gmm.sample(n_samples_needed)
    synthetic_data = pd.DataFrame(synthetic_data_array, columns=columns_to_keep)
    
    # Post-process synthetic data
    synthetic_data['age'] = synthetic_data['age'].clip(lower=0)
    synthetic_data['bmi'] = synthetic_data['bmi'].clip(lower=10)
    synthetic_data['heart_rate'] = synthetic_data['heart_rate'].clip(lower=30)
    synthetic_data['glucose_fasting'] = synthetic_data['glucose_fasting'].clip(lower=50)
    synthetic_data['glucose_postprandial'] = synthetic_data['glucose_postprandial'].clip(lower=50)
    synthetic_data['hba1c'] = synthetic_data['hba1c'].clip(lower=3.0)

    # Combine
    final_data = pd.concat([data_imputed, synthetic_data], ignore_index=True)
else:
    print("Dataset already has enough rows.")
    final_data = data_imputed

print(f"Final data shape: {final_data.shape}")

# 5. Save to CSV
output_filename = 'hba1c_augmented_10000.csv'
final_data.to_csv(output_filename, index=False)
print(f"Saved augmented dataset to {output_filename}")
