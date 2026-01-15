import pandas as pd
import numpy as np
import tensorflow as tf
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
import os

# Set env for TF
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

DO_SCALING = True
THRESHOLD = 6.5 # Diagnosis threshold for Diabetes

def load_and_prep_data(filepath='hba1c_augmented_10000.csv'):
    df = pd.read_csv(filepath)
    feature_cols = ['age', 'bmi', 'heart_rate', 'glucose_fasting', 'glucose_postprandial']
    target_col = 'hba1c'
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_test, X_test_scaled, y_test

def get_classification_metrics(y_true, y_pred_regression, threshold=6.5):
    # Convert regression to binary classification
    y_true_binary = (y_true >= threshold).astype(int)
    y_pred_binary = (y_pred_regression >= threshold).astype(int)
    
    acc = accuracy_score(y_true_binary, y_pred_binary)
    f1 = f1_score(y_true_binary, y_pred_binary)
    rec = recall_score(y_true_binary, y_pred_binary)
    prec = precision_score(y_true_binary, y_pred_binary)
    
    cm = confusion_matrix(y_true_binary, y_pred_binary)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        "Accuracy": acc,
        "F1 Score": f1,
        "Recall": rec,
        "Precision": prec,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    }

def main():
    print(f"Loading data and models for Classification Evaluation (Threshold >= {THRESHOLD})...")
    
    # 1. Get Data (We need X_test_scaled for Neural Nets, X_test (raw) for Boosting preferably, 
    # but Boosting handles scaled fine too usually, let's use appropriate ones if possible)
    # The deep_model_comparison used scaled data.
    # The boosting_model_comparison used raw data.
    # The advanced_model_comparison used scaled data for Transformer.
    
    X_test_raw, X_test_scaled, y_test = load_and_prep_data()
    
    results = {}
    
    # 2. Evaluate Tabular Transformer (Best so far)
    try:
        path = "model_output/tabular_transformer.keras"
        if os.path.exists(path):
            print(f"Evaluating {path}...")
            model = tf.keras.models.load_model(path)
            preds = model.predict(X_test_scaled, verbose=0).flatten()
            results["TabularTransformer"] = get_classification_metrics(y_test, preds, THRESHOLD)
    except Exception as e:
        print(f"Failed to load TabularTransformer: {e}")

    # 3. Evaluate ResNet Tabular
    try:
        path = "model_output/ResNet_Tabular.keras"
        if os.path.exists(path):
            print(f"Evaluating {path}...")
            model = tf.keras.models.load_model(path)
            preds = model.predict(X_test_scaled, verbose=0).flatten()
            results["ResNet_Tabular"] = get_classification_metrics(y_test, preds, THRESHOLD)
    except Exception as e:
        print(f"Failed to load ResNet_Tabular: {e}")
        
    # 4. Evaluate Deep CatBoost
    try:
        path = "model_output/Deep_CatBoost.cbm"
        if os.path.exists(path):
            print(f"Evaluating {path}...")
            model = CatBoostRegressor()
            model.load_model(path)
            # Boosting model in comparison was trained on RAW split (metric check from boosting_model_comparison.py needed?)
            # boosting_model_comparison.py used train_test_split(random_state=42) on RAW data. 
            # So X_test_raw is the correct set.
            preds = model.predict(X_test_raw)
            results["Deep_CatBoost"] = get_classification_metrics(y_test, preds, THRESHOLD)
    except Exception as e:
        print(f"Failed to load Deep_CatBoost: {e}")


    # 5. Print Comparison Table
    print("\n\n" + "="*85)
    print(f"{'Model':<20} | {'Accuracy':<10} | {'F1 Score':<10} | {'Recall':<10} | {'Precision':<10}")
    print("-" * 85)
    
    for name, m in results.items():
        print(f"{name:<20} | {m['Accuracy']:.4f}     | {m['F1 Score']:.4f}     | {m['Recall']:.4f}     | {m['Precision']:.4f}    ")
    print("="*85)
    
    print(f"\n* Threshold for Positive Class (Diabetes): HbA1c >= {THRESHOLD}")
    print("* Note: Recall is critical for medical diagnosis to minimize False Negatives.")

if __name__ == "__main__":
    main()
