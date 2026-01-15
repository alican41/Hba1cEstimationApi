import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os
import time
import json

class BoostingModelEvaluator:
    def __init__(self, dataset_path, target_column='hba1c'):
        self.dataset_path = dataset_path
        self.target_column = target_column
        self.results = {}
        self.models = {}
        
        self.load_data()
        
    def load_data(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset {self.dataset_path} not found.")
            
        print(f"Loading dataset from {self.dataset_path}...")
        self.df = pd.read_csv(self.dataset_path)
        
        # Identify features
        self.feature_columns = [col for col in self.df.columns if col != self.target_column]
        print(f"Features: {self.feature_columns}")
        
        X = self.df[self.feature_columns]
        y = self.df[self.target_column]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print(f"Training set: {self.X_train.shape}, Test set: {self.X_test.shape}")

    def evaluate_model(self, model, name, training_time):
        predictions = model.predict(self.X_test)
        
        metrics = {
            'R2': r2_score(self.y_test, predictions),
            'MAE': mean_absolute_error(self.y_test, predictions),
            'MSE': mean_squared_error(self.y_test, predictions),
            'RMSE': np.sqrt(mean_squared_error(self.y_test, predictions)),
            'Time': training_time
        }
        
        self.results[name] = metrics
        print(f"{name} Results: R2={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")
        return metrics

    def train_deep_catboost(self):
        name = "Deep_CatBoost"
        print(f"\nTraining {name} (Depth=10)...")
        
        # Depth 10 is considered "deep" for boosting trees
        model = CatBoostRegressor(
            iterations=2000,
            learning_rate=0.05,
            depth=10,
            l2_leaf_reg=3,
            loss_function='RMSE',
            verbose=200,
            random_state=42,
            allow_writing_files=False,
            early_stopping_rounds=50
        )
        
        start_time = time.time()
        model.fit(
            self.X_train, self.y_train, 
            eval_set=(self.X_test, self.y_test),
            use_best_model=True
        )
        training_time = time.time() - start_time
        
        self.evaluate_model(model, name, training_time)
        model.save_model(f"model_output/{name}.cbm")

    def train_deep_xgboost(self):
        name = "Deep_XGBoost"
        print(f"\nTraining {name} (Max_Depth=10)...")
        
        model = XGBRegressor(
            n_estimators=2000,
            learning_rate=0.05,
            max_depth=10,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            early_stopping_rounds=50
        )
        
        start_time = time.time()
        model.fit(
            self.X_train, self.y_train,
            eval_set=[(self.X_test, self.y_test)],
            verbose=200
        )
        training_time = time.time() - start_time
        
        self.evaluate_model(model, name, training_time)
        model.save_model(f"model_output/{name}.json")

    def train_deep_lightgbm(self):
        name = "Deep_LightGBM"
        print(f"\nTraining {name} (Num_Leaves=128, Max_Depth=12)...")
        
        # LightGBM grows leaf-wise, so num_leaves is the main control for complexity
        # Standard is 31, we try 128 for a "deeper" model
        model = LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=128,
            max_depth=12, 
            random_state=42,
            n_jobs=-1
            # early_stopping_rounds is passed in fit() for LGBM sklearn API usually, or in constructor for newer versions.
            # We will use callbacks for new sklearn API compatibility if needed, but standard .fit often supports it.
        )
        
        start_time = time.time()
        try:
            # New sklearn API for LGBM might require callbacks for early stopping
            from lightgbm import early_stopping, log_evaluation
            model.fit(
                self.X_train, self.y_train,
                eval_set=[(self.X_test, self.y_test)],
                eval_metric='rmse',
                callbacks=[early_stopping(50), log_evaluation(200)]
            )
        except:
             # Fallback for older versions
            model.fit(
                self.X_train, self.y_train,
                eval_set=[(self.X_test, self.y_test)],
                eval_metric='rmse',
                early_stopping_rounds=50,
                verbose=200
            )
            
        training_time = time.time() - start_time
        
        self.evaluate_model(model, name, training_time)
        # LGBM save
        model.booster_.save_model(f"model_output/{name}.txt")

    def run_comparison(self):
        os.makedirs("model_output", exist_ok=True)
        
        self.train_deep_catboost()
        self.train_deep_xgboost()
        self.train_deep_lightgbm()
            
        self.print_summary()

    def print_summary(self):
        print("\n\n" + "="*60)
        print(f"{'Model':<20} | {'R2':<8} | {'MAE':<8} | {'RMSE':<8} | {'Time (s)':<8}")
        print("-" * 69)
        
        # Sort by R2 descending
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['R2'], reverse=True)
        
        for name, metrics in sorted_results:
            print(f"{name:<20} | {metrics['R2']:.4f}   | {metrics['MAE']:.4f}   | {metrics['RMSE']:.4f}   | {metrics['Time']:.2f}    ")
        print("="*60 + "\n")

if __name__ == "__main__":
    evaluator = BoostingModelEvaluator('hba1c_augmented_10000.csv')
    evaluator.run_comparison()
