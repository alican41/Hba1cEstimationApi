import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
import os
import time

# Environmental settings for stability
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Force CPU to avoid earlier crashes

class AdvancedModelEvaluator:
    def __init__(self, dataset_path, target_column='hba1c'):
        self.dataset_path = dataset_path
        self.target_column = target_column
        self.results = {}
        
        self.load_data()
        
    def load_data(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset {self.dataset_path} not found.")
            
        print(f"Loading dataset from {self.dataset_path}...")
        self.df = pd.read_csv(self.dataset_path)
        self.feature_columns = [col for col in self.df.columns if col != self.target_column]
        
        X = self.df[self.feature_columns].values
        y = self.df[self.target_column].values
        
        # Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Standard Scaler (Important for Neural Nets, less so for Trees but good practice)
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        self.input_dim = self.X_train.shape[1]
        print(f"Features: {self.feature_columns}")

    def evaluate(self, y_true, y_pred, name, time_taken):
        metrics = {
            'R2': r2_score(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'Time': time_taken
        }
        self.results[name] = metrics
        print(f"{name} Results: R2={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")

    # ==================================================================================
    # MODEL 1: Tabular Transformer (Simplified FT-Transformer)
    # ==================================================================================
    def build_transformer_model(self, embedding_dim=32, depth=3, heads=4):
        inputs = layers.Input(shape=(self.input_dim,))
        
        # Feature Tokenizer (Linear Embeddings for Continuous Features)
        # We transform (batch, n_features) -> (batch, n_features, embedding_dim)
        # In Keras, we can do this by using a Reshape and then applying a Dense layer per feature, 
        # or simpler: a single Dense layer mapped to (n_features * embedding_dim) and reshaped.
        # However, FT-Transformer technically uses separate weights for each feature.
        # Approximating with a shared projection for simplicity mixed with feature bias can work, 
        # but let's try a cleaner approach using a custom layer logic or just reshaping.
        
        # Simple approach: Project all features to a high dim space, then reshape
        x = layers.Dense(self.input_dim * embedding_dim)(inputs)
        x = layers.Reshape((self.input_dim, embedding_dim))(x)
        
        # Transformer Blocks
        for _ in range(depth):
            # Attention
            attn_output = layers.MultiHeadAttention(num_heads=heads, key_dim=embedding_dim)(x, x)
            x = layers.Add()([x, attn_output])
            x = layers.LayerNormalization()(x)
            
            # Feed Forward
            ffn_output = layers.Dense(embedding_dim * 2, activation='relu')(x)
            ffn_output = layers.Dense(embedding_dim)(ffn_output)
            x = layers.Add()([x, ffn_output])
            x = layers.LayerNormalization()(x)
        
        # Output Head
        x = layers.Flatten()(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        outputs = layers.Dense(1)(x)
        
        return models.Model(inputs=inputs, outputs=outputs, name="TabularTransformer")

    def run_transformer(self):
        print("\nTraining Tabular Transformer (Deep Learning SOTA approach)...")
        model = self.build_transformer_model()
        model.compile(optimizer=optimizers.Adam(1e-3), loss='mse')
        
        start = time.time()
        model.fit(
            self.X_train_scaled, self.y_train,
            validation_data=(self.X_test_scaled, self.y_test),
            epochs=100,
            batch_size=64,
            callbacks=[
                callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(patience=5)
            ],
            verbose=0
        )
        training_time = time.time() - start
        
        preds = model.predict(self.X_test_scaled, verbose=0).flatten()
        self.evaluate(self.y_test, preds, "TabularTransformer", training_time)
        model.save("model_output/tabular_transformer.keras")

    # ==================================================================================
    # MODEL 2: Stacking Ensemble (The "Kaggle Winner" approach)
    # ==================================================================================
    def run_stacking_ensemble(self):
        print("\nTraining Stacking Ensemble (CatBoost + XGBoost + RF + Ridge)...")
        
        # Base estimators
        estimators = [
            ('cat', CatBoostRegressor(verbose=0, depth=6, random_state=42, allow_writing_files=False)),
            ('xgb', XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, n_jobs=-1, random_state=42)),
            ('rf', RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42))
        ]
        
        # Meta learner
        final_estimator = RidgeCV()
        
        stacking_regressor = StackingRegressor(
            estimators=estimators,
            final_estimator=final_estimator,
            n_jobs=-1,
            passthrough=False # Meta learner only sees predictions of base models
        )
        
        start = time.time()
        stacking_regressor.fit(self.X_train, self.y_train) # Tree models handle raw data well
        training_time = time.time() - start
        
        preds = stacking_regressor.predict(self.X_test)
        self.evaluate(self.y_test, preds, "StackingEnsemble", training_time)
        
        # Cannot easily save complex sklearn stacking object to a single file comparable to keras/cbm
        # but we can pickle it if needed. For now just evaluation.

    def run_comparison(self):
        os.makedirs("model_output", exist_ok=True)
        self.run_transformer()
        self.run_stacking_ensemble()
        self.print_summary()

    def print_summary(self):
        print("\n\n" + "="*60)
        print(f"{'Model':<20} | {'R2':<8} | {'MAE':<8} | {'RMSE':<8} | {'Time (s)':<8}")
        print("-" * 69)
        
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['R2'], reverse=True)
        for name, metrics in sorted_results:
            print(f"{name:<20} | {metrics['R2']:.4f}   | {metrics['MAE']:.4f}   | {metrics['RMSE']:.4f}   | {metrics['Time']:.2f}    ")
        print("="*60 + "\n")

if __name__ == "__main__":
    evaluator = AdvancedModelEvaluator('hba1c_augmented_10000.csv')
    evaluator.run_comparison()
