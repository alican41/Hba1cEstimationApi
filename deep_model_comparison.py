import os
# Set environment variables before importing TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Force CPU because the GPU environment (CUDA/XLA) is missing required libraries (ptxas/libdevice)
# This prevents the script from crashing.
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os
import time

class DeepModelEvaluator:
    def __init__(self, dataset_path, target_column='hba1c'):
        self.dataset_path = dataset_path
        self.target_column = target_column
        self.results = {}
        self.scalers = {}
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
        print(f"Target: {self.target_column}")

        # Split data
        X = self.df[self.feature_columns].values
        y = self.df[self.target_column].values
        
        self.X_train_raw, self.X_test_raw, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Normalize Data (Critical for Deep Learning)
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train_raw)
        self.X_test = self.scaler.transform(self.X_test_raw)
        
        self.input_dim = self.X_train.shape[1]
        print(f"Training samples: {self.X_train.shape[0]}, Test samples: {self.X_test.shape[0]}")

    def get_callbacks(self, model_name):
        return [
            callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
            callbacks.ModelCheckpoint(f"model_output/{model_name}.keras", save_best_only=True, monitor='val_loss')
        ]

    def build_deep_mlp(self):
        """A standardized Deep Multi-Layer Perceptron"""
        model = models.Sequential([
            layers.Input(shape=(self.input_dim,)),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='linear')
        ], name="Deep_MLP")
        return model

    def build_resnet_tabular(self):
        """Residual Network adapted for Tabular Data"""
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(128, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        
        # Residual Block 1
        res = x
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Add()([x, res])
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # Residual Block 2
        res = x
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Add()([x, res])
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

        # Output Head
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(1, activation='linear')(x)
        
        return models.Model(inputs=inputs, outputs=outputs, name="ResNet_Tabular")

    def build_densenet_tabular(self):
        """Simplification of DenseNet for tabular data (concatenating features)"""
        inputs = layers.Input(shape=(self.input_dim,))
        
        # Block 1
        x1 = layers.Dense(64, activation='relu')(inputs)
        x1 = layers.BatchNormalization()(x1)
        
        # Concatenate Input + Block 1
        c1 = layers.Concatenate()([inputs, x1])
        
        # Block 2
        x2 = layers.Dense(64, activation='relu')(c1)
        x2 = layers.BatchNormalization()(x2)
        
        # Concatenate Input + Block 1 + Block 2
        c2 = layers.Concatenate()([inputs, x1, x2])
        
        # Block 3
        x3 = layers.Dense(64, activation='relu')(c2)
        
        # Head
        x = layers.Dense(32, activation='relu')(x3)
        outputs = layers.Dense(1, activation='linear')(x)
        
        return models.Model(inputs=inputs, outputs=outputs, name="DenseNet_Tabular")

    def train_model(self, model_builder_func, epochs=200, batch_size=32):
        model = model_builder_func()
        model_name = model.name
        print(f"\nTraining {model_name}...")
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001), 
            loss='mse', 
            metrics=['mae', 'mse']
        )
        
        start_time = time.time()
        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_test, self.y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=self.get_callbacks(model_name),
            verbose=0
        )
        training_time = time.time() - start_time
        
        # Evaluation
        predictions = model.predict(self.X_test, verbose=0).flatten()
        
        metrics = {
            'R2': r2_score(self.y_test, predictions),
            'MAE': mean_absolute_error(self.y_test, predictions),
            'MSE': mean_squared_error(self.y_test, predictions),
            'RMSE': np.sqrt(mean_squared_error(self.y_test, predictions)),
            'Time': training_time
        }
        
        self.results[model_name] = metrics
        print(f"{model_name} Results: R2={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")
        return history

    def run_comparison(self):
        models_to_run = [
            self.build_deep_mlp,
            self.build_resnet_tabular,
            self.build_densenet_tabular
        ]
        
        os.makedirs("model_output", exist_ok=True)
        
        for model_builder in models_to_run:
            self.train_model(model_builder)
            
        self.print_summary()

    def print_summary(self):
        print("\n\n" + "="*50)
        print(f"{'Model':<20} | {'R2':<8} | {'MAE':<8} | {'RMSE':<8} | {'Time (s)':<8}")
        print("-" * 59)
        
        for name, metrics in self.results.items():
            print(f"{name:<20} | {metrics['R2']:.4f}   | {metrics['MAE']:.4f}   | {metrics['RMSE']:.4f}   | {metrics['Time']:.2f}    ")
        print("="*50 + "\n")

if __name__ == "__main__":
    # GPU Check
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPU Detected: {len(gpus)} devices.")
        except RuntimeError as e:
            print(e)
    else:
        print("⚠️ No GPU detected. Running on CPU.")

    evaluator = DeepModelEvaluator('hba1c_augmented_10000.csv')
    evaluator.run_comparison()
