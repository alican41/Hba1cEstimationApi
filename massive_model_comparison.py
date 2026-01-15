import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score, f1_score, recall_score, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time

# Env settings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Use CPU

class MassiveModelBenchmark:
    def __init__(self, dataset_path, target_column='hba1c', threshold=6.5):
        self.dataset_path = dataset_path
        self.target_column = target_column
        self.threshold = threshold
        self.results = []
        
        self.setup_data()
        
    def setup_data(self):
        print(f"Loading {self.dataset_path}...")
        df = pd.read_csv(self.dataset_path)
        feature_cols = [c for c in df.columns if c != self.target_column]
        
        X = df[feature_cols].values
        y = df[self.target_column].values
        
        self.input_dim = X.shape[1]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scaling is crucial for Deep Learning
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Train size: {self.X_train_scaled.shape}, Test size: {self.X_test_scaled.shape}")

    def get_callbacks(self, name):
        return [
            callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            # callbacks.ModelCheckpoint(f"model_output/bench_{name}.keras", save_best_only=True) # Skip saving to save time/space
        ]

    # ========================== MODEL DEFINITIONS ==========================
    
    def model_mlp_baseline(self):
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(128, activation='relu')(inputs)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dense(32, activation='relu')(x)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="Adjusted_MLP")

    def model_deep_mlp(self):
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(256, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="Deep_MLP")

    def model_resnet(self):
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(128, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        
        # Block 1
        res = x
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Add()([x, res])
        
        # Block 2
        res = x
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Add()([x, res])
        
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="ResNet")

    def model_densenet(self):
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(64, activation='relu')(inputs)
        
        c1 = layers.Concatenate()([inputs, x])
        x = layers.Dense(64, activation='relu')(c1)
        
        c2 = layers.Concatenate()([inputs, x, c1])
        x = layers.Dense(64, activation='relu')(c2)
        
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="DenseNet")

    def model_snn(self):
        # Self-Normalizing Neural Network
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(256, activation='selu', kernel_initializer='lecun_normal')(inputs)
        x = layers.AlphaDropout(0.1)(x)
        x = layers.Dense(128, activation='selu', kernel_initializer='lecun_normal')(x)
        x = layers.AlphaDropout(0.1)(x)
        x = layers.Dense(64, activation='selu', kernel_initializer='lecun_normal')(x)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="SNN_SELU")

    def model_wide_deep(self):
        inputs = layers.Input(shape=(self.input_dim,))
        
        # Deep path
        deep = layers.Dense(128, activation='relu')(inputs)
        deep = layers.Dense(64, activation='relu')(deep)
        
        # Wide path (Linear connection directly from inputs)
        wide = inputs
        
        merged = layers.Concatenate()([wide, deep])
        outputs = layers.Dense(1)(merged)
        return models.Model(inputs, outputs, name="Wide_and_Deep")

    def model_bottleneck(self):
        inputs = layers.Input(shape=(self.input_dim,))
        # Expand
        x = layers.Dense(256, activation='relu')(inputs)
        # Squeeze (Bottleneck)
        x = layers.Dense(16, activation='relu')(x) 
        # Expand
        x = layers.Dense(128, activation='relu')(x)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="Bottleneck_MLP")

    def model_transformer(self):
        inputs = layers.Input(shape=(self.input_dim,))
        # Embedding projection
        x = layers.Dense(32 * self.input_dim)(inputs)
        x = layers.Reshape((self.input_dim, 32))(x)
        
        # Simple Transformer Block
        att = layers.MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
        x = layers.Add()([x, att])
        x = layers.LayerNormalization()(x)
        
        ffn = layers.Dense(64, activation='relu')(x)
        ffn = layers.Dense(32)(ffn)
        x = layers.Add()([x, ffn])
        x = layers.LayerNormalization()(x)
        
        x = layers.Flatten()(x)
        x = layers.Dense(64, activation='relu')(x)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="Transformer_Lite")

    def model_dcn(self):
        # Deep & Cross Network Approximation
        inputs = layers.Input(shape=(self.input_dim,))
        
        # Cross Network (Approximated simply with explicit interactions layer logic)
        # x_0 * x_l * w + b + x_l
        # Hard to implement efficiently in Keras functional API without custom layer class
        # We will use a "Parallel" architecture instead
        
        x1 = layers.Dense(128, activation='relu')(inputs)
        x2 = layers.Dense(128, activation='tanh')(inputs) # Tanh for different feature extraction
        
        merged = layers.Concatenate()([x1, x2])
        x = layers.Dense(64, activation='relu')(merged)
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="Parallel_Streams")

    def model_bi_net(self):
        # Network with regularizer and varying activations
        inputs = layers.Input(shape=(self.input_dim,))
        
        x = layers.Dense(128, activation='swish')(inputs) # Swish activation
        x = layers.BatchNormalization()(x)
        x = layers.Dense(128, activation='sigmoid')(x) # Sigmoid in hidden layer (unusual but testing variety)
        x = layers.Dense(64, activation='swish')(x)
        
        outputs = layers.Dense(1)(x)
        return models.Model(inputs, outputs, name="Swish_Net")

    # ========================== EXECUTION ==========================

    def train_and_eval(self):
        models_list = [
            self.model_mlp_baseline,
            self.model_deep_mlp,
            self.model_resnet,
            self.model_densenet,
            self.model_snn,
            self.model_wide_deep,
            self.model_bottleneck,
            self.model_transformer,
            self.model_dcn,
            self.model_bi_net
        ]
        
        for model_func in models_list:
            model = model_func()
            name = model.name
            print(f"\nTraining {name}...")
            
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            start_time = time.time()
            model.fit(
                self.X_train_scaled, self.y_train,
                validation_data=(self.X_test_scaled, self.y_test),
                epochs=50, # Sufficient for 100k data convergence usually
                batch_size=128, # Larger batch size for speed
                callbacks=self.get_callbacks(name),
                verbose=0
            )
            train_time = time.time() - start_time
            
            # Predictions
            preds = model.predict(self.X_test_scaled, verbose=0).flatten()
            
            # Metrics
            regression_metrics = {
                'R2': r2_score(self.y_test, preds),
                'MAE': mean_absolute_error(self.y_test, preds),
                'RMSE': np.sqrt(mean_squared_error(self.y_test, preds))
            }
            
            # Classification Metrics
            y_bin = (self.y_test >= self.threshold).astype(int)
            p_bin = (preds >= self.threshold).astype(int)
            
            class_metrics = {
                'Accuracy': accuracy_score(y_bin, p_bin),
                'F1': f1_score(y_bin, p_bin),
                'Recall': recall_score(y_bin, p_bin),
                'Precision': precision_score(y_bin, p_bin)
            }
            
            res = {'Model': name, 'TrainTime': train_time}
            res.update(regression_metrics)
            res.update(class_metrics)
            self.results.append(res)
            
            print(f"Done. R2: {res['R2']:.4f}, Recall: {res['Recall']:.4f}")

    def generate_report(self):
        os.makedirs("benchmark_output", exist_ok=True)
        df_res = pd.DataFrame(self.results)
        df_res.to_csv("benchmark_output/all_metrics.csv", index=False)
        
        # 1. Comparison Table Saved as CSV (User asked for table)
        print("\nTOP 3 Models by R2:")
        print(df_res.sort_values(by='R2', ascending=False).head(3))
        
        # 2. Graphs
        metrics_to_plot = ['R2', 'MAE', 'RMSE', 'Accuracy', 'F1', 'Recall']
        
        plt.figure(figsize=(20, 15))
        for i, metric in enumerate(metrics_to_plot):
            plt.subplot(3, 2, i+1)
            sns.barplot(data=df_res, y='Model', x=metric, palette='viridis', orient='h')
            plt.title(f'{metric} Comparison')
            plt.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("benchmark_output/metrics_charts.png")
        print("\nSaved charts to benchmark_output/metrics_charts.png")

        # 3. Create a rendered table image
        plt.figure(figsize=(16, 6))
        plt.axis('off')
        
        # Select columns to display
        display_cols = ['Model', 'R2', 'MAE', 'RMSE', 'Accuracy', 'Recall', 'F1']
        cell_text = []
        for row in df_res.sort_values(by='R2', ascending=False).to_dict('records'):
            row_data = [row['Model']] + [f"{row[c]:.4f}" for c in display_cols[1:]]
            cell_text.append(row_data)
            
        table = plt.table(cellText=cell_text, colLabels=display_cols, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        plt.title("Model Performance Leaderboard (100k Dataset)", pad=20)
        plt.savefig("benchmark_output/leaderboard_table.png")
        print("Saved leaderboard to benchmark_output/leaderboard_table.png")

if __name__ == "__main__":
    benchmark = MassiveModelBenchmark('hba1c_augmented_100000.csv')
    benchmark.train_and_eval()
    benchmark.generate_report()
