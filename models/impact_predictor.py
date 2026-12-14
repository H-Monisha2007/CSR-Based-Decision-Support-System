"""
Deep Learning Impact Predictor for ImpactLensMap.

Architecture:
    Input Features
        ↓
    Dense(128, ReLU)
        ↓
    BatchNormalization
        ↓
    Dropout(0.30)
        ↓
    Dense(64, ReLU)
        ↓
    Dropout(0.20)
        ↓
    Dense(32, ReLU)
        ↓
    Dense(1, Sigmoid)

The sigmoid output represents: Predicted Impact Score (0–1)

Optimizer: Adam
Loss: Mean Squared Error
Metrics: MAE

This model predicts the expected social impact of a CSR project
based on structured tabular features.

IMPORTANT: This is a genuinely trained neural network, not a simple 
weighted formula labeled as "Deep Learning".
"""

import os
import numpy as np

# Suppress TF warnings for cleaner output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks


def set_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_impact_predictor(input_dim: int, seed: int = 42) -> keras.Model:
    """
    Build the TensorFlow/Keras MLP for CSR impact prediction.
    
    Architecture matches the specification:
    - Dense(128, ReLU) → BatchNorm → Dropout(0.30)
    - Dense(64, ReLU) → Dropout(0.20)
    - Dense(32, ReLU)
    - Dense(1, Sigmoid)
    
    Parameters:
        input_dim: Number of input features
        seed: Random seed for weight initialization
        
    Returns:
        Compiled Keras Model
    """
    initializer = keras.initializers.GlorotUniform(seed=seed)
    
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(input_dim,), name="input_features"),
        
        # Hidden Layer 1
        layers.Dense(128, activation="relu", kernel_initializer=initializer, name="dense_128"),
        layers.BatchNormalization(name="bn_1"),
        layers.Dropout(0.30, seed=seed, name="dropout_030"),
        
        # Hidden Layer 2
        layers.Dense(64, activation="relu", kernel_initializer=initializer, name="dense_64"),
        layers.Dropout(0.20, seed=seed + 1, name="dropout_020"),
        
        # Hidden Layer 3
        layers.Dense(32, activation="relu", kernel_initializer=initializer, name="dense_32"),
        
        # Output Layer
        layers.Dense(1, activation="sigmoid", kernel_initializer=initializer, name="impact_output"),
    ], name="CSR_Impact_Predictor")
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
        ]
    )
    
    return model


def get_training_callbacks(
    model_path: str,
    early_stopping_patience: int = 20,
    reduce_lr_patience: int = 10,
    reduce_lr_factor: float = 0.5,
) -> list:
    """
    Get standard training callbacks.
    
    Returns:
        List of Keras callbacks: [EarlyStopping, ReduceLROnPlateau, ModelCheckpoint]
    """
    return [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]


def load_trained_model(model_path: str) -> keras.Model:
    """
    Load a trained Keras model from disk.
    
    Parameters:
        model_path: Path to .keras model file
        
    Returns:
        Loaded Keras model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}\n"
            "Please train the model first:\n"
            "  python training/generate_dataset.py\n"
            "  python training/train_model.py"
        )
    
    model = keras.models.load_model(model_path)
    return model


def predict_impact(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """
    Run inference on preprocessed features.
    
    Parameters:
        model: Trained Keras model
        X: Preprocessed feature array (n_samples, n_features)
        
    Returns:
        Predicted impact scores clipped to [0, 1]
    """
    predictions = model.predict(X, verbose=0)
    # Ensure output is flat array
    predictions = predictions.flatten()
    # Clip to valid range
    predictions = np.clip(predictions, 0.0, 1.0)
    return predictions
