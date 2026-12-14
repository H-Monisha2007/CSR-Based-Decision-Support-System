"""
Deep Learning Model Training Pipeline for ImpactLensMap.

Executes:
1. Load synthetic CSR dataset
2. Preprocess features using CSRPreprocessor
3. Split into 70% train / 15% validation / 15% test
4. Build and train TensorFlow/Keras MLP
5. Evaluate on test set
6. Save model, preprocessor, and metrics

Usage:
    python training/train_model.py

Outputs:
    models/impact_predictor.keras    - Trained Keras model
    models/preprocessing.pkl         - Fitted preprocessing pipeline
    models/dl_model_metrics.json     - Training & evaluation metrics
"""

import os
import sys
import json
import time
import datetime
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Suppress TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.preprocessing import CSRPreprocessor
from models.impact_predictor import (
    build_impact_predictor,
    get_training_callbacks,
    set_seeds,
)
from utils.config import (
    DL_MODEL_PATH, PREPROCESSING_PATH, DL_METRICS_PATH,
    CSR_DATASET_PATH, MODELS_DIR, DL_CONFIG,
)


def evaluate_model(y_true, y_pred):
    """Compute evaluation metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 6),
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6),
    }


def run_training():
    """Execute the full training pipeline."""
    print("=" * 70)
    print("IMPACTLENSMAP — DEEP LEARNING MODEL TRAINING PIPELINE")
    print("=" * 70)
    print()
    
    # Set reproducibility
    SEED = DL_CONFIG["random_seed"]
    set_seeds(SEED)
    
    # ── 1. Load Dataset ──
    print("[1/6] Loading dataset...")
    if not os.path.exists(CSR_DATASET_PATH):
        print(f"  ❌ Dataset not found at: {CSR_DATASET_PATH}")
        print("  Please run: python training/generate_dataset.py")
        sys.exit(1)
    
    df = pd.read_csv(CSR_DATASET_PATH)
    print(f"  Loaded {len(df)} records from {CSR_DATASET_PATH}")
    print(f"  Target: social_impact_score (range: {df['social_impact_score'].min():.4f} – {df['social_impact_score'].max():.4f})")
    
    # ── 2. Preprocess ──
    print("\n[2/6] Preprocessing features...")
    preprocessor = CSRPreprocessor()
    X, y = preprocessor.fit_transform(df)
    
    feature_names = preprocessor.get_feature_names()
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Number of features: {len(feature_names)}")
    print(f"  Features: {', '.join(feature_names[:10])}{'...' if len(feature_names) > 10 else ''}")
    
    # ── 3. Train/Val/Test Split (70/15/15) ──
    print("\n[3/6] Splitting dataset (70% train / 15% val / 15% test)...")
    
    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED
    )
    
    # Second split: 50% of 30% = 15% each for val and test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED
    )
    
    print(f"  Training:   {X_train.shape[0]} samples")
    print(f"  Validation: {X_val.shape[0]} samples")
    print(f"  Test:       {X_test.shape[0]} samples")
    
    # ── 4. Build Model ──
    print("\n[4/6] Building Deep Learning model...")
    input_dim = X_train.shape[1]
    model = build_impact_predictor(input_dim=input_dim, seed=SEED)
    model.summary()
    
    # ── 5. Train Model ──
    print("\n[5/6] Training model...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    training_callbacks = get_training_callbacks(
        model_path=DL_MODEL_PATH,
        early_stopping_patience=DL_CONFIG["early_stopping_patience"],
        reduce_lr_patience=DL_CONFIG["reduce_lr_patience"],
        reduce_lr_factor=DL_CONFIG["reduce_lr_factor"],
    )
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=DL_CONFIG["epochs"],
        batch_size=DL_CONFIG["batch_size"],
        callbacks=training_callbacks,
        verbose=1,
    )
    
    training_time = round(time.time() - start_time, 2)
    print(f"\n  Training completed in {training_time}s")
    print(f"  Epochs trained: {len(history.history['loss'])}")
    
    # ── 6. Evaluate on Test Set ──
    print("\n[6/6] Evaluating on test set...")
    test_preds = model.predict(X_test, verbose=0).flatten()
    test_preds = np.clip(test_preds, 0.0, 1.0)
    
    test_metrics = evaluate_model(y_test, test_preds)
    
    print(f"\n  ── TEST SET RESULTS ──")
    print(f"  MAE:  {test_metrics['mae']:.6f}")
    print(f"  RMSE: {test_metrics['rmse']:.6f}")
    print(f"  R²:   {test_metrics['r2']:.6f}")
    
    # Also evaluate on validation
    val_preds = model.predict(X_val, verbose=0).flatten()
    val_preds = np.clip(val_preds, 0.0, 1.0)
    val_metrics = evaluate_model(y_val, val_preds)
    
    # Training set evaluation (for reference)
    train_preds = model.predict(X_train, verbose=0).flatten()
    train_preds = np.clip(train_preds, 0.0, 1.0)
    train_metrics = evaluate_model(y_train, train_preds)
    
    # ── Save Artifacts ──
    print("\n  Saving artifacts...")
    
    # Save model (already saved by ModelCheckpoint, but ensure final version)
    model.save(DL_MODEL_PATH)
    print(f"  ✅ Model saved: {DL_MODEL_PATH}")
    
    # Save preprocessor
    preprocessor.save(PREPROCESSING_PATH)
    print(f"  ✅ Preprocessor saved: {PREPROCESSING_PATH}")
    
    # Save metrics
    metrics = {
        "model_name": "CSR_Impact_Predictor",
        "model_type": "TensorFlow/Keras MLP",
        "architecture": "Dense(128,ReLU)->BN->Dropout(0.3)->Dense(64,ReLU)->Dropout(0.2)->Dense(32,ReLU)->Dense(1,Sigmoid)",
        "optimizer": "Adam",
        "loss_function": "Mean Squared Error",
        "target_variable": "social_impact_score",
        "target_range": "0.0 – 1.0",
        "dataset_size": len(df),
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "feature_count": input_dim,
        "feature_names": feature_names,
        "split_ratio": "70/15/15",
        "random_seed": SEED,
        "epochs_trained": len(history.history["loss"]),
        "max_epochs": DL_CONFIG["epochs"],
        "batch_size": DL_CONFIG["batch_size"],
        "training_time_seconds": training_time,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_history": {
            "loss": [round(float(v), 6) for v in history.history["loss"]],
            "val_loss": [round(float(v), 6) for v in history.history["val_loss"]],
            "mae": [round(float(v), 6) for v in history.history["mae"]],
            "val_mae": [round(float(v), 6) for v in history.history["val_mae"]],
        },
        "prediction_range_test": [
            round(float(test_preds.min()), 6),
            round(float(test_preds.max()), 6),
        ],
        "training_timestamp": datetime.datetime.now().isoformat(),
        "disclaimer": "Model trained on synthetic demonstration data. Predictions are decision-support estimates, not guaranteed outcomes.",
    }
    
    with open(DL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"  ✅ Metrics saved: {DL_METRICS_PATH}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"\n  Model:        {DL_MODEL_PATH}")
    print(f"  Preprocessor: {PREPROCESSING_PATH}")
    print(f"  Metrics:      {DL_METRICS_PATH}")
    print(f"\n  Test MAE:  {test_metrics['mae']:.6f}")
    print(f"  Test RMSE: {test_metrics['rmse']:.6f}")
    print(f"  Test R²:   {test_metrics['r2']:.6f}")
    
    return metrics


if __name__ == "__main__":
    run_training()
