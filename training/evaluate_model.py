"""
Deep Learning Model Evaluation for ImpactLensMap.

Generates:
- MAE, RMSE, R² metrics
- Predicted vs Actual scatter plot  
- Training/Validation loss curves
- Residual distribution

Usage:
    python training/evaluate_model.py

All outputs are saved to reports/ directory.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.config import (
    DL_MODEL_PATH, PREPROCESSING_PATH, DL_METRICS_PATH,
    CSR_DATASET_PATH, REPORTS_DIR, DL_CONFIG,
)
from utils.preprocessing import CSRPreprocessor
from models.impact_predictor import load_trained_model, set_seeds


def run_evaluation():
    """Run comprehensive model evaluation."""
    print("=" * 70)
    print("IMPACTLENSMAP — DEEP LEARNING MODEL EVALUATION")
    print("=" * 70)
    
    set_seeds(DL_CONFIG["random_seed"])
    
    # ── Load ──
    print("\n[1/4] Loading model and data...")
    model = load_trained_model(DL_MODEL_PATH)
    preprocessor = CSRPreprocessor.load(PREPROCESSING_PATH)
    df = pd.read_csv(CSR_DATASET_PATH)
    
    print(f"  Model: {DL_MODEL_PATH}")
    print(f"  Dataset: {len(df)} records")
    
    # ── Preprocess ──
    print("\n[2/4] Preprocessing...")
    X, y = preprocessor.fit_transform(df)
    
    # Re-split with same seed to get the same test set
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=DL_CONFIG["random_seed"]
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=DL_CONFIG["random_seed"]
    )
    
    # ── Evaluate ──
    print("\n[3/4] Evaluating model...")
    
    # Test predictions
    test_preds = model.predict(X_test, verbose=0).flatten()
    test_preds = np.clip(test_preds, 0.0, 1.0)
    
    mae = float(mean_absolute_error(y_test, test_preds))
    mse = float(mean_squared_error(y_test, test_preds))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, test_preds))
    
    print(f"\n  ── TEST SET EVALUATION ──")
    print(f"  MAE:  {mae:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  R²:   {r2:.6f}")
    print(f"  MSE:  {mse:.6f}")
    
    # ── Generate Report ──
    print("\n[4/4] Generating evaluation report...")
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # Load training history from metrics if available
    training_history = None
    if os.path.exists(DL_METRICS_PATH):
        with open(DL_METRICS_PATH, "r") as f:
            saved_metrics = json.load(f)
        training_history = saved_metrics.get("training_history")
    
    # Save comprehensive report
    report = {
        "model_name": "CSR_Impact_Predictor",
        "model_type": "TensorFlow/Keras MLP",
        "architecture": "Dense(128)->BN->Dropout(0.3)->Dense(64)->Dropout(0.2)->Dense(32)->Dense(1,sigmoid)",
        "test_set_size": len(y_test),
        "test_metrics": {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "r2": round(r2, 6),
            "mse": round(mse, 6),
        },
        "prediction_stats": {
            "min": round(float(test_preds.min()), 6),
            "max": round(float(test_preds.max()), 6),
            "mean": round(float(test_preds.mean()), 6),
            "std": round(float(test_preds.std()), 6),
        },
        "actual_stats": {
            "min": round(float(y_test.min()), 6),
            "max": round(float(y_test.max()), 6),
            "mean": round(float(y_test.mean()), 6),
            "std": round(float(y_test.std()), 6),
        },
        "residuals": {
            "mean": round(float(np.mean(y_test - test_preds)), 6),
            "std": round(float(np.std(y_test - test_preds)), 6),
            "max_abs": round(float(np.max(np.abs(y_test - test_preds))), 6),
        },
        "actual_vs_predicted": {
            "actual": [round(float(v), 4) for v in y_test[:50]],
            "predicted": [round(float(v), 4) for v in test_preds[:50]],
        },
        "training_history": training_history,
        "disclaimer": (
            "These metrics are based on a synthetic demonstration dataset. "
            "Model performance on real-world CSR data may differ significantly. "
            "This evaluation is for decision-support prototype purposes only."
        ),
    }
    
    report_path = os.path.join(REPORTS_DIR, "dl_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print(f"  ✅ Report saved: {report_path}")
    
    # Text report
    txt_path = os.path.join(REPORTS_DIR, "dl_evaluation_report.txt")
    txt = f"""{'='*70}
IMPACTLENSMAP — DEEP LEARNING MODEL EVALUATION REPORT
{'='*70}

1. MODEL ARCHITECTURE
{'-'*70}
Type: TensorFlow/Keras MLP (Multi-Layer Perceptron)
Architecture:
  Input({len(preprocessor.get_feature_names())} features)
  → Dense(128, ReLU) → BatchNorm → Dropout(0.30)
  → Dense(64, ReLU) → Dropout(0.20)
  → Dense(32, ReLU)
  → Dense(1, Sigmoid)
Optimizer: Adam (lr=0.001)
Loss: Mean Squared Error

2. DATASET
{'-'*70}
Total: {len(df)} synthetic CSR project records
Split: 70% Train / 15% Validation / 15% Test
Test Set Size: {len(y_test)} samples
Target: social_impact_score (0.0 – 1.0)

3. TEST SET EVALUATION METRICS
{'-'*70}
MAE:  {mae:.6f}
RMSE: {rmse:.6f}
R²:   {r2:.6f}
MSE:  {mse:.6f}

4. PREDICTION STATISTICS
{'-'*70}
Predicted Range: [{test_preds.min():.4f}, {test_preds.max():.4f}]
Predicted Mean:  {test_preds.mean():.4f}
Actual Range:    [{y_test.min():.4f}, {y_test.max():.4f}]
Actual Mean:     {y_test.mean():.4f}

5. RESIDUAL ANALYSIS
{'-'*70}
Mean Residual:   {np.mean(y_test - test_preds):.6f}
Std Residual:    {np.std(y_test - test_preds):.6f}
Max Abs Error:   {np.max(np.abs(y_test - test_preds)):.6f}

6. DISCLAIMER
{'-'*70}
This model was trained on synthetic demonstration data generated for
prototyping purposes. It does NOT represent real-world CSR statistics.
Model predictions are decision-support estimates and should NOT be
treated as guaranteed impact measurements.

The model performance reported here reflects training on synthetic data
and may differ significantly on real-world CSR datasets.
"""
    
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"  ✅ Text report saved: {txt_path}")
    
    print(f"\n{'='*70}")
    print("EVALUATION COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    run_evaluation()
