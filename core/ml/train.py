"""
Model Training & Evaluation Pipeline for ImpactLens AI — CSR Portfolio Optimizer.

Executes:
1. Historical dataset loading & leakage verification
2. Preprocessing & feature engineering
3. 80/20 Train-Test split (seed 42)
4. 5-Fold Cross-Validation on Training set across 3 candidate models:
   - Random Forest Regressor
   - XGBoost Regressor
   - CatBoost Regressor
5. Selection of best model based on lowest CV RMSE & MAE
6. Final evaluation of selected model on untouched 20% test set
7. Model saving to models/csr_impact_model.pkl & models/model_metadata.json
8. Detailed evaluation report generation to reports/ml_evaluation_report.txt & json
"""

import os
import json
import time
import datetime
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from core.ml.data_loader import load_historical_data
from core.ml.features import extract_features, LEAKAGE_COLUMNS

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "reports")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def evaluate_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def run_training_pipeline():
    print("=" * 60)
    print("IMPACTLENS AI — CSR ML MODEL TRAINING & VALIDATION PIPELINE")
    print("=" * 60)

    # 1. Load historical dataset
    df_raw = load_historical_data()
    total_records = len(df_raw)
    print(f"Loaded Historical Dataset: {total_records} records.")

    # Verify leakage columns removal
    print(f"Intentionally excluded post-project leakage features: {LEAKAGE_COLUMNS}")

    # Extract target
    y = df_raw["impact_score"].values

    # Extract feature matrix X and feature names
    X, feature_names = extract_features(df_raw)
    feature_count = len(feature_names)
    print(f"Engineered Feature Matrix X shape: {X.shape} ({feature_count} features)")

    # 2. 80/20 Train-Test Split (fixed seed 42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Train set size: {len(X_train)} | Test set size: {len(X_test)}")

    # 3. Define 5-Fold Cross-Validation on Training set (80% portion only)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.08, random_state=42, n_jobs=-1),
        "CatBoost": CatBoostRegressor(iterations=150, learning_rate=0.08, verbose=0, random_seed=42)
    }

    cv_results = {}

    print("\nExecuting 5-Fold Cross-Validation on Training Set...")
    print("-" * 60)

    for name, model_instance in candidates.items():
        fold_maes = []
        fold_rmses = []
        fold_r2s = []

        start_time = time.time()

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
            X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
            X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]

            # Fit candidate model on fold
            model_instance.fit(X_tr, y_tr)

            # Predict on validation fold
            preds_val = model_instance.predict(X_val)

            m = evaluate_metrics(y_val, preds_val)
            fold_maes.append(m["mae"])
            fold_rmses.append(m["rmse"])
            fold_r2s.append(m["r2"])

        elapsed = time.time() - start_time

        avg_mae = float(np.mean(fold_maes))
        avg_rmse = float(np.mean(fold_rmses))
        avg_r2 = float(np.mean(fold_r2s))

        cv_results[name] = {
            "cv_mae": round(avg_mae, 4),
            "cv_rmse": round(avg_rmse, 4),
            "cv_r2": round(avg_r2, 4),
            "training_time_sec": round(elapsed, 2)
        }

        print(f"[{name:15s}] 5-Fold CV MAE: {avg_mae:.4f} | RMSE: {avg_rmse:.4f} | R²: {avg_r2:.4f} (took {elapsed:.2f}s)")

    # 4. Model Selection Rule:
    # Primary: lowest CV RMSE, Secondary: lowest CV MAE, Tertiary: highest CV R2
    best_model_name = min(
        cv_results.keys(),
        key=lambda k: (cv_results[k]["cv_rmse"], cv_results[k]["cv_mae"], -cv_results[k]["cv_r2"])
    )

    print("\n" + "=" * 60)
    print(f"SELECTED BEST MODEL: {best_model_name}")
    print(f"Selection Reason: Lowest CV RMSE ({cv_results[best_model_name]['cv_rmse']:.4f}) and MAE ({cv_results[best_model_name]['cv_mae']:.4f}) across 5-fold CV.")
    print("=" * 60)

    # 5. Fit Selected Best Model on FULL Training Set (80%)
    best_model = candidates[best_model_name]
    best_model.fit(X_train, y_train)

    # 6. Final Evaluation on Untouched 20% Test Set
    test_preds = best_model.predict(X_test)
    test_metrics = evaluate_metrics(y_test, test_preds)

    print(f"\nFinal Test Set Results ({best_model_name} on untouched 20% Test Set):")
    print(f"  • Test MAE:  {test_metrics['mae']:.4f}")
    print(f"  • Test RMSE: {test_metrics['rmse']:.4f}")
    print(f"  • Test R²:   {test_metrics['r2']:.4f}")

    # Extract feature importances
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        fi_dict = dict(zip(feature_names, [round(float(v), 4) for v in importances]))
        fi_sorted = dict(sorted(fi_dict.items(), key=lambda x: x[1], reverse=True))
    else:
        fi_sorted = {}

    # 7. Model Saving
    model_save_path = os.path.join(MODELS_DIR, "csr_impact_model.pkl")
    save_obj = {
        "model": best_model,
        "feature_names": feature_names,
        "selected_model_name": best_model_name,
        "feature_importances": fi_sorted
    }
    joblib.dump(save_obj, model_save_path)
    print(f"\nSaved trained model artifact to: {model_save_path}")

    # Save model metadata
    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    metadata = {
        "selected_model": best_model_name,
        "target": "impact_score",
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "feature_count": feature_count,
        "feature_names": feature_names,
        "removed_leakage_features": LEAKAGE_COLUMNS,
        "validation_method": "80/20 split + 5-fold cross-validation",
        "cross_validation_results": cv_results,
        "test_set_results": test_metrics,
        "training_timestamp": datetime.datetime.now().isoformat()
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved metadata to: {metadata_path}")

    # 8. Report Generation (Part 18)
    report_data = {
        "dataset_size": total_records,
        "training_size": len(X_train),
        "test_size": len(X_test),
        "target": "impact_score",
        "feature_count": feature_count,
        "final_feature_list": feature_names,
        "removed_leakage_features": LEAKAGE_COLUMNS,
        "cross_validation_results": cv_results,
        "test_metrics": test_metrics,
        "selected_model": best_model_name,
        "feature_importance_top_10": dict(list(fi_sorted.items())[:10]),
        "prediction_range": [float(np.min(test_preds)), float(np.max(test_preds))]
    }

    # Save JSON report
    report_json_path = os.path.join(REPORTS_DIR, "ml_evaluation_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)

    # Save Human Readable TXT Report
    report_txt_path = os.path.join(REPORTS_DIR, "ml_evaluation_report.txt")
    txt_content = f"""======================================================================
IMPACTLENS AI — CSR IMPACT PREDICTION ML EVALUATION REPORT
======================================================================
Generated At: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

1. DATASET SUMMARY
----------------------------------------------------------------------
Total Dataset Size: {total_records} rows
Training Set Size (80%): {len(X_train)} rows
Test Set Size (20%): {len(X_test)} rows
Target Variable: impact_score (Range: 0 - 100)

2. DATA LEAKAGE PREVENTION
----------------------------------------------------------------------
Intentionally Excluded Post-Project Features:
  - budget_utilization
  - completion_rate
  - beneficiary_reach_rate

3. FEATURE ENGINEERING & ENCODING
----------------------------------------------------------------------
Total Features Used: {feature_count}
Features List: {', '.join(feature_names)}

4. 5-FOLD CROSS-VALIDATION RESULTS (TRAINING SET ONLY)
----------------------------------------------------------------------
Random Forest:
  - CV MAE:  {cv_results['Random Forest']['cv_mae']:.4f}
  - CV RMSE: {cv_results['Random Forest']['cv_rmse']:.4f}
  - CV R2:   {cv_results['Random Forest']['cv_r2']:.4f}

XGBoost:
  - CV MAE:  {cv_results['XGBoost']['cv_mae']:.4f}
  - CV RMSE: {cv_results['XGBoost']['cv_rmse']:.4f}
  - CV R2:   {cv_results['XGBoost']['cv_r2']:.4f}

CatBoost:
  - CV MAE:  {cv_results['CatBoost']['cv_mae']:.4f}
  - CV RMSE: {cv_results['CatBoost']['cv_rmse']:.4f}
  - CV R2:   {cv_results['CatBoost']['cv_r2']:.4f}

5. MODEL SELECTION
----------------------------------------------------------------------
Selected Model: {best_model_name}
Reason: Lowest 5-fold CV RMSE ({cv_results[best_model_name]['cv_rmse']:.4f}) and MAE ({cv_results[best_model_name]['cv_mae']:.4f}).

6. UNTOUCHED TEST SET EVALUATION
----------------------------------------------------------------------
Model: {best_model_name}
  - Test MAE:  {test_metrics['mae']:.4f}
  - Test RMSE: {test_metrics['rmse']:.4f}
  - Test R2:   {test_metrics['r2']:.4f}
  - Prediction Range on Test Set: [{report_data['prediction_range'][0]:.2f}, {report_data['prediction_range'][1]:.2f}]

7. TOP 10 FEATURE IMPORTANCES
----------------------------------------------------------------------
"""
    for feat, imp in list(fi_sorted.items())[:10]:
        txt_content += f"  - {feat:32s}: {imp:.4f}\n"

    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(txt_content)

    print(f"Saved evaluation reports to:\n  - {report_json_path}\n  - {report_txt_path}\n")
    return metadata, report_data


if __name__ == "__main__":
    run_training_pipeline()
