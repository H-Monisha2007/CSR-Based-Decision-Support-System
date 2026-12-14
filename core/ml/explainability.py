"""
Explainability Engine for ImpactLens AI — CSR Portfolio Optimizer.

Provides model-based explanations (SHAP or feature contributions) for why a project received
a specific expected impact prediction.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional

from core.ml.predictor import load_model
from core.ml.features import extract_features


def explain_prediction(project: Dict[str, Any], model_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes explainability insights for a single project prediction.

    Attempts SHAP TreeExplainer calculation first. If SHAP is unavailable or incompatible,
    falls back safely to model feature importances weighted by project feature values.

    Parameters:
    -----------
    project: Dictionary of proposal attributes.
    model_path: Optional custom path to model artifact.

    Returns:
    --------
    Dictionary with:
      - expected_impact: float
      - top_positive_drivers: List[str]
      - top_negative_drivers: List[str]
      - feature_contributions: Dict[str, float]
      - method_used: str ("SHAP" or "Feature Importance Fallback")
    """
    model_obj = load_model(model_path)
    model = model_obj["model"]
    feature_names = model_obj["feature_names"]

    df_input = pd.DataFrame([project]) if isinstance(project, dict) else pd.DataFrame([project.to_dict()])
    X_aligned, _ = extract_features(df_input, training_feature_names=feature_names)

    raw_pred = float(model.predict(X_aligned)[0])
    expected_impact = round(float(np.clip(raw_pred, 0.0, 100.0)), 2)

    shap_success = False
    contributions = {}
    method_used = "Feature Importance Fallback"

    # Attempt SHAP explanation
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_aligned)

        # Normalize shap_values shape if array
        if isinstance(shap_values, list):
            vals = shap_values[0]
        else:
            vals = shap_values

        if vals.ndim == 2:
            vals = vals[0]

        contributions = {feat: round(float(val), 4) for feat, val in zip(feature_names, vals)}
        shap_success = True
        method_used = "SHAP TreeExplainer"
    except Exception as e:
        # Fallback to feature importance weighting
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            row_vals = X_aligned.iloc[0].values
            # Normalized impact weight proxy
            for feat, imp, val in zip(feature_names, importances, row_vals):
                contributions[feat] = round(float(imp * val * 0.1), 4)
        else:
            contributions = {feat: 0.0 for feat in feature_names}

    # Sort contributions into positive drivers (boosting score) and negative drivers (lowering score)
    pos_drivers = []
    neg_drivers = []

    sorted_contribs = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)

    for feat, val in sorted_contribs:
        clean_feat_name = feat.replace("_", " ").title()

        # Human readable descriptions
        if "District_" in feat and val != 0:
            clean_feat_name = f"District Alignment ({feat.replace('district_', '')})"
        elif "Sector_" in feat and val != 0:
            clean_feat_name = f"Sector Focus ({feat.replace('sector_', '')})"

        if val > 0.01:
            pos_drivers.append(f"{clean_feat_name} (+{val:.2f} impact points)")
        elif val < -0.01:
            neg_drivers.append(f"{clean_feat_name} ({val:.2f} impact points)")

    if not pos_drivers:
        pos_drivers = ["Standard baseline CSR project parameters"]
    if not neg_drivers:
        neg_drivers = ["No major negative risk factors detected"]

    return {
        "expected_impact": expected_impact,
        "method_used": method_used,
        "top_positive_drivers": pos_drivers[:5],
        "top_negative_drivers": neg_drivers[:5],
        "feature_contributions": dict(sorted_contribs[:10])
    }
