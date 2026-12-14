"""
Inference & Prediction Service for ImpactLens AI — CSR Portfolio Optimizer.

Provides simple, robust inference interfaces:
- load_model()
- predict_expected_impact(project)
- predict_expected_impact_batch(projects)

IMPORTANT:
Does NOT require post-project outcome features (budget_utilization, completion_rate, beneficiary_reach_rate).
Guarantees preprocessing consistency against saved training feature names.
Does NOT call model.fit() during inference.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Union, Any, Optional

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "models",
    "csr_impact_model.pkl"
)

# Global cached model dictionary
_MODEL_CACHE: Dict[str, Any] = {}


def load_model(model_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads saved model dictionary containing trained model object, feature names, and metadata.
    Caches model in memory for fast repeat inference.
    """
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    if model_path in _MODEL_CACHE:
        return _MODEL_CACHE[model_path]

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained CSR Impact model not found at {model_path}. "
            "Please train the model first by running: python -m core.ml.train"
        )

    saved_obj = joblib.load(model_path)

    if not isinstance(saved_obj, dict) or "model" not in saved_obj or "feature_names" not in saved_obj:
        raise ValueError("Invalid model artifact structure. Expected dictionary with 'model' and 'feature_names'.")

    _MODEL_CACHE[model_path] = saved_obj
    return saved_obj


def predict_expected_impact(project: Union[Dict[str, Any], pd.Series], model_path: Optional[str] = None) -> float:
    """
    Predicts expected CSR impact score (0-100) for a NEW project proposal.

    Parameters:
    -----------
    project: Dictionary or pandas Series containing proposal attributes available BEFORE implementation.
             Example:
             {
                 "sector": "Education",
                 "district": "Dharmapuri",
                 "region_type": "Rural",
                 "requested_budget": 800000,
                 "beneficiaries": 450,
                 "duration_months": 12,
                 "need_score": 82,
                 "existing_csr_funding": 150000,
                 "ngo_experience_years": 7,
                 "past_ngo_success_rate": 0.84,
                 "evidence_quality": "High",
                 "execution_risk": "Medium"
             }
             NOTE: DOES NOT REQUIRE completion_rate, beneficiary_reach_rate, budget_utilization.

    Returns:
    --------
    float: Predicted expected impact score clipped strictly to [0.0, 100.0].
    """
    # Convert dict to single-row DataFrame
    if isinstance(project, dict):
        df_input = pd.DataFrame([project])
    elif isinstance(project, pd.Series):
        df_input = pd.DataFrame([project.to_dict()])
    elif isinstance(project, pd.DataFrame):
        df_input = project.copy()
    else:
        raise TypeError("Input 'project' must be a dictionary, pandas Series, or single-row DataFrame.")

    # Load model artifact
    model_obj = load_model(model_path)
    model = model_obj["model"]
    training_feature_names = model_obj["feature_names"]

    # Deferred import to prevent circular dependency
    from core.ml.features import extract_features

    # Feature extraction & alignment with training features
    X_input, _ = extract_features(df_input, training_feature_names=training_feature_names)

    # Generate model prediction
    raw_pred = model.predict(X_input)[0]

    # Clip strictly to valid range 0.0 - 100.0
    impact_score = float(np.clip(raw_pred, 0.0, 100.0))
    return round(impact_score, 2)


def predict_expected_impact_batch(
    projects: Union[List[Dict[str, Any]], pd.DataFrame],
    model_path: Optional[str] = None
) -> pd.Series:
    """
    Batch prediction of expected impact score (0-100) for multiple project proposals.

    Parameters:
    -----------
    projects: List of dictionaries or pandas DataFrame.

    Returns:
    --------
    pd.Series of float predictions bounded to [0.0, 100.0].
    """
    if isinstance(projects, list):
        df_input = pd.DataFrame(projects)
    elif isinstance(projects, pd.DataFrame):
        df_input = projects.copy()
    else:
        raise TypeError("Input 'projects' must be a list of dictionaries or a pandas DataFrame.")

    if df_input.empty:
        return pd.Series([], dtype=float)

    # Load model artifact
    model_obj = load_model(model_path)
    model = model_obj["model"]
    training_feature_names = model_obj["feature_names"]

    # Deferred import to prevent circular dependency
    from core.ml.features import extract_features

    # Feature extraction & column alignment
    X_input, _ = extract_features(df_input, training_feature_names=training_feature_names)

    # Batch model prediction
    raw_preds = model.predict(X_input)

    # Clip strictly to valid range 0.0 - 100.0
    impact_scores = np.clip(raw_preds, 0.0, 100.0).round(2)
    return pd.Series(impact_scores, index=df_input.index, name="expected_impact")
