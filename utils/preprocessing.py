"""
Data Preprocessing Pipeline for ImpactLensMap Deep Learning Model.

Handles:
- Numerical feature normalization (StandardScaler)
- Categorical feature encoding (LabelEncoder)
- Missing value imputation
- Feature selection and ordering
- Pipeline serialization for inference reuse

IMPORTANT: The same preprocessing pipeline used during training MUST be 
loaded and reused during inference to ensure consistency.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, List, Tuple, Optional, Any


# ── Feature Definitions ──
NUMERICAL_FEATURES = [
    "beneficiaries",
    "requested_budget",
    "previous_performance",
    "implementation_feasibility",
    "community_need",
    "organization_priority",
    "project_risk",
    "existing_funding",
    "funding_gap",
    "project_duration",
    "past_success_rate",
]

CATEGORICAL_FEATURES = [
    "sector",
    "region",
    "state",
]

# Derived features computed during preprocessing
DERIVED_FEATURES = [
    "log_budget",
    "log_beneficiaries",
    "budget_per_beneficiary",
    "beneficiaries_per_lakh",
    "risk_adjusted_feasibility",
    "need_gap_interaction",
]

TARGET_COLUMN = "social_impact_score"


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived features from raw inputs."""
    df = df.copy()
    
    df["log_budget"] = np.log1p(df["requested_budget"].astype(float))
    df["log_beneficiaries"] = np.log1p(df["beneficiaries"].astype(float))
    
    df["budget_per_beneficiary"] = (
        df["requested_budget"].astype(float) / (df["beneficiaries"].astype(float) + 1.0)
    )
    
    df["beneficiaries_per_lakh"] = (
        df["beneficiaries"].astype(float) / (df["requested_budget"].astype(float) / 100000.0 + 1e-5)
    )
    
    df["risk_adjusted_feasibility"] = (
        df["implementation_feasibility"].astype(float) * (1.0 - df["project_risk"].astype(float))
    )
    
    df["need_gap_interaction"] = (
        df["community_need"].astype(float) * df["funding_gap"].astype(float)
    )
    
    return df


class CSRPreprocessor:
    """
    Reusable preprocessing pipeline for the CSR Impact Prediction model.
    
    Usage:
        # Training
        preprocessor = CSRPreprocessor()
        X_train, y_train = preprocessor.fit_transform(df_train)
        preprocessor.save("models/preprocessing.pkl")
        
        # Inference
        preprocessor = CSRPreprocessor.load("models/preprocessing.pkl")
        X_new = preprocessor.transform(df_new)
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_names: List[str] = []
        self.is_fitted = False
        self._numerical_features = NUMERICAL_FEATURES.copy()
        self._categorical_features = CATEGORICAL_FEATURES.copy()
        self._derived_features = DERIVED_FEATURES.copy()
    
    def _prepare_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply default values and type conversions."""
        df = df.copy()
        
        # Fill numerical missing values with reasonable defaults
        defaults = {
            "beneficiaries": 500,
            "requested_budget": 500000,
            "previous_performance": 0.5,
            "implementation_feasibility": 0.5,
            "community_need": 0.5,
            "organization_priority": 0.5,
            "project_risk": 0.3,
            "existing_funding": 1000000,
            "funding_gap": 0.5,
            "project_duration": 12,
            "past_success_rate": 0.5,
        }
        
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)
        
        # Fill categorical missing values
        cat_defaults = {
            "sector": "Education",
            "region": "South",
            "state": "Tamil Nadu",
        }
        for col, default in cat_defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].astype(str).fillna(default)
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit the preprocessor on training data and return (X, y).
        
        Parameters:
            df: Training DataFrame with all features + target column
            
        Returns:
            Tuple of (X features array, y target array)
        """
        df = self._prepare_raw(df)
        df = compute_derived_features(df)
        
        # Extract target
        y = df[TARGET_COLUMN].values.astype(np.float32)
        
        # Fit label encoders for categorical features
        for col in self._categorical_features:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        # Build feature matrix column list
        all_num = self._numerical_features + self._derived_features
        all_cat = [f"{c}_encoded" for c in self._categorical_features]
        self.feature_names = all_num + all_cat
        
        # Extract and scale numerical features
        X_num = df[all_num].values.astype(np.float32)
        X_num_scaled = self.scaler.fit_transform(X_num)
        
        # Categorical encoded values
        X_cat = df[all_cat].values.astype(np.float32)
        
        # Combine
        X = np.hstack([X_num_scaled, X_cat])
        
        self.is_fitted = True
        return X, y
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted preprocessor.
        
        Parameters:
            df: New DataFrame with features (no target needed)
            
        Returns:
            X features array
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit_transform first.")
        
        df = self._prepare_raw(df)
        df = compute_derived_features(df)
        
        # Apply label encoders
        for col in self._categorical_features:
            le = self.label_encoders[col]
            # Handle unseen categories
            known_classes = set(le.classes_)
            df[f"{col}_encoded"] = df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in known_classes else -1
            )
        
        # Build feature matrix
        all_num = self._numerical_features + self._derived_features
        all_cat = [f"{c}_encoded" for c in self._categorical_features]
        
        X_num = df[all_num].values.astype(np.float32)
        X_num_scaled = self.scaler.transform(X_num)
        
        X_cat = df[all_cat].values.astype(np.float32)
        
        X = np.hstack([X_num_scaled, X_cat])
        return X
    
    def get_feature_names(self) -> List[str]:
        """Return ordered feature names."""
        return self.feature_names.copy()
    
    def save(self, path: str):
        """Save fitted preprocessor to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        save_obj = {
            "scaler": self.scaler,
            "label_encoders": self.label_encoders,
            "feature_names": self.feature_names,
            "numerical_features": self._numerical_features,
            "categorical_features": self._categorical_features,
            "derived_features": self._derived_features,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(save_obj, path)
    
    @classmethod
    def load(cls, path: str) -> "CSRPreprocessor":
        """Load a fitted preprocessor from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Preprocessor not found at: {path}")
        
        save_obj = joblib.load(path)
        preprocessor = cls()
        preprocessor.scaler = save_obj["scaler"]
        preprocessor.label_encoders = save_obj["label_encoders"]
        preprocessor.feature_names = save_obj["feature_names"]
        preprocessor._numerical_features = save_obj["numerical_features"]
        preprocessor._categorical_features = save_obj["categorical_features"]
        preprocessor._derived_features = save_obj["derived_features"]
        preprocessor.is_fitted = save_obj["is_fitted"]
        return preprocessor
