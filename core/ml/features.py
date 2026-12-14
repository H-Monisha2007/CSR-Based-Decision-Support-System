"""
Feature Engineering Engine for ImpactLens AI — CSR Portfolio Optimizer.

CRITICAL DATA LEAKAGE RULE:
This module MUST NOT include post-project outcome/execution measurements in prediction features X:
- budget_utilization
- completion_rate
- beneficiary_reach_rate
- impact_score (target)

All engineered features must be derivable strictly before project implementation.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

LEAKAGE_COLUMNS = [
    "budget_utilization",
    "completion_rate",
    "beneficiary_reach_rate",
    "impact_score"
]

ORDINAL_EVIDENCE_MAP = {"High": 3.0, "Medium": 2.0, "Low": 1.0}
ORDINAL_RISK_MAP = {"High": 3.0, "Medium": 2.0, "Low": 1.0}
ORDINAL_REGION_MAP = {"Rural": 3.0, "Semi-Urban": 2.0, "Urban": 1.0}

NUMERICAL_BASE_FEATURES = [
    "requested_budget",
    "beneficiaries",
    "duration_months",
    "need_score",
    "existing_csr_funding",
    "ngo_experience_years",
    "past_ngo_success_rate",
    "evidence_quality_num",
    "execution_risk_num",
    "region_type_num"
]

DERIVED_FEATURES = [
    "beneficiaries_per_lakh",
    "budget_per_beneficiary",
    "experience_risk_interaction",
    "need_funding_gap",
    "log_requested_budget",
    "log_beneficiaries"
]


def extract_features(
    df_raw: pd.DataFrame,
    training_feature_names: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Transforms raw proposal data into engineered feature matrix X.

    Ensures zero leakage of post-project outcomes and complete consistency
    between training and inference column structures.

    Parameters:
    -----------
    df_raw: Raw DataFrame containing project attributes.
    training_feature_names: List of feature column names saved during training.
                            If provided, columns are aligned strictly to match.

    Returns:
    --------
    Tuple of (X_features DataFrame, feature_names List)
    """
    df = df_raw.copy()

    # Safety check: Remove any explicit leakage columns if present
    for leak_col in LEAKAGE_COLUMNS:
        if leak_col in df.columns and training_feature_names is not None:
            # We don't crash if impact_score is in raw df, but we strictly exclude it from X
            pass

    # Normalize column name aliases if coming from projects.csv vs historical_csr_projects.csv
    if "expected_beneficiaries" in df.columns and "beneficiaries" not in df.columns:
        df["beneficiaries"] = df["expected_beneficiaries"]

    if "overall_need_score" in df.columns and "need_score" not in df.columns:
        df["need_score"] = df["overall_need_score"]

    if "regional_need_score" in df.columns and "need_score" not in df.columns:
        df["need_score"] = df["regional_need_score"] * 100.0

    # Helper function to safely apply numeric defaults
    def safe_numeric(col, default_val):
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)

    # Fill missing values with reasonable domain defaults
    safe_numeric("requested_budget", 500000.0)
    safe_numeric("beneficiaries", 500.0)
    safe_numeric("duration_months", 12.0)
    safe_numeric("need_score", 50.0)
    safe_numeric("existing_csr_funding", 1000000.0)
    safe_numeric("ngo_experience_years", 3.0)
    safe_numeric("past_ngo_success_rate", 0.75)

    # 1. Map Ordinal Categorical Variables
    def safe_categorical(col, default_val, ordinal_map, fill_num):
        if col not in df.columns:
            df[col] = default_val
        df[f"{col}_num"] = df[col].astype(str).str.title().map(ordinal_map).fillna(fill_num)

    safe_categorical("evidence_quality", "Medium", ORDINAL_EVIDENCE_MAP, 2.0)
    safe_categorical("execution_risk", "Medium", ORDINAL_RISK_MAP, 2.0)
    safe_categorical("region_type", "Rural", ORDINAL_REGION_MAP, 3.0)

    # 2. Compute Proposal-Time Derived Features
    df["beneficiaries_per_lakh"] = df["beneficiaries"] / (df["requested_budget"] / 100000.0 + 1e-5)
    df["budget_per_beneficiary"] = df["requested_budget"] / (df["beneficiaries"] + 1.0)
    df["experience_risk_interaction"] = df["ngo_experience_years"] / (df["execution_risk_num"] + 1.0)
    df["need_funding_gap"] = df["need_score"] / (np.log1p(df["existing_csr_funding"] / 100000.0) + 1.0)
    df["log_requested_budget"] = np.log1p(df["requested_budget"])
    df["log_beneficiaries"] = np.log1p(df["beneficiaries"])

    # 3. Categorical One-Hot Encoding for Sector and District
    sectors = df["sector"].astype(str).str.strip() if "sector" in df.columns else pd.Series(["Education"] * len(df))
    districts = df["district"].astype(str).str.strip() if "district" in df.columns else pd.Series(["Dharmapuri"] * len(df))

    df_sector_dummies = pd.get_dummies(sectors, prefix="sector", dtype=float)
    df_district_dummies = pd.get_dummies(districts, prefix="district", dtype=float)

    # Base feature subset (numerical + derived)
    base_X = df[NUMERICAL_BASE_FEATURES + DERIVED_FEATURES].copy()

    # Combine numerical base, derived, and one-hot features
    X_full = pd.concat([base_X, df_sector_dummies, df_district_dummies], axis=1)

    # Remove any stray leakage columns if accidentally concatenated
    for leak in LEAKAGE_COLUMNS:
        if leak in X_full.columns:
            X_full.drop(columns=[leak], inplace=True)

    # 4. Handle Column Alignment (Preprocessing Consistency)
    if training_feature_names is not None:
        # Reindex X_full to match training_feature_names exactly
        # Fill missing dummy columns with 0.0, drop unseen dummy columns safely
        X_aligned = X_full.reindex(columns=training_feature_names, fill_value=0.0)
        return X_aligned, list(training_feature_names)
    else:
        feature_names = list(X_full.columns)
        return X_full, feature_names
