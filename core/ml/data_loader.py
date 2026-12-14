"""
Historical CSR Data Loader for ImpactLens AI ML Pipeline.
Loads and validates historical CSR project outcomes dataset for model training.
"""

import os
import pandas as pd
from typing import Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")

HISTORICAL_REQUIRED_COLS = [
    "project_id", "sector", "district", "region_type", "requested_budget",
    "beneficiaries", "duration_months", "need_score", "existing_csr_funding",
    "ngo_experience_years", "past_ngo_success_rate", "evidence_quality",
    "execution_risk", "impact_score"
]


def load_historical_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """
    Loads and validates the historical CSR dataset for ML training.

    Parameters:
    -----------
    file_path: Optional custom path to historical_csr_projects.csv.

    Returns:
    --------
    pd.DataFrame containing validated historical records.
    """
    if file_path is None:
        file_path = os.path.join(DATA_DIR, "historical_csr_projects.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Historical CSR dataset not found at {file_path}. Please run generate_historical_data.py first.")

    # Read CSV
    df = pd.read_csv(file_path)

    # Column verification
    missing_cols = set(HISTORICAL_REQUIRED_COLS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Historical dataset missing required columns: {missing_cols}")

    # Numeric conversions & safe default imputation if any missing values
    df["requested_budget"] = pd.to_numeric(df["requested_budget"], errors="coerce").fillna(500000.0)
    df["beneficiaries"] = pd.to_numeric(df["beneficiaries"], errors="coerce").fillna(500.0)
    df["duration_months"] = pd.to_numeric(df["duration_months"], errors="coerce").fillna(12.0)
    df["need_score"] = pd.to_numeric(df["need_score"], errors="coerce").fillna(50.0)
    df["existing_csr_funding"] = pd.to_numeric(df["existing_csr_funding"], errors="coerce").fillna(1000000.0)
    df["ngo_experience_years"] = pd.to_numeric(df["ngo_experience_years"], errors="coerce").fillna(1.0)
    df["past_ngo_success_rate"] = pd.to_numeric(df["past_ngo_success_rate"], errors="coerce").fillna(0.70)
    df["impact_score"] = pd.to_numeric(df["impact_score"], errors="coerce").fillna(50.0)

    # Clean string categories
    df["evidence_quality"] = df["evidence_quality"].astype(str).str.title().str.strip()
    df["execution_risk"] = df["execution_risk"].astype(str).str.title().str.strip()
    df["region_type"] = df["region_type"].astype(str).str.title().str.strip()
    df["sector"] = df["sector"].astype(str).str.strip()
    df["district"] = df["district"].astype(str).str.strip()

    return df
