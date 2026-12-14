"""
Data Loader Module for ImpactLens AI — CSR Portfolio Optimizer.
Handles loading, column validation, type coercion, missing value handling, and merging of CSV datasets.
"""

import os
import pandas as pd
from typing import Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

REQUIRED_PROJECTS_COLS = [
    "project_id", "project_name", "ngo_name", "sector", "state", "district",
    "block_village", "region_type", "requested_budget", "expected_beneficiaries",
    "duration_months", "project_description", "evidence_quality",
    "execution_risk", "ngo_experience_years", "verification_status"
]

REQUIRED_NEED_COLS = [
    "state", "district", "poverty_score", "healthcare_gap",
    "education_gap", "water_gap", "employment_gap", "overall_need_score"
]

REQUIRED_FUNDING_COLS = [
    "state", "district", "existing_csr_funding", "number_of_projects"
]


def load_projects(file_path: str = None) -> pd.DataFrame:
    """Loads and validates projects.csv dataset."""
    if file_path is None:
        file_path = os.path.join(DATA_DIR, "projects.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Projects file not found at {file_path}")

    df = pd.read_csv(file_path)

    # Validate required columns
    missing_cols = set(REQUIRED_PROJECTS_COLS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"projects.csv missing required columns: {missing_cols}")

    # Safe type conversions & missing value handling
    df["requested_budget"] = pd.to_numeric(df["requested_budget"], errors="coerce").fillna(0)
    df["expected_beneficiaries"] = pd.to_numeric(df["expected_beneficiaries"], errors="coerce").fillna(0)
    df["duration_months"] = pd.to_numeric(df["duration_months"], errors="coerce").fillna(12)
    df["ngo_experience_years"] = pd.to_numeric(df["ngo_experience_years"], errors="coerce").fillna(0)

    df["evidence_quality"] = df["evidence_quality"].astype(str).str.title().str.strip()
    df["execution_risk"] = df["execution_risk"].astype(str).str.title().str.strip()
    df["region_type"] = df["region_type"].astype(str).str.title().str.strip()
    
    if "block_village" not in df.columns:
        df["block_village"] = "Central Block"
    else:
        df["block_village"] = df["block_village"].fillna("Central Block")

    if "verification_status" not in df.columns:
        df["verification_status"] = "Community Submitted"
    else:
        df["verification_status"] = df["verification_status"].fillna("Community Submitted")

    if "impact_tracking_status" not in df.columns:
        df["impact_tracking_status"] = "Proposed"
    else:
        df["impact_tracking_status"] = df["impact_tracking_status"].fillna("Proposed")

    return df


def load_regional_need(file_path: str = None) -> pd.DataFrame:
    """Loads and validates regional_need.csv dataset."""
    if file_path is None:
        file_path = os.path.join(DATA_DIR, "regional_need.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Regional need file not found at {file_path}")

    df = pd.read_csv(file_path)

    missing_cols = set(REQUIRED_NEED_COLS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"regional_need.csv missing required columns: {missing_cols}")

    score_cols = ["poverty_score", "healthcare_gap", "education_gap", "water_gap", "employment_gap", "overall_need_score"]
    for col in score_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def load_csr_funding(file_path: str = None) -> pd.DataFrame:
    """Loads and validates csr_funding.csv dataset."""
    if file_path is None:
        file_path = os.path.join(DATA_DIR, "csr_funding.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSR funding file not found at {file_path}")

    df = pd.read_csv(file_path)

    missing_cols = set(REQUIRED_FUNDING_COLS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"csr_funding.csv missing required columns: {missing_cols}")

    df["existing_csr_funding"] = pd.to_numeric(df["existing_csr_funding"], errors="coerce").fillna(0)
    df["number_of_projects"] = pd.to_numeric(df["number_of_projects"], errors="coerce").fillna(0)

    return df


def load_merged_dataset(data_dir: str = None) -> pd.DataFrame:
    """Loads projects, regional need, and CSR funding datasets and merges them cleanly."""
    if data_dir is not None:
        p_path = os.path.join(data_dir, "projects.csv")
        n_path = os.path.join(data_dir, "regional_need.csv")
        f_path = os.path.join(data_dir, "csr_funding.csv")
        df_projects = load_projects(p_path)
        df_need = load_regional_need(n_path)
        df_funding = load_csr_funding(f_path)
    else:
        df_projects = load_projects()
        df_need = load_regional_need()
        df_funding = load_csr_funding()

    # Merge regional need and CSR funding on state & district
    df_regional = pd.merge(df_need, df_funding, on=["state", "district"], how="outer")

    # Merge with projects
    df_merged = pd.merge(df_projects, df_regional, on=["state", "district"], how="left")

    return df_merged
