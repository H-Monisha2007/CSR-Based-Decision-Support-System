"""
Metrics Engine for ImpactLens AI — CSR Portfolio Optimizer.
Calculates project-level multi-dimensional evaluation scores.

CRITICAL RULE:
Does NOT synthesize a single monolithic 'Impact Score'.
Preserves distinct score dimensions for multi-objective optimization & human-in-the-loop decision making.
"""

import pandas as pd
import numpy as np

# Score mapping dicts
EVIDENCE_SCORE_MAP = {
    "High": 1.0,
    "Medium": 0.6,
    "Low": 0.3
}

# Risk score map: Higher value = more desirable / lower risk score
RISK_DESIRABILITY_SCORE_MAP = {
    "Low": 1.0,      # Low execution risk -> high desirability (1.0)
    "Medium": 0.6,   # Medium execution risk -> medium desirability (0.6)
    "High": 0.3      # High execution risk -> low desirability (0.3)
}


def min_max_normalize(series: pd.Series, default_val: float = 0.5) -> pd.Series:
    """Min-max normalizes a numeric pandas Series to range [0.0, 1.0]."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(default_val, index=series.index)
    return (series - min_val) / (max_val - min_val)


def compute_project_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes distinct evaluation metrics for each project in the merged DataFrame.

    Metrics computed:
    1. raw_cost_efficiency: beneficiaries per 1,000,000 INR requested
    2. cost_efficiency_score: min-max normalized cost efficiency [0.0, 1.0]
    3. evidence_score: categorical mapping [High: 1.0, Medium: 0.6, Low: 0.3]
    4. risk_score: categorical desirability mapping [Low: 1.0, Medium: 0.6, High: 0.3]
    5. beneficiary_reach_score: min-max normalized beneficiary volume [0.0, 1.0]
    6. regional_need_score: min-max normalized regional overall need [0.0, 1.0]
    7. funding_gap_score: min-max normalized ratio of (overall_need / existing_csr_funding) [0.0, 1.0]
    """
    df = df.copy()

    # 1. Raw Cost Efficiency (Beneficiaries per 1 Million INR)
    # Formula: expected_beneficiaries / (requested_budget / 1,000,000)
    df["raw_cost_efficiency"] = df["expected_beneficiaries"] / (df["requested_budget"] / 1_000_000.0)
    df["cost_efficiency_score"] = min_max_normalize(df["raw_cost_efficiency"])

    # 2. Evidence Score
    df["evidence_score"] = df["evidence_quality"].map(EVIDENCE_SCORE_MAP).fillna(0.3)

    # 3. Risk Desirability Score (Higher value = lower execution risk / higher desirability)
    df["risk_score"] = df["execution_risk"].map(RISK_DESIRABILITY_SCORE_MAP).fillna(0.3)

    # 4. Beneficiary Reach Score
    df["beneficiary_reach_score"] = min_max_normalize(df["expected_beneficiaries"])

    # 5. Regional Need Score (Normalized from overall_need_score)
    if "overall_need_score" in df.columns:
        df["regional_need_score"] = min_max_normalize(df["overall_need_score"])
    else:
        df["regional_need_score"] = 0.5

    # 6. Regional Funding Gap Score & Underservedness Index
    # High overall need + Low existing CSR funding = High Funding Gap & High Underservedness
    if "overall_need_score" in df.columns and "existing_csr_funding" in df.columns:
        normalized_funding = min_max_normalize(df["existing_csr_funding"]) + 0.01
        raw_gap = df["overall_need_score"] / normalized_funding
        df["funding_gap_score"] = min_max_normalize(raw_gap)
        
        # Underservedness Index: Combines high need gap + low historical project count
        proj_count_inv = 1.0 - min_max_normalize(df.get("number_of_projects", pd.Series(1, index=df.index)))
        df["underservedness_index"] = (0.7 * df["funding_gap_score"] + 0.3 * proj_count_inv).round(4)
    else:
        df["funding_gap_score"] = 0.5
        df["underservedness_index"] = 0.5

    # 7. Rural Priority Score
    region_map = {"Rural": 1.0, "Semi-Urban": 0.6, "Urban": 0.2}
    df["rural_priority_score"] = df["region_type"].map(region_map).fillna(0.5)

    # 8. ML Expected Impact Prediction (0-100)
    try:
        from core.ml.predictor import predict_expected_impact_batch
        df["expected_impact"] = predict_expected_impact_batch(df)
    except Exception:
        df["expected_impact"] = 50.0

    return df
