"""
Underservedness Detection Engine for ImpactLens AI.
Calculates configurable, transparent, and explainable Underservedness Scores (0-100) based on:
1. Development Need
2. Existing CSR Project Count
3. Existing CSR Funding
4. Affected Population
5. Existing Support Level

Formulation:
HIGH DEVELOPMENT NEED + LOW EXISTING CSR COVERAGE = HIGH CSR OPPORTUNITY
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Tuple

# Configurable Weights for Underservedness Detection Engine
DEFAULT_UNDERSERVED_WEIGHTS = {
    "development_need": 0.40,
    "funding_deficit": 0.25,
    "project_density_deficit": 0.15,
    "affected_population": 0.10,
    "support_deficit": 0.10
}

def min_max_normalize(series: pd.Series, default_val: float = 0.5) -> pd.Series:
    """Helper to min-max normalize numeric series to [0.0, 1.0]."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(default_val, index=series.index)
    return (series - min_val) / (max_val - min_val)


def calculate_underservedness_score(
    development_need: float,      # 0 - 100
    csr_funding: float,            # INR (e.g. 500000)
    csr_projects_count: int,       # e.g. 0
    population: int = 45000,       # e.g. 45000
    existing_support_level: str = "None", # "None", "Partial", "High"
    max_funding_in_region: float = 20000000.0, # Max CSR funding benchmark
    max_projects_in_region: int = 15,          # Max CSR project count benchmark
    max_population_in_region: int = 100000,     # Max population benchmark
    weights: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    Computes a 0-100 normalized Underservedness Score for a single community or district with bulleted explanations.
    """
    if weights is None:
        weights = DEFAULT_UNDERSERVED_WEIGHTS

    # 1. Component Normalizations [0.0 - 1.0]
    norm_need = min(1.0, max(0.0, development_need / 100.0))
    
    norm_funding = min(1.0, max(0.0, csr_funding / max_funding_in_region))
    funding_deficit = 1.0 - norm_funding
    
    norm_proj = min(1.0, max(0.0, csr_projects_count / max_projects_in_region))
    project_deficit = 1.0 - norm_proj
    
    norm_pop = min(1.0, max(0.0, population / max_population_in_region))
    
    support_map = {"None": 1.0, "Unassisted": 1.0, "Partial": 0.5, "High": 0.1}
    support_deficit = support_map.get(existing_support_level, 0.5)

    # 2. Weighted Sum Calculation
    raw_score = (
        weights["development_need"] * norm_need +
        weights["funding_deficit"] * funding_deficit +
        weights["project_density_deficit"] * project_deficit +
        weights["affected_population"] * norm_pop +
        weights["support_deficit"] * support_deficit
    )

    score_100 = round(min(100.0, max(0.0, raw_score * 100.0)), 1)

    # 3. Generate Fact-Based Explanations
    explanations = []
    if development_need >= 75:
        explanations.append(f"+ Severe development need score ({development_need:.0f}/100)")
    elif development_need >= 50:
        explanations.append(f"+ Moderate development need score ({development_need:.0f}/100)")

    if csr_funding <= 1000000:
        explanations.append(f"+ Extremely low existing CSR funding (₹{csr_funding:,.0f})")
    elif csr_funding <= 5000000:
        explanations.append(f"+ Below-average CSR funding coverage (₹{csr_funding:,.0f})")

    if csr_projects_count == 0:
        explanations.append("+ Zero existing CSR projects active in community")
    elif csr_projects_count <= 2:
        explanations.append(f"+ High project deficit ({csr_projects_count} active projects)")

    if population >= 30000:
        explanations.append(f"+ Large affected rural population ({population:,} residents)")

    if support_deficit >= 0.8:
        explanations.append("+ Unassisted / Minimal existing government or NGO support")

    return {
        "underservedness_score": score_100,
        "score_components": {
            "norm_need": round(norm_need, 3),
            "funding_deficit": round(funding_deficit, 3),
            "project_deficit": round(project_deficit, 3),
            "affected_population": round(norm_pop, 3),
            "support_deficit": round(support_deficit, 3)
        },
        "weights_used": weights,
        "calculation_timestamp": datetime.utcnow().isoformat() + "Z",
        "explanations": explanations
    }


def compute_dataset_underservedness(df_gap: pd.DataFrame, custom_weights: Dict[str, float] = None) -> pd.DataFrame:
    """Batch computes Underservedness Index for an entire DataFrame."""
    df = df_gap.copy()
    
    max_fund = df["existing_csr_funding"].max() if "existing_csr_funding" in df.columns else 20000000.0
    max_proj = df["number_of_projects"].max() if "number_of_projects" in df.columns else 15

    scores = []
    reasons = []

    for idx, row in df.iterrows():
        need = row.get("overall_need_score", 50.0)
        fund = row.get("existing_csr_funding", 0.0)
        projs = int(row.get("number_of_projects", 0))
        res = calculate_underservedness_score(
            development_need=need,
            csr_funding=fund,
            csr_projects_count=projs,
            max_funding_in_region=max_fund if max_fund > 0 else 20000000.0,
            max_projects_in_region=max_proj if max_proj > 0 else 15,
            weights=custom_weights
        )
        scores.append(res["underservedness_score"])
        reasons.append("; ".join(res["explanations"]))

    df["underservedness_score_100"] = scores
    df["underservedness_explanations"] = reasons
    return df
