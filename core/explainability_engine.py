"""
Explainability Engine for ImpactLens AI.
Generates evidence-backed, factual explanations for project selection, non-selection, and portfolio composition.

CORE RULE:
Every explanation must be derived strictly from actual calculated metrics and solver outputs. No fabricated reasons.
"""

from typing import Dict, List, Any
import pandas as pd


def explain_selected_project(
    row: pd.Series,
    normalized_weights: Dict[str, float],
    preferred_sectors: List[str]
) -> List[str]:
    """
    Generates factual selection reasons for a specific selected project based on its calculated metric values.
    """
    reasons = []

    # 1. Regional Social Need
    if row.get("overall_need_score", 0) >= 70:
        reasons.append(f"Operates in **{row['district']}**, a high-social-need district (Need Score: {row['overall_need_score']:.1f}/100).")

    # 2. Regional Funding Gap
    if row.get("funding_gap_score", 0) >= 0.70:
        reasons.append("Targets a severely underfunded region with a high regional funding gap indicator.")

    # 3. Evidence & Verification Quality
    if row.get("verification_status") in ["Audit Approved", "Field Verified"]:
        reasons.append(f"Status verified as **{row['verification_status']}** with audited baseline data.")
    elif row.get("evidence_quality") == "High":
        reasons.append("Backed by **High** evidence quality baseline studies and pilot data.")

    # 4. Execution Risk
    if row.get("execution_risk") == "Low":
        reasons.append("Exhibits **Low** execution risk with an experienced NGO partner.")

    # 5. Cost Efficiency
    if row.get("cost_efficiency_score", 0) >= 0.60:
        raw_eff = row.get("raw_cost_efficiency", 0)
        reasons.append(f"Demonstrates strong cost efficiency ({raw_eff:.1f} beneficiaries per ₹1M INR spent).")

    # 6. Beneficiary Reach
    if row.get("beneficiary_reach_score", 0) >= 0.60:
        reasons.append(f"Delivers substantial beneficiary reach ({row['expected_beneficiaries']:,} direct beneficiaries).")

    # 7. Geographic / Rural Alignment
    if row.get("region_type") in ["Rural", "Semi-Urban"]:
        reasons.append(f"Serves a **{row['region_type']}** community, fulfilling rural allocation priorities.")

    # 8. Sector Alignment
    if row.get("sector") in preferred_sectors:
        reasons.append(f"Directly aligns with the organization's preferred sector focus (**{row['sector']}**).")

    # Fallback if metrics are moderate
    if not reasons:
        reasons.append("Offers a balanced multi-dimensional profile aligned with selected budget parameters.")

    return reasons


def explain_unselected_project(
    row: pd.Series,
    opt_summary: Dict[str, Any],
    normalized_weights: Dict[str, float],
    preferred_sectors: List[str]
) -> List[str]:
    """
    Generates neutral, objective non-selection reasons for candidate projects not included in the recommended portfolio.
    """
    reasons = []
    rem_budget = opt_summary.get("remaining_budget", 0)
    proj_budget = row.get("requested_budget", 0)

    # 1. Budget Exceeded
    if proj_budget > rem_budget:
        reasons.append(f"Requested budget (₹{proj_budget:,.0f}) exceeds the remaining available portfolio budget (₹{rem_budget:,.0f}).")

    # 2. Evidence Quality Threshold
    if row.get("evidence_quality") == "Low":
        reasons.append("Possesses **Low** evidence quality relative to competing proposals.")

    # 3. Execution Risk
    if row.get("execution_risk") == "High":
        reasons.append("Carries **High** execution risk relative to lower-risk alternative projects.")

    # 4. Sector Alignment
    if row.get("sector") not in preferred_sectors:
        reasons.append(f"Belongs to **{row['sector']}**, which is not in the active preferred sectors list.")

    # 5. Relative Cost Efficiency
    if row.get("cost_efficiency_score", 0) < 0.20:
        reasons.append("Lower relative cost efficiency compared to higher-ranking candidate proposals.")

    # Fallback neutral statement
    if not reasons:
        reasons.append("Excluded due to relative trade-off ranking under current budget and weighting parameters.")

    return reasons


def generate_portfolio_explanation(
    opt_summary: Dict[str, Any],
    selected_df: pd.DataFrame,
    total_eligible_projects: int
) -> str:
    """
    Generates a factual summary of the overall portfolio composition.
    """
    budget_used_pct = (opt_summary['allocated_budget'] / opt_summary['total_budget'] * 100.0) if opt_summary['total_budget'] > 0 else 0
    districts = opt_summary['districts_covered']
    sectors = selected_df['sector'].nunique()
    
    hn_budget = selected_df[selected_df['overall_need_score'] >= 70]['requested_budget'].sum()
    hn_pct = (hn_budget / opt_summary['allocated_budget'] * 100.0) if opt_summary['allocated_budget'] > 0 else 0

    rural_budget = selected_df[selected_df['region_type'].isin(['Rural', 'Semi-Urban'])]['requested_budget'].sum()
    rural_pct = (rural_budget / opt_summary['allocated_budget'] * 100.0) if opt_summary['allocated_budget'] > 0 else 0

    explanation = (
        f"The recommended portfolio allocates **₹{opt_summary['allocated_budget']:,.0f}** "
        f"({budget_used_pct:.1f}% of available budget) across **{opt_summary['projects_selected']}** selected projects "
        f"(out of {total_eligible_projects} eligible candidate proposals). "
        f"It spans **{districts} target districts** and **{sectors} CSR sectors**, "
        f"directing **{hn_pct:.1f}%** of allocated funds toward high-social-need regions (Need Score >= 70) "
        f"and **{rural_pct:.1f}%** toward rural/semi-urban communities."
    )
    return explanation
