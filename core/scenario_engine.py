"""
Scenario Engine for ImpactLens AI.
Executes real Google OR-Tools optimization solvers across parallel scenarios and generates side-by-side comparative analysis.

CORE RULE:
Runs the actual solver for both Scenario A and Scenario B independently. No fabricated comparison values.
"""

from typing import Dict, List, Any
import pandas as pd
from core.optimizer import run_portfolio_optimization


def compare_scenarios(
    df_projects: pd.DataFrame,
    scenario_a_params: Dict[str, Any],
    scenario_b_params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Executes the optimization solver for Scenario A and Scenario B independently and computes delta metrics.
    """
    # 1. Run Solver for Scenario A
    res_a = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=scenario_a_params["total_budget"],
        normalized_weights=scenario_a_params["normalized_weights"],
        preferred_sectors=scenario_a_params["preferred_sectors"],
        min_high_need_pct=scenario_a_params.get("min_high_need_pct", 0),
        min_rural_pct=scenario_a_params.get("min_rural_pct", 0),
        max_sector_pct=scenario_a_params.get("max_sector_pct", 100),
        max_district_pct=scenario_a_params.get("max_district_pct", 100),
        min_evidence_quality=scenario_a_params.get("min_evidence_quality", "All")
    )

    # 2. Run Solver for Scenario B
    res_b = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=scenario_b_params["total_budget"],
        normalized_weights=scenario_b_params["normalized_weights"],
        preferred_sectors=scenario_b_params["preferred_sectors"],
        min_high_need_pct=scenario_b_params.get("min_high_need_pct", 0),
        min_rural_pct=scenario_b_params.get("min_rural_pct", 0),
        max_sector_pct=scenario_b_params.get("max_sector_pct", 100),
        max_district_pct=scenario_b_params.get("max_district_pct", 100),
        min_evidence_quality=scenario_b_params.get("min_evidence_quality", "All")
    )

    if res_a["status"] == "INFEASIBLE" or res_b["status"] == "INFEASIBLE":
        return {
            "status": "INFEASIBLE",
            "res_a": res_a,
            "res_b": res_b,
            "message": "One or both scenarios resulted in an infeasible portfolio formulation under the current constraints."
        }

    df_a = res_a["selected_df"]
    df_b = res_b["selected_df"]

    set_a = set(df_a["project_id"])
    set_b = set(df_b["project_id"])

    common_ids = set_a.intersection(set_b)
    added_ids = set_b - set_a      # In B but not in A
    removed_ids = set_a - set_b    # In A but not in B

    common_df = df_b[df_b["project_id"].isin(common_ids)]
    added_df = df_b[df_b["project_id"].isin(added_ids)]
    removed_df = df_a[df_a["project_id"].isin(removed_ids)]

    # Compute metric deltas (B - A)
    sum_a = res_a["summary"]
    sum_b = res_b["summary"]

    deltas = {
        "budget_delta": sum_b["total_budget"] - sum_a["total_budget"],
        "allocated_delta": sum_b["allocated_budget"] - sum_a["allocated_budget"],
        "projects_delta": sum_b["projects_selected"] - sum_a["projects_selected"],
        "beneficiaries_delta": sum_b["expected_beneficiaries"] - sum_a["expected_beneficiaries"],
        "districts_delta": sum_b["districts_covered"] - sum_a["districts_covered"],
        "sectors_delta": df_b["sector"].nunique() - df_a["sector"].nunique()
    }

    # Generate narrative explanation
    explanation = generate_scenario_narrative(sum_a, sum_b, deltas, added_ids, removed_ids)

    return {
        "status": "SUCCESS",
        "res_a": res_a,
        "res_b": res_b,
        "deltas": deltas,
        "comparison": {
            "common_df": common_df,
            "added_df": added_df,
            "removed_df": removed_df,
            "common_count": len(common_ids),
            "added_count": len(added_ids),
            "removed_count": len(removed_ids)
        },
        "narrative": explanation
    }


def generate_scenario_narrative(sum_a: Dict[str, Any], sum_b: Dict[str, Any], deltas: Dict[str, Any], added_ids: set, removed_ids: set) -> str:
    """Generates an executive narrative explaining the portfolio changes between Scenario A and Scenario B."""
    b_a = sum_a["total_budget"]
    b_b = sum_b["total_budget"]

    narrative = f"When shifting from Scenario A (₹{b_a:,.0f} budget) to Scenario B (₹{b_b:,.0f} budget), "
    narrative += f"the recommended portfolio changed from **{sum_a['projects_selected']} projects** to **{sum_b['projects_selected']} projects**. "

    if deltas["budget_delta"] < 0:
        narrative += f"Under the reduced budget constraint (a decrease of ₹{abs(deltas['budget_delta']):,.0f}), "
        narrative += f"the optimizer dropped {len(removed_ids)} projects while retaining high-alignment core proposals. "
    elif deltas["budget_delta"] > 0:
        narrative += f"With an increased budget allocation (an addition of ₹{deltas['budget_delta']:,.0f}), "
        narrative += f"the optimizer expanded coverage by selecting {len(added_ids)} additional projects. "
    else:
        narrative += "While total budget remained equal, changes in strategic priorities or constraints rebalanced project selection. "

    narrative += f"Target beneficiary reach adjusted from **{sum_a['expected_beneficiaries']:,}** to **{sum_b['expected_beneficiaries']:,}** "
    narrative += f"({deltas['beneficiaries_delta']:+,} beneficiaries), covering **{sum_b['districts_covered']} districts**."

    return narrative
