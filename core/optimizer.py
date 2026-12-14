"""
Portfolio Optimization Engine for ImpactLens AI using Google OR-Tools.
Formulates and solves 0-1 Knapsack / Mixed Integer Programming (MIP) portfolio allocation problems under user-defined budget, sector, geographic, and risk constraints.
"""

from typing import Dict, List, Any, Tuple
import pandas as pd
import numpy as np
from ortools.linear_solver import pywraplp


def run_portfolio_optimization(
    df_projects: pd.DataFrame,
    total_budget: float,
    normalized_weights: Dict[str, float],
    preferred_sectors: List[str],
    min_high_need_pct: float = 0.0,
    min_rural_pct: float = 0.0,
    max_sector_pct: float = 100.0,
    max_district_pct: float = 100.0,
    min_evidence_quality: str = "All"  # "High Only", "Medium & Above", "All"
) -> Dict[str, Any]:
    """
    Formulates and solves the CSR Portfolio Optimization problem using Google OR-Tools CBC solver.

    Parameters:
    -----------
    df_projects: Merged DataFrame containing projects & computed metrics.
    total_budget: Maximum available CSR budget in INR.
    normalized_weights: Dictionary of priority weights summing to 1.0.
    preferred_sectors: List of user-selected eligible sectors.
    min_high_need_pct: Min % of allocated budget directed to High Need districts (need score >= 70).
    min_rural_pct: Min % of allocated budget directed to Rural / Semi-Urban projects.
    max_sector_pct: Max % of allocated budget allowed for any single sector.
    max_district_pct: Max % of allocated budget allowed for any single district.
    min_evidence_quality: Filter threshold ("High Only", "Medium & Above", "All").

    Returns:
    --------
    Dictionary with status, selected_df, metrics, and constraint compliance results.
    """
    df = df_projects.copy()
    
    # 1. Filter out projects failing Evidence Quality requirement
    if min_evidence_quality == "High Only":
        eligible_mask = df["evidence_quality"] == "High"
    elif min_evidence_quality == "Medium & Above":
        eligible_mask = df["evidence_quality"].isin(["High", "Medium"])
    else:
        eligible_mask = pd.Series(True, index=df.index)

    df_eligible = df[eligible_mask].reset_index(drop=True)

    if df_eligible.empty:
        return {
            "status": "INFEASIBLE",
            "message": "No candidate projects satisfy the selected Minimum Evidence Quality filter.",
            "reasons": ["Selected evidence filter is too restrictive for candidate projects."]
        }

    # 2. Create Google OR-Tools CBC MILP Solver
    solver = pywraplp.Solver.CreateSolver("CBC")
    if not solver:
        return {
            "status": "ERROR",
            "message": "OR-Tools CBC Solver initialization failed.",
            "reasons": ["Solver binary not available."]
        }

    num_projects = len(df_eligible)
    
    # 3. Decision Variables: x[i] in {0, 1}
    x = [solver.IntVar(0, 1, f"x_{i}") for i in range(num_projects)]

    # Ensure expected_impact column exists using ML Predictor
    if "expected_impact" not in df_eligible.columns:
        from core.ml.predictor import predict_expected_impact_batch
        try:
            df_eligible["expected_impact"] = predict_expected_impact_batch(df_eligible)
        except Exception as e:
            df_eligible["expected_impact"] = 50.0 # Just initialize to prevent key error before returning
            return {
                "status": "ERROR",
                "message": "Model Prediction Failed",
                "reasons": [f"Could not compute Expected Impact: {e}"]
            }

    # 4. Calculate Composite Project Score (Objective Coeffs)
    # Objective Score S_i = sum(w_k * metric_k) + sector_bonus
    scores = []
    for idx, row in df_eligible.iterrows():
        # Sector Alignment bonus (if project sector is in preferred_sectors, add 0.1 bonus)
        sector_bonus = 0.10 if row["sector"] in preferred_sectors else 0.0
        
        # Rural bonus metric
        rural_val = 1.0 if row["region_type"] in ["Rural", "Semi-Urban"] else 0.0

        exp_impact_norm = float(row.get("expected_impact", 50.0)) / 100.0

        score = (
            normalized_weights.get("need_severity", normalized_weights.get("social_need", 0.20)) * row.get("regional_need_score", 0.5) +
            normalized_weights.get("beneficiary_impact", normalized_weights.get("beneficiary_reach", 0.20)) * row.get("beneficiary_reach_score", 0.5) +
            normalized_weights.get("underservedness", normalized_weights.get("funding_gap", 0.20)) * row.get("funding_gap_score", 0.5) +
            normalized_weights.get("expected_impact", 0.20) * exp_impact_norm +
            normalized_weights.get("csr_alignment", 0.10) * (1.0 if row["sector"] in preferred_sectors else 0.5) +
            normalized_weights.get("feasibility", normalized_weights.get("risk_reduction", 0.10)) * row.get("risk_score", 0.5) +
            sector_bonus
        )
        scores.append(score)

    df_eligible["composite_score"] = scores

    # 5. Objective Function: Maximize sum(x_i * S_i)
    objective = solver.Objective()
    for i in range(num_projects):
        objective.SetCoefficient(x[i], float(df_eligible.loc[i, "composite_score"]))
    objective.SetMaximization()

    # 6. Constraints Formulation

    # Constraint A: Total Budget Constraint: sum(x_i * budget_i) <= total_budget
    budget_constraint = solver.Constraint(0.0, float(total_budget), "TotalBudget")
    for i in range(num_projects):
        budget_constraint.SetCoefficient(x[i], float(df_eligible.loc[i, "requested_budget"]))

    # We express allocation % constraints using total allocated budget variable: B_alloc = sum(x_i * budget_i)
    # B_alloc >= min_budget_needed; x_i * budget_i - pct * B_alloc ...
    # Standard linear form for: sum_{high_need} (budget_i * x_i) >= min_high_need_pct * sum(budget_i * x_i)
    # => sum_{high_need} ((1 - pct) * budget_i * x_i) - sum_{other} (pct * budget_i * x_i) >= 0

    hn_pct = min_high_need_pct / 100.0
    if hn_pct > 0.0:
        hn_constraint = solver.Constraint(0.0, solver.infinity(), "HighNeedAllocation")
        for i in range(num_projects):
            b_i = float(df_eligible.loc[i, "requested_budget"])
            is_hn = (df_eligible.loc[i, "overall_need_score"] >= 70.0)
            coeff = (1.0 - hn_pct) * b_i if is_hn else (-hn_pct * b_i)
            hn_constraint.SetCoefficient(x[i], coeff)

    rural_pct = min_rural_pct / 100.0
    if rural_pct > 0.0:
        rural_constraint = solver.Constraint(0.0, solver.infinity(), "RuralAllocation")
        for i in range(num_projects):
            b_i = float(df_eligible.loc[i, "requested_budget"])
            is_rural = (df_eligible.loc[i, "region_type"] in ["Rural", "Semi-Urban"])
            coeff = (1.0 - rural_pct) * b_i if is_rural else (-rural_pct * b_i)
            rural_constraint.SetCoefficient(x[i], coeff)

    # Sector Concentration: sum_{sec} (budget_i * x_i) <= max_sector_pct * sum(budget_i * x_i)
    # => sum_{sec} ((1 - max_pct) * budget_i * x_i) - sum_{other} (max_pct * budget_i * x_i) <= 0
    sec_pct = max_sector_pct / 100.0
    if sec_pct < 1.0:
        for sec in df_eligible["sector"].unique():
            sec_constraint = solver.Constraint(-solver.infinity(), 0.0, f"SectorMax_{sec}")
            for i in range(num_projects):
                b_i = float(df_eligible.loc[i, "requested_budget"])
                is_sec = (df_eligible.loc[i, "sector"] == sec)
                coeff = (1.0 - sec_pct) * b_i if is_sec else (-sec_pct * b_i)
                sec_constraint.SetCoefficient(x[i], coeff)

    # District Concentration: sum_{dist} (budget_i * x_i) <= max_district_pct * sum(budget_i * x_i)
    dist_pct = max_district_pct / 100.0
    if dist_pct < 1.0:
        for dist in df_eligible["district"].unique():
            dist_constraint = solver.Constraint(-solver.infinity(), 0.0, f"DistrictMax_{dist}")
            for i in range(num_projects):
                b_i = float(df_eligible.loc[i, "requested_budget"])
                is_dist = (df_eligible.loc[i, "district"] == dist)
                coeff = (1.0 - dist_pct) * b_i if is_dist else (-dist_pct * b_i)
                dist_constraint.SetCoefficient(x[i], coeff)

    # 7. Solve Problem
    solver.set_time_limit(10000) # 10 seconds limit
    result_status = solver.Solve()

    if result_status not in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
        # Diagnose infeasibility reasons
        reasons = []
        min_proj_cost = df_eligible["requested_budget"].min()
        if total_budget < min_proj_cost:
            reasons.append(f"Available budget (INR {total_budget:,.0f}) is lower than the cheapest eligible project (INR {min_proj_cost:,.0f}).")
        if min_high_need_pct > 0:
            reasons.append(f"High-need allocation requirement ({min_high_need_pct}%) cannot be satisfied alongside budget limit.")
        if min_rural_pct > 0:
            reasons.append(f"Rural allocation requirement ({min_rural_pct}%) is too restrictive for eligible candidate projects.")
        if max_sector_pct < 50:
            reasons.append(f"Maximum sector concentration cap ({max_sector_pct}%) is too low.")
        if max_district_pct < 50:
            reasons.append(f"Maximum district concentration cap ({max_district_pct}%) is too low.")

        return {
            "status": "INFEASIBLE",
            "message": "No feasible portfolio exists under the current constraints.",
            "reasons": reasons if reasons else ["Constraint combination is mathematically over-constrained."]
        }

    # 8. Extract Solution
    selected_indices = [i for i in range(num_projects) if x[i].solution_value() > 0.5]
    selected_df = df_eligible.iloc[selected_indices].copy()

    if selected_df.empty:
        return {
            "status": "INFEASIBLE",
            "message": "No feasible portfolio exists under the current constraints.",
            "reasons": ["Available budget is too small to fund any eligible candidate project."]
        }

    allocated_budget = selected_df["requested_budget"].sum()
    remaining_budget = total_budget - allocated_budget
    total_beneficiaries = selected_df["expected_beneficiaries"].sum()
    districts_covered = selected_df["district"].nunique()

    # Calculate actual percentage metrics for constraint verification
    high_need_alloc = selected_df[selected_df["overall_need_score"] >= 70.0]["requested_budget"].sum()
    high_need_pct_actual = (high_need_alloc / allocated_budget * 100.0) if allocated_budget > 0 else 0.0

    rural_alloc = selected_df[selected_df["region_type"].isin(["Rural", "Semi-Urban"])]["requested_budget"].sum()
    rural_pct_actual = (rural_alloc / allocated_budget * 100.0) if allocated_budget > 0 else 0.0

    max_sec_actual = (selected_df.groupby("sector")["requested_budget"].sum().max() / allocated_budget * 100.0) if allocated_budget > 0 else 0.0
    max_dist_actual = (selected_df.groupby("district")["requested_budget"].sum().max() / allocated_budget * 100.0) if allocated_budget > 0 else 0.0

    # Constraint pass/fail checks
    constraints_check = {
        "Budget Limit": {"status": "PASS", "detail": f"INR {allocated_budget:,.0f} / INR {total_budget:,.0f}"},
        "High-Need Allocation": {"status": "PASS" if high_need_pct_actual >= (min_high_need_pct - 0.1) else "FAIL", "detail": f"{high_need_pct_actual:.1f}% (Min {min_high_need_pct}%)"},
        "Rural Allocation": {"status": "PASS" if rural_pct_actual >= (min_rural_pct - 0.1) else "FAIL", "detail": f"{rural_pct_actual:.1f}% (Min {min_rural_pct}%)"},
        "Sector Concentration": {"status": "PASS" if max_sec_actual <= (max_sector_pct + 0.1) else "FAIL", "detail": f"Max Sector {max_sec_actual:.1f}% (Cap {max_sector_pct}%)"},
        "District Concentration": {"status": "PASS" if max_dist_actual <= (max_district_pct + 0.1) else "FAIL", "detail": f"Max District {max_dist_actual:.1f}% (Cap {max_district_pct}%)"},
        "Evidence Quality Filter": {"status": "PASS", "detail": f"Filter applied: '{min_evidence_quality}'"}
    }

    return {
        "status": "OPTIMAL",
        "message": "Recommended Portfolio Based on Selected Priorities and Constraints",
        "selected_df": selected_df,
        "summary": {
            "total_budget": total_budget,
            "allocated_budget": allocated_budget,
            "remaining_budget": remaining_budget,
            "projects_selected": len(selected_df),
            "expected_beneficiaries": total_beneficiaries,
            "districts_covered": districts_covered,
            "objective_value": solver.Objective().Value()
        },
        "constraints_check": constraints_check
    }
