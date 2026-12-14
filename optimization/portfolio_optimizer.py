"""
Enhanced Portfolio Optimizer for ImpactLensMap.

Uses Deep Learning predicted impact scores as input to OR-Tools
MILP optimization for portfolio selection.

Project Utility =
    w1 × Predicted Impact
  + w2 × Community Need
  + w3 × Funding Gap
  + w4 × Organization Priority
  + w5 × Feasibility

Then maximize total portfolio utility subject to constraints.

IMPORTANT: This is a decision-support score, NOT a guaranteed
prediction of actual social impact.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from ortools.linear_solver import pywraplp


def compute_project_utility(
    project: Dict[str, Any],
    weights: Dict[str, float],
) -> float:
    """
    Compute transparent project utility score.
    
    Formula:
        Utility = w1*impact + w2*need + w3*gap + w4*priority + w5*feasibility
    """
    utility = (
        weights.get("predicted_impact", 0.40) * float(project.get("predicted_impact", 0.5))
        + weights.get("community_need", 0.25) * float(project.get("community_need", 0.5))
        + weights.get("funding_gap", 0.15) * float(project.get("funding_gap", 0.5))
        + weights.get("org_priority", 0.10) * float(project.get("organization_priority", 0.5))
        + weights.get("feasibility", 0.10) * float(project.get("implementation_feasibility", 0.5))
    )
    return round(utility, 6)


def run_enhanced_optimization(
    projects: List[Dict[str, Any]],
    total_budget: float,
    weights: Optional[Dict[str, float]] = None,
    max_projects: int = 50,
    min_sector_count: int = 0,
    max_sector_pct: float = 100.0,
    max_region_pct: float = 100.0,
    max_risk_threshold: float = 1.0,
) -> Dict[str, Any]:
    """
    Run enhanced portfolio optimization using OR-Tools.
    
    Uses predicted impact scores from the Deep Learning model
    as optimization inputs.
    
    Parameters:
        projects: List of project dicts with predicted_impact scores
        total_budget: Maximum total CSR budget (INR)
        weights: Optimization weights for utility computation
        max_projects: Maximum number of projects to select
        min_sector_count: Minimum number of different sectors
        max_sector_pct: Max % budget for any single sector
        max_region_pct: Max % budget for any single state
        max_risk_threshold: Maximum acceptable risk score (0-1)
        
    Returns:
        Optimization result dictionary
    """
    if weights is None:
        weights = {
            "predicted_impact": 0.40,
            "community_need": 0.25,
            "funding_gap": 0.15,
            "org_priority": 0.10,
            "feasibility": 0.10,
        }
    
    # Normalize weights
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {k: v / total_w for k, v in weights.items()}
    
    # Filter projects by risk threshold
    eligible = [p for p in projects if float(p.get("project_risk", 0.5)) <= max_risk_threshold]
    
    if not eligible:
        return {
            "status": "INFEASIBLE",
            "message": "No projects meet the risk threshold requirement.",
            "reasons": [f"All projects exceed risk threshold of {max_risk_threshold}"],
        }
    
    # Compute utility scores
    for p in eligible:
        p["utility_score"] = compute_project_utility(p, weights)
    
    # ── Create OR-Tools Solver ──
    solver = pywraplp.Solver.CreateSolver("CBC")
    if not solver:
        return {
            "status": "ERROR",
            "message": "OR-Tools CBC solver initialization failed.",
            "reasons": ["Solver not available"],
        }
    
    n = len(eligible)
    
    # Decision variables: x[i] ∈ {0, 1}
    x = [solver.IntVar(0, 1, f"x_{i}") for i in range(n)]
    
    # ── Objective: Maximize total portfolio utility ──
    objective = solver.Objective()
    for i in range(n):
        objective.SetCoefficient(x[i], float(eligible[i]["utility_score"]))
    objective.SetMaximization()
    
    # ── Constraints ──
    
    # C1: Total budget constraint
    budget_ct = solver.Constraint(0.0, float(total_budget), "TotalBudget")
    for i in range(n):
        budget_ct.SetCoefficient(x[i], float(eligible[i].get("requested_budget", 0)))
    
    # C2: Maximum number of projects
    if max_projects < n:
        max_proj_ct = solver.Constraint(0, max_projects, "MaxProjects")
        for i in range(n):
            max_proj_ct.SetCoefficient(x[i], 1)
    
    # C3: Sector concentration cap
    sec_pct = max_sector_pct / 100.0
    if sec_pct < 1.0:
        sectors_unique = set(p.get("sector", "Unknown") for p in eligible)
        for sec in sectors_unique:
            sec_ct = solver.Constraint(-solver.infinity(), 0.0, f"SectorCap_{sec}")
            for i in range(n):
                b_i = float(eligible[i].get("requested_budget", 0))
                is_sec = eligible[i].get("sector", "") == sec
                coeff = (1.0 - sec_pct) * b_i if is_sec else -sec_pct * b_i
                sec_ct.SetCoefficient(x[i], coeff)
    
    # C4: Geographic concentration cap
    reg_pct = max_region_pct / 100.0
    if reg_pct < 1.0:
        states_unique = set(p.get("state", "Unknown") for p in eligible)
        for st in states_unique:
            reg_ct = solver.Constraint(-solver.infinity(), 0.0, f"StateCap_{st}")
            for i in range(n):
                b_i = float(eligible[i].get("requested_budget", 0))
                is_st = eligible[i].get("state", "") == st
                coeff = (1.0 - reg_pct) * b_i if is_st else -reg_pct * b_i
                reg_ct.SetCoefficient(x[i], coeff)
    
    # ── Solve ──
    solver.set_time_limit(15000)  # 15 seconds
    status = solver.Solve()
    
    if status not in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
        # Diagnose
        reasons = []
        min_cost = min(float(p.get("requested_budget", float('inf'))) for p in eligible)
        if total_budget < min_cost:
            reasons.append(f"Budget (₹{total_budget:,.0f}) is less than cheapest project (₹{min_cost:,.0f})")
        if max_sector_pct < 30:
            reasons.append(f"Sector cap ({max_sector_pct}%) may be too restrictive")
        if max_region_pct < 30:
            reasons.append(f"Region cap ({max_region_pct}%) may be too restrictive")
        if not reasons:
            reasons.append("Constraint combination is over-constrained")
        
        return {
            "status": "INFEASIBLE",
            "message": "No feasible portfolio under current constraints.",
            "reasons": reasons,
        }
    
    # ── Extract Results ──
    selected = [eligible[i] for i in range(n) if x[i].solution_value() > 0.5]
    
    if not selected:
        return {
            "status": "INFEASIBLE",
            "message": "Solver found no projects to select.",
            "reasons": ["Budget insufficient for any eligible project"],
        }
    
    allocated_budget = sum(float(p.get("requested_budget", 0)) for p in selected)
    remaining_budget = total_budget - allocated_budget
    total_beneficiaries = sum(int(p.get("beneficiaries", 0)) for p in selected)
    avg_impact = np.mean([float(p.get("predicted_impact", 0.5)) for p in selected])
    
    sectors = set(p.get("sector", "") for p in selected)
    states = set(p.get("state", "") for p in selected)
    
    # Constraint verification
    max_sec_alloc = 0
    max_reg_alloc = 0
    if allocated_budget > 0:
        sec_allocs = {}
        reg_allocs = {}
        for p in selected:
            b = float(p.get("requested_budget", 0))
            sec_allocs[p.get("sector", "")] = sec_allocs.get(p.get("sector", ""), 0) + b
            reg_allocs[p.get("state", "")] = reg_allocs.get(p.get("state", ""), 0) + b
        max_sec_alloc = max(sec_allocs.values()) / allocated_budget * 100
        max_reg_alloc = max(reg_allocs.values()) / allocated_budget * 100
    
    return {
        "status": "OPTIMAL",
        "message": "Recommended portfolio under selected constraints",
        "selected_projects": selected,
        "summary": {
            "total_budget": total_budget,
            "allocated_budget": allocated_budget,
            "remaining_budget": remaining_budget,
            "budget_utilization_pct": round(allocated_budget / total_budget * 100, 1) if total_budget > 0 else 0,
            "projects_selected": len(selected),
            "total_eligible": n,
            "total_beneficiaries": total_beneficiaries,
            "average_predicted_impact": round(float(avg_impact), 4),
            "sectors_covered": len(sectors),
            "states_covered": len(states),
            "objective_value": round(solver.Objective().Value(), 6),
        },
        "constraints_check": {
            "Budget": {"status": "PASS", "detail": f"₹{allocated_budget:,.0f} / ₹{total_budget:,.0f}"},
            "Max Projects": {"status": "PASS", "detail": f"{len(selected)} / {max_projects}"},
            "Sector Cap": {
                "status": "PASS" if max_sec_alloc <= max_sector_pct + 0.1 else "FAIL",
                "detail": f"Max sector: {max_sec_alloc:.1f}% (cap: {max_sector_pct}%)",
            },
            "Region Cap": {
                "status": "PASS" if max_reg_alloc <= max_region_pct + 0.1 else "FAIL",
                "detail": f"Max region: {max_reg_alloc:.1f}% (cap: {max_region_pct}%)",
            },
            "Risk Threshold": {
                "status": "PASS",
                "detail": f"All selected projects below {max_risk_threshold} risk",
            },
        },
        "weights_used": weights,
        "disclaimer": (
            "AI-generated decision support — final funding decisions "
            "remain with human CSR reviewers."
        ),
    }
