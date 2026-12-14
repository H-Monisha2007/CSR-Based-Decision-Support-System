"""
Phase 6 Test Suite for core/optimizer.py.
Tests 3 core scenarios:
1. Scenario 1: ₹1 Crore budget (Standard optimization)
2. Scenario 2: ₹50 Lakhs budget (Constrained budget optimization)
3. Scenario 3: Impossible / Infeasible constraints (Graceful infeasibility handling)
"""

import sys
import os
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics
from core.priority_engine import DEFAULT_PRIORITIES, ALL_SECTORS, normalize_weights
from core.optimizer import run_portfolio_optimization

def test_optimizer_scenarios():
    print("=================================================")
    print("TESTING GOOGLE OR-TOOLS PORTFOLIO OPTIMIZER")
    print("=================================================")

    df_projects = compute_project_metrics(load_merged_dataset())
    norm_w, _ = normalize_weights(DEFAULT_PRIORITIES)

    # ---------------------------------------------------
    # SCENARIO 1: ₹1 Crore Budget (Standard Case)
    # ---------------------------------------------------
    print("\n[TEST 1] Running Scenario 1: INR 1 Crore Budget...")
    res_1 = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=10000000,
        normalized_weights=norm_w,
        preferred_sectors=ALL_SECTORS,
        min_high_need_pct=0,
        min_rural_pct=0,
        max_sector_pct=100,
        max_district_pct=100,
        min_evidence_quality="All"
    )

    assert res_1["status"] in ["OPTIMAL", "FEASIBLE"], "Scenario 1 optimization failed!"
    assert res_1["summary"]["allocated_budget"] <= 10000000, "Allocated budget exceeds ₹1 Crore limit!"
    assert res_1["summary"]["projects_selected"] > 0, "No projects selected for ₹1 Crore budget!"
    print(f" - Selected {res_1['summary']['projects_selected']} projects.")
    print(f" - Allocated: INR {res_1['summary']['allocated_budget']:,.0f} / Remaining: INR {res_1['summary']['remaining_budget']:,.0f}")
    print(" [PASSED] Scenario 1 completed successfully.")

    # ---------------------------------------------------
    # SCENARIO 2: ₹50 Lakhs Budget (Tighter Budget Case)
    # ---------------------------------------------------
    print("\n[TEST 2] Running Scenario 2: INR 50 Lakhs Budget...")
    res_2 = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=5000000,
        normalized_weights=norm_w,
        preferred_sectors=ALL_SECTORS,
        min_high_need_pct=0,
        min_rural_pct=0,
        max_sector_pct=100,
        max_district_pct=100,
        min_evidence_quality="All"
    )

    assert res_2["status"] in ["OPTIMAL", "FEASIBLE"], "Scenario 2 optimization failed!"
    assert res_2["summary"]["allocated_budget"] <= 5000000, "Allocated budget exceeds ₹50 Lakhs limit!"
    print(f" - Selected {res_2['summary']['projects_selected']} projects.")
    print(f" - Allocated: INR {res_2['summary']['allocated_budget']:,.0f}")
    print(" [PASSED] Scenario 2 completed successfully.")

    # ---------------------------------------------------
    # SCENARIO 3: Impossible Constraints (Infeasible Case)
    # ---------------------------------------------------
    print("\n[TEST 3] Running Scenario 3: Impossible Constraints...")
    # Budget ₹100k with High Evidence requirement — cheapest High Evidence project is > ₹500k
    res_3 = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=100000, # ₹1 Lakh is smaller than any eligible High Evidence project
        normalized_weights=norm_w,
        preferred_sectors=ALL_SECTORS,
        min_high_need_pct=0,
        min_rural_pct=0,
        max_sector_pct=100,
        max_district_pct=100,
        min_evidence_quality="High Only"
    )

    assert res_3["status"] == "INFEASIBLE", "Scenario 3 should be flagged as INFEASIBLE!"
    assert len(res_3["reasons"]) > 0, "Infeasible result must provide explanation reasons!"
    print(f" - Correctly returned INFEASIBLE status.")
    print(f" - Infeasibility Diagnosis Reason: '{res_3['reasons'][0]}'")
    print(" [PASSED] Scenario 3 handled infeasibility gracefully without crashing.")

    print("\n=================================================")
    print("[SUCCESS] ALL OPTIMIZER SCENARIO TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_optimizer_scenarios()
