"""
Phase 8 Test Suite for core/scenario_engine.py and pages/5_What_If_Simulator.py.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics
from core.priority_engine import DEFAULT_PRIORITIES, ALL_SECTORS, normalize_weights
from core.scenario_engine import compare_scenarios

def test_scenario_engine():
    print("=================================================")
    print("TESTING SCENARIO ENGINE & WHAT-IF SIMULATOR")
    print("=================================================")

    df_projects = compute_project_metrics(load_merged_dataset())
    norm_w, _ = normalize_weights(DEFAULT_PRIORITIES)

    params_a = {
        "total_budget": 10000000, # ₹1 Crore
        "normalized_weights": norm_w,
        "preferred_sectors": ALL_SECTORS,
        "min_high_need_pct": 0,
        "min_rural_pct": 0,
        "min_evidence_quality": "All"
    }

    params_b = {
        "total_budget": 5000000, # ₹50 Lakhs (50% Budget reduction)
        "normalized_weights": norm_w,
        "preferred_sectors": ALL_SECTORS,
        "min_high_need_pct": 0,
        "min_rural_pct": 0,
        "min_evidence_quality": "All"
    }

    print("\n[TEST 1] Running Scenario A (INR 1Cr) vs Scenario B (INR 50L)...")
    res = compare_scenarios(df_projects, params_a, params_b)

    assert res["status"] == "SUCCESS", "Scenario comparison failed!"
    
    comp = res["comparison"]
    deltas = res["deltas"]

    print(f" - Scenario A Selected: {res['res_a']['summary']['projects_selected']} projects")
    print(f" - Scenario B Selected: {res['res_b']['summary']['projects_selected']} projects")
    print(f" - Common Projects: {comp['common_count']}")
    print(f" - Projects Dropped: {comp['removed_count']}")
    print(f" - Projects Added: {comp['added_count']}")
    print(f" - Budget Delta: INR {deltas['budget_delta']:,.0f}")
    
    print("\n[TEST 2] Verifying Narrative Output...")
    narrative_print = res["narrative"].replace("₹", "INR ")
    print(f"Narrative:\n'{narrative_print}'")

    assert "Scenario A" in res["narrative"], "Narrative missing Scenario A reference!"
    assert "Scenario B" in res["narrative"], "Narrative missing Scenario B reference!"

    print("\n=================================================")
    print("[SUCCESS] ALL SCENARIO ENGINE TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_scenario_engine()
