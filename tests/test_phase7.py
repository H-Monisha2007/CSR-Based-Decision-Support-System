"""
Phase 7 Test Suite for core/explainability_engine.py.
Verifies portfolio summary generation, selected project explanations, and non-selection explanations.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics
from core.priority_engine import DEFAULT_PRIORITIES, ALL_SECTORS, normalize_weights
from core.optimizer import run_portfolio_optimization
from core.explainability_engine import (
    explain_selected_project,
    explain_unselected_project,
    generate_portfolio_explanation
)

def test_explainability():
    print("=================================================")
    print("TESTING EXPLAINABILITY ENGINE (PHASE 7)")
    print("=================================================")

    df_projects = compute_project_metrics(load_merged_dataset())
    norm_w, _ = normalize_weights(DEFAULT_PRIORITIES)

    # Run solver
    res = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=10000000,
        normalized_weights=norm_w,
        preferred_sectors=ALL_SECTORS
    )

    summary = res["summary"]
    selected_df = res["selected_df"]
    unselected_df = df_projects[~df_projects["project_id"].isin(selected_df["project_id"])]

    # 1. Portfolio Summary Explanation Test
    print("\n[TEST 1] Testing Portfolio Summary Generation...")
    port_text = generate_portfolio_explanation(summary, selected_df, len(df_projects))
    port_text_print = port_text.replace("₹", "INR ")
    print(f"Summary Text:\n'{port_text_print}'")
    assert f"{summary['projects_selected']}" in port_text, "Summary text missing project count!"
    print("[PASSED] Portfolio summary text generated with factual metrics.")

    # 2. Selected Project Explanation Test
    print("\n[TEST 2] Testing Selected Project Rationale...")
    sample_sel = selected_df.iloc[0]
    reasons_sel = explain_selected_project(sample_sel, norm_w, ALL_SECTORS)
    print(f"Project '{sample_sel['project_id']}' Reasons:")
    for r in reasons_sel:
        print(f" - {r}")
    assert len(reasons_sel) > 0, "Selected project explanation list is empty!"
    print("[PASSED] Factual selection reasons generated.")

    # 3. Unselected Project Explanation Test
    print("\n[TEST 3] Testing Unselected Project Context...")
    sample_unsel = unselected_df.iloc[0]
    reasons_unsel = explain_unselected_project(sample_unsel, summary, norm_w, ALL_SECTORS)
    print(f"Unselected Project '{sample_unsel['project_id']}' Reasons:")
    for r in reasons_unsel:
        print(f" - {r.replace('₹', 'INR ')}")
    assert len(reasons_unsel) > 0, "Unselected project explanation list is empty!"
    print("[PASSED] Neutral non-selection context generated.")

    print("\n=================================================")
    print("[SUCCESS] ALL EXPLAINABILITY ENGINE TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_explainability()
