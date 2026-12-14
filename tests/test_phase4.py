"""
Phase 4 Test Suite for core/need_gap_engine.py and pages/2_Regional_Need_Gap.py.
Validates funding gap calculations, weight combinations, and priority thresholds.
"""

import sys
import os
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_regional_need, load_csr_funding
from core.need_gap_engine import compute_regional_need_gap

def test_need_gap_engine():
    print("=================================================")
    print("TESTING NEED GAP ENGINE & FORMULAS (PHASE 4)")
    print("=================================================")

    df_n = load_regional_need()
    df_f = load_csr_funding()
    df_gap = compute_regional_need_gap(df_n, df_f)

    # 1. Output shape check
    assert len(df_gap) == len(df_n), "Row count mismatch after need gap calculation!"
    print(f"[TEST 1] Ingested {len(df_gap)} district rows.")

    # 2. Formula verification check
    print("\n[TEST 2] Verifying mathematical formula output...")
    for idx, row in df_gap.iterrows():
        expected_score = round(0.60 * row["norm_need"] + 0.40 * row["inverted_norm_funding"], 4)
        assert abs(row["funding_gap_score"] - expected_score) < 1e-3, f"Formula mismatch for district {row['district']}"

    print("[PASSED] Mathematical formula output verified for all districts.")

    # 3. Category threshold check
    print("\n[TEST 3] Verifying priority category thresholds...")
    high_count = len(df_gap[df_gap["gap_category"] == "High Priority Gap"])
    mod_count = len(df_gap[df_gap["gap_category"] == "Moderate Gap"])
    low_count = len(df_gap[df_gap["gap_category"] == "Lower Gap"])

    print(f" - High Priority Gap: {high_count}")
    print(f" - Moderate Gap: {mod_count}")
    print(f" - Lower Gap: {low_count}")

    assert (high_count + mod_count + low_count) == len(df_gap), "Total category count mismatch!"
    assert high_count > 0, "High priority gap category should contain at least 1 district!"

    print("[PASSED] Priority category classification verified.")

    print("\n=================================================")
    print("[SUCCESS] ALL NEED GAP ENGINE TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_need_gap_engine()
