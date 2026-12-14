"""
Phase 3 Streamlit Page Test Suite for pages/1_Project_Explorer.py
Simulates filtering, search, empty results, and metrics verification.
"""

import sys
import os
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics

def test_explorer_logic():
    print("=================================================")
    print("TESTING PROJECT EXPLORER (PAGE 1) LOGIC & DATA")
    print("=================================================")

    df = compute_project_metrics(load_merged_dataset())

    # 1. Search Filter Test
    search_q = "Literacy"
    res_search = df[df["project_name"].str.contains(search_q, case=False) | df["ngo_name"].str.contains(search_q, case=False)]
    print(f"[TEST 1] Search query '{search_q}' returned {len(res_search)} rows.")
    assert len(res_search) > 0, "Search term should find matching projects!"

    # 2. Categorical Multi-Filter Test
    sector_q = "Education"
    evidence_q = "High"
    res_filter = df[(df["sector"] == sector_q) & (df["evidence_quality"] == evidence_q)]
    print(f"[TEST 2] Sector '{sector_q}' + Evidence '{evidence_q}' returned {len(res_filter)} rows.")
    assert len(res_filter) > 0, "Multi-filter returned 0 projects!"

    # 3. Empty Result Safety Test
    res_empty = df[(df["sector"] == "NonExistentSector")]
    print(f"[TEST 3] Empty result returned {len(res_empty)} rows.")
    assert len(res_empty) == 0, "Empty result test failed!"

    # 4. Multi-dimensional Trade-Off Fields Presence Check
    tradeoff_fields = [
        "beneficiary_reach_score", "cost_efficiency_score",
        "evidence_score", "risk_score", "regional_need_score", "funding_gap_score"
    ]

    for field in tradeoff_fields:
        assert field in df.columns, f"Missing required trade-off score: {field}"
        assert df[field].isnull().sum() == 0, f"Null values found in {field}"

    print("[PASSED] All trade-off score dimensions present with 0 nulls.")

    print("\n=================================================")
    print("[SUCCESS] ALL PROJECT EXPLORER LOGIC TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_explorer_logic()
