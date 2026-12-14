"""
Test & Validation script for Phase 2 Data Loader and Metrics Engine.
Loads datasets, computes all metrics, checks for anomalies/nulls, and verifies multi-dimensional scoring rules.
"""

import sys
import os
import pandas as pd

# Add root directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_projects, load_regional_need, load_csr_funding, load_merged_dataset
from core.metrics_engine import compute_project_metrics

def run_tests():
    print("=" * 60)
    print("RUNNING PHASE 2 VALIDATION TESTS")
    print("=" * 60)

    # 1. Test Data Loader
    print("\n[TEST 1] Testing Data Loaders...")
    df_p = load_projects()
    df_n = load_regional_need()
    df_f = load_csr_funding()
    df_merged = load_merged_dataset()

    print(f"Projects count: {len(df_p)}")
    print(f"Regional Need count: {len(df_n)}")
    print(f"CSR Funding count: {len(df_f)}")
    print(f"Merged Dataset shape: {df_merged.shape}")

    assert len(df_merged) == len(df_p), "Merged dataset row count mismatch with projects!"
    print("[PASSED] Data Loaders successfully loaded and merged datasets.")

    # 2. Test Metrics Engine
    print("\n[TEST 2] Computing Project Metrics...")
    df_metrics = compute_project_metrics(df_merged)

    metric_cols = [
        "raw_cost_efficiency", "cost_efficiency_score",
        "evidence_score", "risk_score", "beneficiary_reach_score",
        "regional_need_score", "funding_gap_score"
    ]

    for col in metric_cols:
        assert col in df_metrics.columns, f"Missing metric column: {col}"
        assert df_metrics[col].isnull().sum() == 0, f"Null values detected in metric: {col}"

    print("[PASSED] All metric columns generated with 0 null values.")

    # 3. Check Metric Value Ranges
    print("\n[TEST 3] Verifying Metric Value Boundaries...")
    score_cols = [
        "cost_efficiency_score", "evidence_score",
        "risk_score", "beneficiary_reach_score",
        "regional_need_score", "funding_gap_score"
    ]

    for col in score_cols:
        min_val = df_metrics[col].min()
        max_val = df_metrics[col].max()
        print(f" - {col:25s}: Min = {min_val:.3f}, Max = {max_val:.3f}")
        assert min_val >= 0.0 and max_val <= 1.0, f"Metric {col} out of range [0, 1]!"

    print("[PASSED] All normalized metrics strictly bounded within [0.0, 1.0].")

    # 4. Check Categorical Mapping Logic
    print("\n[TEST 4] Verifying Evidence & Risk Mapping...")
    # High Evidence -> 1.0, Low Risk -> 1.0
    sample_high_ev = df_metrics[df_metrics["evidence_quality"] == "High"]["evidence_score"].iloc[0]
    sample_low_risk = df_metrics[df_metrics["execution_risk"] == "Low"]["risk_score"].iloc[0]
    assert sample_high_ev == 1.0, f"Expected High evidence = 1.0, got {sample_high_ev}"
    assert sample_low_risk == 1.0, f"Expected Low risk = 1.0, got {sample_low_risk}"

    print("[PASSED] Categorical score mappings verified.")

    # 5. Display Sample Output Rows
    print("\n[SAMPLE METRICS TABLE]")
    cols_to_print = [
        "project_id", "project_name", "district", "requested_budget",
        "expected_beneficiaries", "cost_efficiency_score",
        "evidence_score", "risk_score", "regional_need_score", "funding_gap_score"
    ]
    print(df_metrics[cols_to_print].head(5).to_string(index=False))

    print("\n=================================================")
    print("[SUCCESS] ALL PHASE 2 VALIDATION TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    run_tests()
