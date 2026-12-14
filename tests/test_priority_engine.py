"""
Test Suite for core/priority_engine.py.
Verifies:
1. 5-Component Priority Weight Calculation (Need Severity 25%, Beneficiary Impact 25%, Underservedness 20%, CSR Alignment 15%, Feasibility 15%)
2. Component Breakdown Outputs
3. Understandable Reason Generation
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.priority_engine import compute_explainable_priority, normalize_weights, INITIAL_PRIORITY_WEIGHTS

def test_priority_engine():
    print("=================================================")
    print("TESTING PROJECT PRIORITY SCORING ENGINE")
    print("=================================================")

    # Test 1: Standard Balanced Project Scoring
    res1 = compute_explainable_priority(
        need_severity=92,
        beneficiary_impact=95,
        underservedness=98,
        csr_alignment=90,
        feasibility=88
    )

    print(f"\n[TEST 1] Priority Score: {res1['priority_score_100']:.1f}/100")
    print("Breakdown:", res1['breakdown'])
    print("Reason:", res1['summary_reason'])

    # Expected calculation: (0.25*92) + (0.25*95) + (0.20*98) + (0.15*90) + (0.15*88) = 23 + 23.75 + 19.6 + 13.5 + 13.2 = 93.05 -> 93.1
    assert abs(res1["priority_score_100"] - 93.1) <= 0.2, f"Expected ~93.1, got {res1['priority_score_100']}"
    assert res1["breakdown"]["need_severity"] == 92.0
    assert res1["breakdown"]["underservedness"] == 98.0
    assert "severe healthcare need" in res1["summary_reason"] or "severe social deficit" in res1["summary_reason"]
    print(" [PASSED] Test 1 completed successfully.")

    # Test 2: Low-Need Project
    res2 = compute_explainable_priority(
        need_severity=40,
        beneficiary_impact=30,
        underservedness=20,
        csr_alignment=50,
        feasibility=60
    )
    print(f"\n[TEST 2] Low-Need Priority Score: {res2['priority_score_100']:.1f}/100")
    assert res2["priority_score_100"] < 50.0, "Low-need project score should be below 50"
    print(" [PASSED] Test 2 completed successfully.")

    # Test 3: Weight Normalization
    raw_weights = {"need_severity": 25, "beneficiary_impact": 25, "underservedness": 20, "csr_alignment": 15, "feasibility": 15}
    norm_w, is_valid = normalize_weights(raw_weights)
    assert is_valid is True
    assert sum(norm_w.values()) == 1.0
    print(" [PASSED] Test 3 weight normalization verified.")

    print("\n=================================================")
    print("[SUCCESS] ALL PRIORITY ENGINE TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_priority_engine()
