"""
Phase 5 Test Suite for core/priority_engine.py and Session State priority persistence.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.priority_engine import DEFAULT_PRIORITIES, ALL_SECTORS, normalize_weights, get_priority_summary

def test_priority_engine():
    print("=================================================")
    print("TESTING PRIORITY ENGINE & WEIGHT NORMALIZATION")
    print("=================================================")

    # 1. Normal Equal Weights Test
    raw_equal = {k: 50 for k in DEFAULT_PRIORITIES}
    norm_eq, valid_eq = normalize_weights(raw_equal)
    
    assert valid_eq is True, "Equal weights should be valid!"
    assert len(norm_eq) == len(DEFAULT_PRIORITIES), "Dimension count mismatch!"
    assert abs(sum(norm_eq.values()) - 1.0) < 1e-3, "Sum of normalized weights must equal 1.0!"
    print(f"[TEST 1] Equal weights normalized correctly to {list(norm_eq.values())[0]:.4f} each.")

    # 2. All Zero Sliders Safety Test
    raw_zeros = {k: 0 for k in DEFAULT_PRIORITIES}
    norm_zero, valid_zero = normalize_weights(raw_zeros)
    
    assert valid_zero is False, "All-zero weights must be invalid!"
    print("[TEST 2] All-zero weights correctly flagged as invalid.")

    # 3. Custom Skewed Priority Test
    raw_custom = {
        "social_need": 100,
        "beneficiary_reach": 0,
        "cost_efficiency": 0,
        "evidence_quality": 0,
        "risk_reduction": 0,
        "funding_gap": 0,
        "rural_priority": 0
    }
    norm_cust, valid_cust = normalize_weights(raw_custom)
    assert valid_cust is True
    assert norm_cust["social_need"] == 1.0
    print("[TEST 3] Skewed single priority correctly receives 100% (1.0) weight.")

    # 4. Summary Generator Test
    summary = get_priority_summary(norm_eq, ALL_SECTORS[:3])
    print(f"[TEST 4] Priority summary generated: '{summary}'")

    print("\n=================================================")
    print("[SUCCESS] ALL PRIORITY ENGINE TESTS PASSED!")
    print("=================================================")

if __name__ == "__main__":
    test_priority_engine()
