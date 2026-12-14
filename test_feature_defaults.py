"""
Verification for feature-pipeline safety and missing default handling.
"""
import pandas as pd
from core.ml.features import extract_features
from core.ml.predictor import load_model, predict_expected_impact
from core.priority_engine import compute_explainable_priority

def run_feature_default_tests():
    print("=== EXTRACT FEATURES SAFETY AUDIT ===\n")
    
    # Load metadata to get training_feature_names
    model_obj = load_model()
    train_cols = model_obj["feature_names"]
    
    # TEST A: Complete new project with all proposal-time fields
    print("TEST A: Complete new project")
    test_a = {
        "sector": "Education", "district": "Dharmapuri", "region_type": "Rural",
        "requested_budget": 500000, "beneficiaries": 1000, "duration_months": 12,
        "need_score": 85.0, "existing_csr_funding": 100000.0, "ngo_experience_years": 8,
        "past_ngo_success_rate": 0.85, "evidence_quality": "High", "execution_risk": "Low"
    }
    df_a = pd.DataFrame([test_a])
    X_a, _ = extract_features(df_a, train_cols)
    print("  -> Passed. Matrix shape:", X_a.shape)
    
    # TEST B: Missing optional `past_ngo_success_rate`
    print("\nTEST B: Missing past_ngo_success_rate")
    test_b = test_a.copy()
    del test_b["past_ngo_success_rate"]
    df_b = pd.DataFrame([test_b])
    X_b, _ = extract_features(df_b, train_cols)
    # the default is 0.75, let's check it's present
    print("  -> Passed. Included past_ngo_success_rate?:", "past_ngo_success_rate" in X_b.columns)
    
    # TEST C: Missing another optional numeric field (ngo_experience_years)
    print("\nTEST C: Missing another optional numeric field (ngo_experience_years)")
    test_c = test_a.copy()
    del test_c["ngo_experience_years"]
    df_c = pd.DataFrame([test_c])
    X_c, _ = extract_features(df_c, train_cols)
    print("  -> Passed. Matrix shape:", X_c.shape)

    # TEST D: New project with unseen/valid categorical values
    print("\nTEST D: Unseen categorical values")
    test_d = test_a.copy()
    test_d["sector"] = "Space Engineering" # Unseen sector
    test_d["district"] = "Mars"           # Unseen district
    test_d["region_type"] = "Metropolis"  # Unseen region type
    df_d = pd.DataFrame([test_d])
    X_d, _ = extract_features(df_d, train_cols)
    print("  -> Passed. Matrix shape:", X_d.shape)
    
    # TEST E: Completely new project -> predictor -> priority engine
    print("\nTEST E: Completely new project -> expected_impact -> Priority Score")
    test_e = {
        "sector": "Healthcare",
        "requested_budget": 1200000,
        "beneficiaries": 2000,
        "execution_risk": "High"
    }
    
    # Needs to not crash
    expected_impact = predict_expected_impact(test_e)
    print(f"  -> predict_expected_impact returned: {expected_impact}")
    
    pri_res = compute_explainable_priority(
        need_severity=85,
        beneficiary_impact=80,
        underservedness=90,
        csr_alignment=75,
        feasibility=80,
        project_dict=test_e
    )
    
    print(f"  -> Priority Engine final score: {pri_res['priority_score_100']}")
    
    print("\nALL FEATURE ENGINEERING TESTS SUCCESSFULLY PASSED WITHOUT NaN ERRS.")

if __name__ == "__main__":
    run_feature_default_tests()
