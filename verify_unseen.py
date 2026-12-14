"""
Script to verify ML pipeline exactly as requested in Final Audit.
Runs end-to-end integration: 5 unseen projects -> predict -> explain -> priority -> OR-Tools.
"""
import pandas as pd
from core.ml.predictor import load_model, predict_expected_impact
from core.ml.explainability import explain_prediction
from core.priority_engine import compute_explainable_priority, normalize_weights, DEFAULT_PRIORITIES
from core.optimizer import run_portfolio_optimization
from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics

def run_tests():
    print("=== FINAL INTEGRATION AUDIT ===")
    
    # Reload model artifact in fresh process
    model_obj = load_model()
    print("Model loaded successfully:", model_obj["selected_model_name"])
    
    # 5 unseen projects WITHOUT post-project features
    unseen_projs = [
        {"project_id": "AUDIT-01", "project_name": "Rural Solar", "sector": "Environment", "district": "Dharmapuri", "region_type": "Rural", "requested_budget": 500000, "beneficiaries": 1000, "duration_months": 12, "need_score": 85.0, "existing_csr_funding": 100000.0, "ngo_experience_years": 8, "past_ngo_success_rate": 0.85, "evidence_quality": "High", "execution_risk": "Low"},
        {"project_id": "AUDIT-02", "project_name": "Urban Tech", "sector": "Education", "district": "Chennai", "region_type": "Urban", "requested_budget": 2000000, "beneficiaries": 5000, "duration_months": 24, "need_score": 40.0, "existing_csr_funding": 50000000.0, "ngo_experience_years": 10, "past_ngo_success_rate": 0.90, "evidence_quality": "High", "execution_risk": "Low"},
        {"project_id": "AUDIT-03", "project_name": "Water Wells", "sector": "Clean Water", "district": "Ramanathapuram", "region_type": "Rural", "requested_budget": 800000, "beneficiaries": 2500, "duration_months": 6, "need_score": 92.0, "existing_csr_funding": 50000.0, "ngo_experience_years": 4, "past_ngo_success_rate": 0.70, "evidence_quality": "Medium", "execution_risk": "Medium"},
        {"project_id": "AUDIT-04", "project_name": "Mobile Clinic", "sector": "Healthcare", "district": "Salem", "region_type": "Semi-Urban", "requested_budget": 1500000, "beneficiaries": 3000, "duration_months": 12, "need_score": 75.0, "existing_csr_funding": 1000000.0, "ngo_experience_years": 3, "past_ngo_success_rate": 0.65, "evidence_quality": "Medium", "execution_risk": "High"},
        {"project_id": "AUDIT-05", "project_name": "Women Skills", "sector": "Women Empowerment", "district": "Madurai", "region_type": "Urban", "requested_budget": 300000, "beneficiaries": 150, "duration_months": 6, "need_score": 60.0, "existing_csr_funding": 500000.0, "ngo_experience_years": 6, "past_ngo_success_rate": 0.80, "evidence_quality": "Low", "execution_risk": "Medium"}
    ]
    
    predictions = []
    print("\n--- 5 Unseen Project Predictions ---")
    for p in unseen_projs:
        impact = predict_expected_impact(p)
        predictions.append(impact)
        print(f"{p['project_id']} Output Impact: {impact}")
        
    print("\n--- Example Explanation (AUDIT-01) ---")
    exp = explain_prediction(unseen_projs[0])
    print(exp["top_positive_drivers"])
    
    print("\n--- Compute Priority using Predicted Impact ---")
    
    # Priority engine test for AUDIT-01
    p1 = unseen_projs[0]
    p1_impact = predictions[0]
    pri_res = compute_explainable_priority(
        need_severity=p1["need_score"],
        beneficiary_impact=80.0, # Dummy for reach score
        underservedness=90.0,
        csr_alignment=85.0,
        feasibility=p1["past_ngo_success_rate"]*100,
        expected_impact=p1_impact
    )
    print("Priority Engine returned:", pri_res["priority_score_100"])
    
    # Setup for OR-Tools test
    df_existing = compute_project_metrics(load_merged_dataset())
    
    # Inject one unseen project into the portfolio DataFrame
    new_proj_row = p1.copy()
    new_proj_row["expected_beneficiaries"] = p1["beneficiaries"]
    new_proj_row["overall_need_score"] = p1["need_score"]
    new_proj_row["regional_need_score"] = p1["need_score"] / 100.0
    new_proj_row["beneficiary_reach_score"] = 0.8
    new_proj_row["evidence_score"] = 1.0
    new_proj_row["risk_score"] = 0.85
    new_proj_row["funding_gap_score"] = 0.9
    new_proj_row["expected_impact"] = p1_impact

    df_combined = pd.concat([df_existing, pd.DataFrame([new_proj_row])], ignore_index=True)
    
    norm_w, _ = normalize_weights(DEFAULT_PRIORITIES)
    opt_res = run_portfolio_optimization(
        df_projects=df_combined,
        total_budget=5000000,
        normalized_weights=norm_w,
        preferred_sectors=["Environment", "Healthcare"]
    )
    
    selected_ids = list(opt_res["selected_df"]["project_id"]) if opt_res["status"] == "OPTIMAL" else []
    print("\n--- End-To-End E2E ---")
    print(f"Expected Impact -> {p1_impact}")
    print(f"Final CSR Score -> {pri_res['priority_score_100']}")
    print(f"OR-Tools Portfolio Selected? -> {'YES' if 'AUDIT-01' in selected_ids else 'NO'}")
    
if __name__ == "__main__":
    run_tests()
