"""
End-to-End & Sanity Test Suite for ImpactLens AI ML Pipeline.

Executes:
1. End-to-End test of a completely NEW project without post-project outcome features.
2. Controlled Sanity Tests (NGO experience, Execution Risk, Beneficiary count, Need score, Sector).
3. Data Leakage verification.
4. Explainability verification.
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np

# Ensure parent path in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.ml.predictor import load_model, predict_expected_impact, predict_expected_impact_batch
from core.ml.explainability import explain_prediction
from core.ml.features import extract_features, LEAKAGE_COLUMNS
from core.priority_engine import compute_explainable_priority, normalize_weights, DEFAULT_PRIORITIES
from core.optimizer import run_portfolio_optimization
from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics


class TestMLPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load model artifact
        cls.model_obj = load_model()
        cls.feature_names = cls.model_obj["feature_names"]

    def test_01_no_data_leakage(self):
        """Verify post-project outcome features are completely absent from training feature list."""
        for leak in LEAKAGE_COLUMNS:
            self.assertNotIn(leak, self.feature_names, f"Leakage column '{leak}' found in model features!")

    def test_02_new_project_end_to_end(self):
        """
        Tests end-to-end evaluation of a completely NEW CSR Project.
        Input MUST NOT contain impact_score, completion_rate, beneficiary_reach_rate, budget_utilization.
        """
        new_project = {
            "project_id": "NEW-DEMO-001",
            "project_name": "Digital Literacy & STEM Lab for Rural Tribal Schools",
            "ngo_name": "Navodaya Foundation",
            "sector": "Education",
            "district": "Dharmapuri",
            "region_type": "Rural",
            "requested_budget": 800000,
            "beneficiaries": 450,
            "duration_months": 12,
            "need_score": 82.0,
            "existing_csr_funding": 150000.0,
            "ngo_experience_years": 7,
            "past_ngo_success_rate": 0.84,
            "evidence_quality": "High",
            "execution_risk": "Medium"
        }

        # 1. ML Expected Impact Prediction
        expected_impact = predict_expected_impact(new_project)
        self.assertGreaterEqual(expected_impact, 0.0)
        self.assertLessEqual(expected_impact, 100.0)

        # 2. Existing Priority Score
        priority_res = compute_explainable_priority(
            need_severity=82.0,
            beneficiary_impact=60.0,
            underservedness=85.0,
            csr_alignment=90.0,
            feasibility=75.0,
            expected_impact=expected_impact
        )
        final_score = priority_res["priority_score_100"]

        # 3. Portfolio Optimization with OR-Tools
        df_existing = compute_project_metrics(load_merged_dataset())

        # Append new project to candidate pool
        new_proj_row = new_project.copy()
        new_proj_row["expected_beneficiaries"] = new_project["beneficiaries"]
        new_proj_row["overall_need_score"] = new_project["need_score"]
        new_proj_row["regional_need_score"] = new_project["need_score"] / 100.0
        new_proj_row["beneficiary_reach_score"] = 0.5
        new_proj_row["evidence_score"] = 1.0
        new_proj_row["risk_score"] = 0.6
        new_proj_row["funding_gap_score"] = 0.8
        new_proj_row["expected_impact"] = expected_impact

        df_combined = pd.concat([df_existing, pd.DataFrame([new_proj_row])], ignore_index=True)

        norm_w, _ = normalize_weights(DEFAULT_PRIORITIES)
        opt_res = run_portfolio_optimization(
            df_projects=df_combined,
            total_budget=10000000,
            normalized_weights=norm_w,
            preferred_sectors=["Education", "Healthcare"]
        )

        selected_ids = list(opt_res["selected_df"]["project_id"]) if opt_res["status"] == "OPTIMAL" else []
        is_selected = "NEW-DEMO-001" in selected_ids

        print("\n" + "=" * 50)
        print("NEW PROJECT END-TO-END TEST")
        print("=" * 50)
        print(f"Project ID: {new_project['project_id']}")
        print(f"Project Title: {new_project['project_name']}")
        print(f"Expected Impact: {expected_impact:.2f} / 100")
        print(f"Priority Score: {final_score:.2f} / 100")
        print(f"Portfolio Selected: {'YES' if is_selected else 'NO'}")
        print("=" * 50)

    def test_03_sanity_behavioral_tests(self):
        """Sanity tests checking broad behavioral trends across inputs."""
        base_project = {
            "sector": "Education",
            "district": "Dharmapuri",
            "region_type": "Rural",
            "requested_budget": 1000000,
            "beneficiaries": 1000,
            "duration_months": 12,
            "need_score": 60.0,
            "existing_csr_funding": 5000000.0,
            "ngo_experience_years": 5,
            "past_ngo_success_rate": 0.75,
            "evidence_quality": "Medium",
            "execution_risk": "Medium"
        }

        base_pred = predict_expected_impact(base_project)

        # Test A: NGO Experience increase (2 vs 15 years)
        p_low_exp = {**base_project, "ngo_experience_years": 2}
        p_high_exp = {**base_project, "ngo_experience_years": 15}
        pred_low_exp = predict_expected_impact(p_low_exp)
        pred_high_exp = predict_expected_impact(p_high_exp)

        # Test B: Execution Risk increase (Low vs High)
        p_low_risk = {**base_project, "execution_risk": "Low"}
        p_high_risk = {**base_project, "execution_risk": "High"}
        pred_low_risk = predict_expected_impact(p_low_risk)
        pred_high_risk = predict_expected_impact(p_high_risk)

        # Test C: Beneficiaries increase (500 vs 5000)
        p_low_ben = {**base_project, "beneficiaries": 500}
        p_high_ben = {**base_project, "beneficiaries": 5000}
        pred_low_ben = predict_expected_impact(p_low_ben)
        pred_high_ben = predict_expected_impact(p_high_ben)

        # Test D: Need Score increase (30 vs 90)
        p_low_need = {**base_project, "need_score": 30.0}
        p_high_need = {**base_project, "need_score": 90.0}
        pred_low_need = predict_expected_impact(p_low_need)
        pred_high_need = predict_expected_impact(p_high_need)

        # Test E: Sector variation
        p_edu = {**base_project, "sector": "Education"}
        p_water = {**base_project, "sector": "Clean Water"}
        pred_edu = predict_expected_impact(p_edu)
        pred_water = predict_expected_impact(p_water)

        print("\nSANITY TESTS RESULTS:")
        print(f"  • Base Project Expected Impact: {base_pred:.2f}")
        print(f"  • Test A (NGO Experience 2 vs 15 yrs): {pred_low_exp:.2f} -> {pred_high_exp:.2f}")
        print(f"  • Test B (Execution Risk Low vs High): {pred_low_risk:.2f} -> {pred_high_risk:.2f}")
        print(f"  • Test C (Beneficiaries 500 vs 5000):   {pred_low_ben:.2f} -> {pred_high_ben:.2f}")
        print(f"  • Test D (Need Score 30 vs 90):        {pred_low_need:.2f} -> {pred_high_need:.2f}")
        print(f"  • Test E (Sector Edu vs Water):        {pred_edu:.2f} vs {pred_water:.2f}")

        # Basic sanity assertions
        self.assertGreaterEqual(pred_high_exp, pred_low_exp - 2.0, "Higher NGO experience should generally increase or maintain predicted impact")
        self.assertGreaterEqual(pred_low_risk, pred_high_risk - 2.0, "Lower risk should generally yield higher expected impact")
        self.assertGreaterEqual(pred_high_need, pred_low_need, "Higher community need should increase predicted impact")

    def test_04_explainability(self):
        """Test prediction explainability generation."""
        sample_proj = {
            "sector": "Clean Water",
            "district": "Ramanathapuram",
            "region_type": "Rural",
            "requested_budget": 1200000,
            "beneficiaries": 3500,
            "duration_months": 12,
            "need_score": 88.0,
            "existing_csr_funding": 1200000.0,
            "ngo_experience_years": 8,
            "past_ngo_success_rate": 0.88,
            "evidence_quality": "High",
            "execution_risk": "Low"
        }
        exp = explain_prediction(sample_proj)
        self.assertIn("expected_impact", exp)
        self.assertIn("top_positive_drivers", exp)
        self.assertIn("top_negative_drivers", exp)
        self.assertGreater(len(exp["top_positive_drivers"]), 0)


if __name__ == "__main__":
    unittest.main()
