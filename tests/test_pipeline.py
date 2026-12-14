"""
Unit and Integration Tests for ImpactLensMap AI Pipeline.

Tests:
1. Dataset Generator (generate_dataset.py)
2. Data Preprocessing (CSRPreprocessor)
3. Deep Learning Impact Predictor (Keras MLP)
4. NLP Proposal Extractor
5. Enhanced Portfolio Optimizer (OR-Tools)
6. Explainability Module

Run with:
    pytest tests/
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import scipy.stats
import utils.config

import pytest
import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from training.generate_dataset import generate_dataset
from utils.preprocessing import CSRPreprocessor
from models.impact_predictor import build_impact_predictor, predict_impact, set_seeds
from nlp.proposal_extractor import extract_proposal_info, generate_structured_features
from optimization.portfolio_optimizer import run_enhanced_optimization, compute_project_utility
from utils.explanations import explain_prediction, generate_portfolio_explanation


def test_1_dataset_generation():
    """Test dataset generation produces valid records."""
    df = generate_dataset(n_records=50)
    assert len(df) == 50
    assert "social_impact_score" in df.columns
    assert "proposal_text" in df.columns
    assert df["social_impact_score"].min() >= 0.0
    assert df["social_impact_score"].max() <= 1.0
    assert df.isnull().sum().sum() == 0


def test_2_preprocessing_pipeline():
    """Test CSRPreprocessor fit_transform and transform consistency."""
    df = generate_dataset(n_records=100)
    
    preprocessor = CSRPreprocessor()
    X, y = preprocessor.fit_transform(df)
    
    assert X.shape[0] == 100
    assert X.shape[1] > 10
    assert y.shape[0] == 100
    assert preprocessor.is_fitted
    
    # Test single row transform
    single_df = df.iloc[:1].copy()
    X_single = preprocessor.transform(single_df)
    assert X_single.shape[0] == 1
    assert X_single.shape[1] == X.shape[1]


def test_3_deep_learning_model():
    """Test Keras MLP model compilation and inference."""
    set_seeds(42)
    input_dim = 18
    model = build_impact_predictor(input_dim=input_dim, seed=42)
    
    assert model is not None
    assert len(model.layers) >= 6
    
    # Dummy inference
    X_dummy = np.random.randn(5, input_dim).astype(np.float32)
    preds = predict_impact(model, X_dummy)
    
    assert preds.shape[0] == 5
    assert np.all(preds >= 0.0)
    assert np.all(preds <= 1.0)


def test_4_nlp_proposal_extractor():
    """Test NLP extraction from raw proposal text."""
    sample_text = (
        "Clean drinking water project in Dharmapuri district of Tamil Nadu. "
        "Constructing 10 solar RO purification plants serving 2,500 beneficiaries. "
        "Budget requested is INR 15,00,000. Project presented by Deepam Trust."
    )
    
    extracted = extract_proposal_info(sample_text)
    assert extracted is not None
    assert extracted["sector"] in ["Clean Water", "Healthcare", "Education", "Environment", "Rural Development", "Skill Development", "Women Empowerment"]
    assert extracted["expected_beneficiaries"] >= 100
    assert extracted["extraction_method"] in ["transformer", "keyword_based"]
    
    structured = generate_structured_features(extracted)
    assert "sector" in structured
    assert "beneficiaries" in structured


def test_5_portfolio_optimizer():
    """Test OR-Tools portfolio optimization under budget constraints."""
    # Generate sample projects
    projects = []
    for i in range(1, 15):
        projects.append({
            "project_id": f"P-{i}",
            "project_name": f"Test Project {i}",
            "sector": "Education" if i % 2 == 0 else "Healthcare",
            "state": "Tamil Nadu" if i % 3 == 0 else "Karnataka",
            "requested_budget": 500000.0 * (i % 4 + 1),
            "predicted_impact": 0.5 + (i * 0.03),
            "community_need": 0.7,
            "funding_gap": 0.6,
            "organization_priority": 0.8,
            "implementation_feasibility": 0.8,
            "project_risk": 0.2,
            "beneficiaries": 1000 * i,
        })
    
    result = run_enhanced_optimization(
        projects=projects,
        total_budget=3000000.0,
        max_projects=5,
    )
    
    assert result is not None
    assert result["status"] in ["OPTIMAL", "FEASIBLE"]
    assert result["summary"]["allocated_budget"] <= 3000000.0
    assert len(result["selected_projects"]) <= 5


def test_6_explainability_module():
    """Test feature contribution explanation generation."""
    sample_features = {
        "community_need": 0.9,
        "implementation_feasibility": 0.8,
        "previous_performance": 0.85,
        "past_success_rate": 0.8,
        "project_risk": 0.15,
        "funding_gap": 0.7,
        "organization_priority": 0.75,
        "beneficiaries": 2000,
        "requested_budget": 1000000,
    }
    
    explanation = explain_prediction(sample_features, 0.84)
    assert explanation is not None
    assert explanation["predicted_score"] == 0.84
    assert len(explanation["top_contributions"]) > 0
    assert "disclaimer" in explanation
