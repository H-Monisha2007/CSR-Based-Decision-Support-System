"""
FastAPI Routes for ImpactLensMap.
"""

from fastapi import APIRouter, HTTPException, Query
import os
import json
import pandas as pd
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field

from utils.config import (
    DL_MODEL_PATH, PREPROCESSING_PATH, DL_METRICS_PATH,
    CSR_DATASET_PATH, REGIONS_PATH,
)
from utils.preprocessing import CSRPreprocessor
from models.impact_predictor import load_trained_model, predict_impact
from nlp.proposal_extractor import extract_proposal_info, generate_structured_features
from optimization.portfolio_optimizer import run_enhanced_optimization, compute_project_utility
from utils.explanations import explain_prediction, generate_portfolio_explanation

router = APIRouter()

# ── Pydantic Schemas ──

class ProjectInput(BaseModel):
    project_name: Optional[str] = "Sample CSR Project"
    sector: Optional[str] = "Education"
    region: Optional[str] = "South"
    state: Optional[str] = "Tamil Nadu"
    district: Optional[str] = "Dharmapuri"
    beneficiaries: Optional[int] = Field(500, ge=1)
    requested_budget: Optional[float] = Field(500000.0, ge=1.0)
    previous_performance: Optional[float] = Field(0.7, ge=0.0, le=1.0)
    implementation_feasibility: Optional[float] = Field(0.8, ge=0.0, le=1.0)
    community_need: Optional[float] = Field(0.85, ge=0.0, le=1.0)
    organization_priority: Optional[float] = Field(0.75, ge=0.0, le=1.0)
    project_risk: Optional[float] = Field(0.2, ge=0.0, le=1.0)
    existing_funding: Optional[float] = Field(1000000.0, ge=0.0)
    funding_gap: Optional[float] = Field(0.75, ge=0.0, le=1.0)
    project_duration: Optional[int] = Field(12, ge=1)
    past_success_rate: Optional[float] = Field(0.8, ge=0.0, le=1.0)
    proposal_text: Optional[str] = None

class ProposalTextRequest(BaseModel):
    proposal_text: str

class OptimizationWeights(BaseModel):
    predicted_impact: Optional[float] = 0.40
    community_need: Optional[float] = 0.25
    funding_gap: Optional[float] = 0.15
    org_priority: Optional[float] = 0.10
    feasibility: Optional[float] = 0.10

class OptimizationRequest(BaseModel):
    total_budget: float = Field(5000000.0, ge=100000.0)
    weights: Optional[OptimizationWeights] = OptimizationWeights()
    max_projects: Optional[int] = 20
    max_sector_pct: Optional[float] = 100.0
    max_region_pct: Optional[float] = 100.0
    max_risk_threshold: Optional[float] = 1.0
    projects: Optional[List[Dict[str, Any]]] = None

class WhatIfRequest(BaseModel):
    scenario_a: OptimizationRequest
    scenario_b: OptimizationRequest

# ── Endpoints ──

@router.get("/projects")
def get_projects(limit: int = Query(100, ge=1, le=1000), sector: Optional[str] = None):
    """Retrieve CSR project records."""
    if not os.path.exists(CSR_DATASET_PATH):
        raise HTTPException(status_code=444, detail="Dataset not found. Run training/generate_dataset.py first.")
    
    df = pd.read_csv(CSR_DATASET_PATH)
    if sector:
        df = df[df["sector"].str.lower() == sector.lower()]
    
    records = df.head(limit).to_dict(orient="records")
    return {
        "count": len(records),
        "total_in_dataset": len(df),
        "projects": records,
    }

@router.post("/predict-impact")
def predict_impact_endpoint(input_data: ProjectInput):
    """
    Predict social impact score using the Deep Learning model.
    """
    try:
        data_dict = input_data.model_dump()
        
        # If proposal_text is provided, enhance features using NLP
        if data_dict.get("proposal_text"):
            extracted = extract_proposal_info(data_dict["proposal_text"])
            data_dict = generate_structured_features(extracted, data_dict)
        
        # Preprocess
        df_single = pd.DataFrame([data_dict])
        
        # Load preprocessor and model
        if not os.path.exists(PREPROCESSING_PATH) or not os.path.exists(DL_MODEL_PATH):
            raise HTTPException(status_code=500, detail="Model artifacts missing. Train the DL model first.")
        
        preprocessor = CSRPreprocessor.load(PREPROCESSING_PATH)
        model = load_trained_model(DL_MODEL_PATH)
        
        X = preprocessor.transform(df_single)
        preds = predict_impact(model, X)
        score = float(preds[0])
        
        # Generate explanation
        explanation = explain_prediction(data_dict, score)
        
        return {
            "predicted_impact": round(score, 4),
            "impact_percentage": round(score * 100, 1),
            "model_version": "impact_predictor_v1_keras_mlp",
            "project_name": data_dict.get("project_name", "CSR Proposal"),
            "sector": data_dict.get("sector", "Education"),
            "explanation": explanation,
            "human_in_loop_notice": "AI-generated decision support — final funding decisions remain with human CSR reviewers.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@router.post("/extract-proposal")
def extract_proposal_endpoint(request: ProposalTextRequest):
    """
    Extract structured project information from raw CSR proposal text.
    """
    if not request.proposal_text.strip():
        raise HTTPException(status_code=400, detail="Proposal text cannot be empty.")
    
    extracted = extract_proposal_info(request.proposal_text)
    structured_features = generate_structured_features(extracted)
    
    return {
        "extracted_info": extracted,
        "model_ready_features": structured_features,
    }

@router.post("/optimize")
def optimize_portfolio_endpoint(request: OptimizationRequest):
    """
    Run OR-Tools portfolio optimization using DL predicted impact scores.
    """
    try:
        # Load projects if not provided
        if not request.projects:
            if not os.path.exists(CSR_DATASET_PATH):
                raise HTTPException(status_code=444, detail="CSR dataset missing.")
            df = pd.read_csv(CSR_DATASET_PATH)
            projects_list = df.to_dict(orient="records")
        else:
            projects_list = request.projects
        
        # Ensure all projects have predicted_impact scores
        if not os.path.exists(PREPROCESSING_PATH) or not os.path.exists(DL_MODEL_PATH):
            raise HTTPException(status_code=500, detail="Model artifacts missing.")
        
        preprocessor = CSRPreprocessor.load(PREPROCESSING_PATH)
        model = load_trained_model(DL_MODEL_PATH)
        
        # Batch predict for projects missing score
        missing_mask = [p.get("predicted_impact") is None or p.get("social_impact_score") is None for p in projects_list]
        if any(missing_mask):
            df_all = pd.DataFrame(projects_list)
            X_all = preprocessor.transform(df_all)
            preds_all = predict_impact(model, X_all)
            for i, p in enumerate(projects_list):
                p["predicted_impact"] = float(preds_all[i])
        else:
            for p in projects_list:
                p["predicted_impact"] = float(p.get("predicted_impact") or p.get("social_impact_score", 0.5))
        
        weights_dict = request.weights.model_dump() if request.weights else None
        
        result = run_enhanced_optimization(
            projects=projects_list,
            total_budget=request.total_budget,
            weights=weights_dict,
            max_projects=request.max_projects,
            max_sector_pct=request.max_sector_pct,
            max_region_pct=request.max_region_pct,
            max_risk_threshold=request.max_risk_threshold,
        )
        
        # Add portfolio explanation if optimal
        if result["status"] == "OPTIMAL":
            selected = result["selected_projects"]
            alloc = result["summary"]["allocated_budget"]
            result["explanation"] = generate_portfolio_explanation(
                selected, request.total_budget, alloc, weights_dict or {}
            )
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization error: {str(e)}")

@router.post("/what-if")
def what_if_endpoint(request: WhatIfRequest):
    """
    Compare two scenario configurations side-by-side using OR-Tools.
    """
    res_a = optimize_portfolio_endpoint(request.scenario_a)
    res_b = optimize_portfolio_endpoint(request.scenario_b)
    
    if res_a.get("status") == "INFEASIBLE" or res_b.get("status") == "INFEASIBLE":
        return {
            "status": "INFEASIBLE",
            "scenario_a": res_a,
            "scenario_b": res_b,
            "message": "One or both scenarios were infeasible.",
        }
    
    sum_a = res_a.get("summary", {})
    sum_b = res_b.get("summary", {})
    
    deltas = {
        "budget_delta": request.scenario_b.total_budget - request.scenario_a.total_budget,
        "allocated_delta": sum_b.get("allocated_budget", 0) - sum_a.get("allocated_budget", 0),
        "projects_delta": sum_b.get("projects_selected", 0) - sum_a.get("projects_selected", 0),
        "beneficiaries_delta": sum_b.get("total_beneficiaries", 0) - sum_a.get("total_beneficiaries", 0),
        "avg_impact_delta": sum_b.get("average_predicted_impact", 0) - sum_a.get("average_predicted_impact", 0),
    }
    
    return {
        "status": "SUCCESS",
        "scenario_a": res_a,
        "scenario_b": res_b,
        "deltas": deltas,
    }

@router.get("/model-metrics")
def get_model_metrics():
    """Get performance metrics for the Deep Learning model."""
    if not os.path.exists(DL_METRICS_PATH):
        raise HTTPException(status_code=444, detail="Model metrics file not found. Train model first.")
    
    with open(DL_METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return metrics

@router.get("/regions")
def get_regions():
    """Get regional need and funding-gap indicators."""
    if not os.path.exists(REGIONS_PATH):
        raise HTTPException(status_code=444, detail="Regions dataset missing.")
    
    df = pd.read_csv(REGIONS_PATH)
    return {
        "count": len(df),
        "regions": df.to_dict(orient="records"),
    }

@router.get("/funding-gaps")
def get_funding_gaps():
    """Get summary of high, medium, and low funding gap regions."""
    if not os.path.exists(REGIONS_PATH):
        raise HTTPException(status_code=444, detail="Regions dataset missing.")
    
    df = pd.read_csv(REGIONS_PATH)
    
    high_gap = df[df["funding_gap_score"] >= 0.70].to_dict(orient="records")
    medium_gap = df[(df["funding_gap_score"] >= 0.40) & (df["funding_gap_score"] < 0.70)].to_dict(orient="records")
    low_gap = df[df["funding_gap_score"] < 0.40].to_dict(orient="records")
    
    return {
        "total_regions": len(df),
        "high_gap_count": len(high_gap),
        "medium_gap_count": len(medium_gap),
        "low_gap_count": len(low_gap),
        "high_gap_regions": high_gap,
        "medium_gap_regions": medium_gap,
        "low_gap_regions": low_gap,
        "disclaimer": "Scores are prototype decision-support indicators, not official government statistics.",
    }
