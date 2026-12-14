"""
Explainability Module for ImpactLensMap Deep Learning Model.

Provides transparent feature-contribution explanations for model predictions.
Uses normalized input contributions rather than claiming exact causal relationships.

IMPORTANT: These explanations are APPROXIMATE indicators of input influence.
They are NOT exact causal explanations and should be presented as such.
"""

import numpy as np
from typing import Dict, List, Any, Optional


# Feature display names
FEATURE_DISPLAY_NAMES = {
    "community_need": "Community Need",
    "implementation_feasibility": "Implementation Feasibility",
    "previous_performance": "Previous Performance",
    "past_success_rate": "Past Success Rate",
    "project_risk": "Project Risk",
    "funding_gap": "Funding Gap",
    "organization_priority": "Organization Priority",
    "beneficiaries": "Beneficiary Count",
    "requested_budget": "Requested Budget",
    "existing_funding": "Existing Regional Funding",
    "project_duration": "Project Duration",
    "sector": "Sector",
    "region": "Region",
    "state": "State",
}


def explain_prediction(
    project_features: Dict[str, Any],
    predicted_score: float,
    top_n: int = 6
) -> Dict[str, Any]:
    """
    Generate transparent feature-contribution explanation for a prediction.
    
    This uses the normalized feature values to approximate their contribution
    to the prediction. It is NOT a SHAP or gradient-based explanation.
    
    Parameters:
        project_features: Input features used for prediction
        predicted_score: Model's predicted impact score (0-1)
        top_n: Number of top contributing factors to show
        
    Returns:
        Dictionary with explanation components
    """
    # Define feature weights (approximate contribution weights)
    # These mirror the data generation formula for transparency
    contribution_weights = {
        "community_need": 0.25,
        "implementation_feasibility": 0.15,
        "previous_performance": 0.15,
        "past_success_rate": 0.10,
        "project_risk": 0.10,  # Inverse contribution
        "funding_gap": 0.10,
        "organization_priority": 0.05,
        "beneficiaries": 0.05,
        "requested_budget": 0.05,
    }
    
    contributions = []
    
    for feature, weight in contribution_weights.items():
        value = project_features.get(feature, 0.5)
        
        # Normalize value to 0-1
        if feature == "project_risk":
            norm_value = 1.0 - float(value)  # Lower risk = higher contribution
            direction = "positive" if float(value) < 0.3 else "negative" if float(value) > 0.6 else "neutral"
        elif feature == "beneficiaries":
            norm_value = min(1.0, np.log1p(float(value)) / np.log1p(50000))
            direction = "positive" if norm_value > 0.5 else "neutral"
        elif feature == "requested_budget":
            norm_value = min(1.0, float(value) / 5000000)
            direction = "neutral"
        else:
            norm_value = float(value)
            direction = "positive" if norm_value > 0.7 else "negative" if norm_value < 0.3 else "neutral"
        
        contribution = weight * norm_value
        
        # Classify strength
        if norm_value >= 0.8:
            strength = "Very High"
        elif norm_value >= 0.6:
            strength = "High"
        elif norm_value >= 0.4:
            strength = "Moderate"
        elif norm_value >= 0.2:
            strength = "Low"
        else:
            strength = "Very Low"
        
        contributions.append({
            "feature": feature,
            "display_name": FEATURE_DISPLAY_NAMES.get(feature, feature.replace("_", " ").title()),
            "value": round(float(value), 4) if isinstance(value, (int, float)) else value,
            "normalized_value": round(norm_value, 4),
            "weight": weight,
            "contribution": round(contribution, 4),
            "strength": strength,
            "direction": direction,
        })
    
    # Sort by contribution magnitude
    contributions.sort(key=lambda x: x["contribution"], reverse=True)
    
    # Generate human-readable summary
    top_factors = contributions[:top_n]
    positive_factors = [c for c in top_factors if c["direction"] == "positive"]
    negative_factors = [c for c in top_factors if c["direction"] == "negative"]
    
    summary_parts = []
    if positive_factors:
        pos_str = ", ".join([c["display_name"] for c in positive_factors[:3]])
        summary_parts.append(f"Key strengths: {pos_str}")
    if negative_factors:
        neg_str = ", ".join([c["display_name"] for c in negative_factors[:2]])
        summary_parts.append(f"Areas of concern: {neg_str}")
    
    # Score interpretation
    if predicted_score >= 0.80:
        score_label = "High Expected Impact"
        score_description = "The project shows strong potential across multiple dimensions."
    elif predicted_score >= 0.60:
        score_label = "Moderate-to-High Expected Impact"
        score_description = "The project shows solid potential with some areas for improvement."
    elif predicted_score >= 0.40:
        score_label = "Moderate Expected Impact"
        score_description = "The project has moderate projected outcomes; review contributing factors."
    elif predicted_score >= 0.20:
        score_label = "Low-to-Moderate Expected Impact"
        score_description = "The project may benefit from addressing identified weaknesses."
    else:
        score_label = "Low Expected Impact"
        score_description = "Significant challenges identified; thorough review recommended."
    
    return {
        "predicted_score": round(predicted_score, 4),
        "predicted_percentage": round(predicted_score * 100, 1),
        "score_label": score_label,
        "score_description": score_description,
        "top_contributions": top_factors,
        "all_contributions": contributions,
        "summary": ". ".join(summary_parts) if summary_parts else "Balanced contribution across features.",
        "disclaimer": (
            "This explanation is an approximate feature-contribution analysis "
            "based on input values. It is NOT an exact causal explanation. "
            "The actual neural network may weight features differently during inference. "
            "Final CSR decisions should involve human expert review."
        ),
    }


def generate_portfolio_explanation(
    selected_projects: List[Dict],
    total_budget: float,
    allocated_budget: float,
    weights: Dict[str, float],
) -> Dict[str, Any]:
    """
    Generate explanation for the optimized portfolio selection.
    
    Parameters:
        selected_projects: List of selected project dictionaries
        total_budget: Total available budget
        allocated_budget: Budget allocated to selected projects
        weights: Optimization weights used
        
    Returns:
        Portfolio explanation dictionary
    """
    n_projects = len(selected_projects)
    utilization = (allocated_budget / total_budget * 100) if total_budget > 0 else 0
    
    # Sector distribution
    sectors = {}
    for p in selected_projects:
        s = p.get("sector", "Unknown")
        sectors[s] = sectors.get(s, 0) + 1
    
    # Region distribution
    regions = {}
    for p in selected_projects:
        r = p.get("state", "Unknown")
        regions[r] = regions.get(r, 0) + 1
    
    # Average metrics
    avg_impact = np.mean([p.get("predicted_impact", 0.5) for p in selected_projects]) if selected_projects else 0
    total_beneficiaries = sum(p.get("beneficiaries", 0) for p in selected_projects)
    
    return {
        "projects_selected": n_projects,
        "budget_utilization": round(utilization, 1),
        "allocated_budget": allocated_budget,
        "remaining_budget": total_budget - allocated_budget,
        "sector_distribution": sectors,
        "geographic_distribution": regions,
        "average_predicted_impact": round(float(avg_impact), 4),
        "total_beneficiaries": total_beneficiaries,
        "optimization_weights": weights,
        "narrative": (
            f"The recommended portfolio selects {n_projects} projects, "
            f"allocating ₹{allocated_budget:,.0f} ({utilization:.1f}% of budget). "
            f"Projects span {len(sectors)} sectors and {len(regions)} states, "
            f"targeting {total_beneficiaries:,} beneficiaries with an average "
            f"predicted impact score of {avg_impact:.1%}."
        ),
        "disclaimer": (
            "This portfolio recommendation is generated under the selected "
            "constraints and priorities. It represents a decision-support "
            "suggestion, not a guaranteed optimal outcome. Final funding "
            "decisions remain with human CSR reviewers."
        ),
    }
