"""
NLP Proposal Extractor for ImpactLensMap.

Transforms raw CSR proposal text into structured project information:

    Raw CSR Proposal
          ↓
    NLP / Transformer
          ↓  
    Structured Project Information

Uses a combination of:
1. Keyword-based extraction for sector, risk, and beneficiary detection
2. Pretrained Transformer model (when available) for text classification
3. Rule-based extraction for structured fields

If the Transformer model is not available, the system falls back to
the keyword-based approach and clearly indicates this in the output.

APPROACH DOCUMENTATION:
- Primary: Keyword + rule-based extraction (always available, fast)
- Optional: HuggingFace Transformer for enhanced understanding
- The system does NOT train a new language model from scratch
"""

import os
import re
import numpy as np
from typing import Dict, Any, Optional

from nlp.text_processor import (
    clean_text,
    detect_sector,
    detect_risk_level,
    extract_beneficiary_count,
    extract_currency_amounts,
    extract_location_info,
)


# Try to import transformer pipeline
_TRANSFORMER_AVAILABLE = False
_CLASSIFIER = None

try:
    from transformers import pipeline
    _TRANSFORMER_AVAILABLE = True
except ImportError:
    pass


def _load_classifier():
    """Load zero-shot classification pipeline (lazy loading if ENABLE_TRANSFORMERS is set)."""
    global _CLASSIFIER
    if os.environ.get("ENABLE_TRANSFORMERS", "0") != "1":
        return None
    
    if _CLASSIFIER is None and _TRANSFORMER_AVAILABLE:
        try:
            # Use a lightweight model suitable for local execution
            _CLASSIFIER = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1,  # CPU
            )
        except Exception:
            # If model download fails, fall back gracefully
            pass
    return _CLASSIFIER


def _classify_with_transformer(text: str, candidate_labels: list) -> Dict[str, float]:
    """Use zero-shot classification to score categories."""
    classifier = _load_classifier()
    if classifier is None:
        return {}
    
    try:
        result = classifier(text[:512], candidate_labels, multi_label=True)
        return dict(zip(result["labels"], result["scores"]))
    except Exception:
        return {}


def extract_proposal_info(proposal_text: str) -> Dict[str, Any]:
    """
    Extract structured project information from a CSR proposal.
    
    Input: Raw text of a CSR proposal
    
    Output: Dictionary containing:
        - sector: Detected CSR sector
        - beneficiary_group: Target beneficiary description
        - location: Detected location information
        - problem_addressed: Key problem being addressed
        - expected_beneficiaries: Estimated beneficiary count
        - expected_impact: Qualitative impact assessment
        - implementation_info: Implementation details
        - risk_info: Risk-related information
        - funding_requirement: Detected funding amount
        - extraction_method: Whether transformer or keyword-based
    
    Parameters:
        proposal_text: Raw CSR proposal text
        
    Returns:
        Structured project information dictionary
    """
    text = clean_text(proposal_text)
    
    if not text:
        return _empty_result()
    
    # ── Core Extraction ──
    
    # 1. Sector Detection
    sector = detect_sector(text)
    sector_confidence = 0.5
    
    # Try transformer for better sector classification
    if _TRANSFORMER_AVAILABLE:
        sectors = [
            "Education", "Healthcare", "Clean Water", "Environment",
            "Women Empowerment", "Rural Development", "Skill Development",
        ]
        transformer_scores = _classify_with_transformer(text, sectors)
        if transformer_scores:
            best_sector = max(transformer_scores, key=transformer_scores.get)
            sector = best_sector
            sector_confidence = transformer_scores[best_sector]
    
    # 2. Location
    location = extract_location_info(text)
    
    # 3. Beneficiaries
    beneficiary_count = extract_beneficiary_count(text)
    
    # 4. Funding
    amounts = extract_currency_amounts(text)
    funding = amounts[0] if amounts else None
    
    # 5. Risk
    risk_level = detect_risk_level(text)
    
    # 6. Beneficiary Group Detection
    beneficiary_group = _detect_beneficiary_group(text)
    
    # 7. Problem Detection
    problem = _detect_problem(text, sector)
    
    # 8. Impact Assessment
    impact_level = _assess_impact_level(text)
    
    # 9. Implementation Info
    implementation = _extract_implementation(text)
    
    # 10. Feasibility Estimation
    feasibility = _estimate_feasibility(text, risk_level)
    
    # 11. Community Need Estimation
    community_need = _estimate_community_need(text)
    
    result = {
        "sector": sector,
        "sector_confidence": round(sector_confidence, 3),
        "beneficiary_group": beneficiary_group,
        "location": location,
        "problem_addressed": problem,
        "expected_beneficiaries": beneficiary_count,
        "expected_impact": impact_level,
        "implementation_info": implementation,
        "risk_level": risk_level,
        "risk_score": {"low": 0.2, "medium": 0.5, "high": 0.8}.get(risk_level, 0.5),
        "funding_requirement": funding,
        "feasibility_score": feasibility,
        "community_need_score": community_need,
        "extraction_method": "transformer" if _TRANSFORMER_AVAILABLE and _CLASSIFIER else "keyword_based",
        "disclaimer": (
            "Extracted information is approximate and should be "
            "reviewed by a human analyst before decision-making."
        ),
    }
    
    return result


def generate_structured_features(proposal_info: Dict[str, Any], user_inputs: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Convert extracted proposal info + user inputs into model-ready features.
    
    Merges NLP-extracted info with any manually provided values,
    preferring user inputs where available.
    
    Parameters:
        proposal_info: Output from extract_proposal_info()
        user_inputs: Optional manual overrides from the user
        
    Returns:
        Feature dictionary ready for the Deep Learning model
    """
    features = {
        "sector": proposal_info.get("sector", "Education"),
        "region": proposal_info.get("location", {}).get("region", "South"),
        "state": proposal_info.get("location", {}).get("state", "Tamil Nadu"),
        "beneficiaries": proposal_info.get("expected_beneficiaries", 500),
        "requested_budget": proposal_info.get("funding_requirement") or 500000,
        "previous_performance": 0.5,
        "implementation_feasibility": proposal_info.get("feasibility_score", 0.5),
        "community_need": proposal_info.get("community_need_score", 0.5),
        "organization_priority": 0.5,
        "project_risk": proposal_info.get("risk_score", 0.3),
        "existing_funding": 1000000,
        "funding_gap": 0.5,
        "project_duration": 12,
        "past_success_rate": 0.5,
    }
    
    # Override with user inputs
    if user_inputs:
        for key in features:
            if key in user_inputs and user_inputs[key] is not None:
                features[key] = user_inputs[key]
    
    return features


# ── Private Helper Functions ──

def _empty_result() -> Dict[str, Any]:
    return {
        "sector": "Education",
        "sector_confidence": 0.0,
        "beneficiary_group": "General community",
        "location": {"state": "Unknown", "region": "Unknown"},
        "problem_addressed": "Not detected",
        "expected_beneficiaries": 500,
        "expected_impact": "Unknown",
        "implementation_info": "Not detected",
        "risk_level": "medium",
        "risk_score": 0.5,
        "funding_requirement": None,
        "feasibility_score": 0.5,
        "community_need_score": 0.5,
        "extraction_method": "none",
        "disclaimer": "No text provided for analysis.",
    }


def _detect_beneficiary_group(text: str) -> str:
    text_lower = text.lower()
    groups = {
        "Children and Students": ["children", "students", "kids", "pupils", "school"],
        "Women and Girls": ["women", "girls", "female", "mothers", "pregnant"],
        "Farmers": ["farmers", "farming", "agricultural", "cultivators"],
        "Rural Communities": ["rural", "village", "tribal", "indigenous"],
        "Youth": ["youth", "young people", "adolescents", "teenagers"],
        "Elderly": ["elderly", "senior citizens", "old age"],
        "Patients": ["patients", "sick", "disease", "medical"],
        "Differently Abled": ["disabled", "differently abled", "handicapped"],
    }
    
    for group, keywords in groups.items():
        if any(kw in text_lower for kw in keywords):
            return group
    
    return "General community"


def _detect_problem(text: str, sector: str) -> str:
    text_lower = text.lower()
    
    problem_map = {
        "Education": [
            ("lack of digital infrastructure", ["digital", "technology", "computer"]),
            ("low literacy rates", ["literacy", "illiteracy", "reading"]),
            ("school dropout", ["dropout", "drop out", "attendance"]),
            ("inadequate infrastructure", ["infrastructure", "building", "classroom"]),
        ],
        "Healthcare": [
            ("limited healthcare access", ["access", "remote", "mobile"]),
            ("maternal health risks", ["maternal", "pregnancy", "prenatal"]),
            ("disease prevalence", ["disease", "infection", "epidemic"]),
            ("mental health challenges", ["mental", "psychological", "depression"]),
        ],
        "Clean Water": [
            ("water scarcity", ["scarcity", "shortage", "drought"]),
            ("water contamination", ["contamination", "fluoride", "arsenic", "pollution"]),
            ("inadequate water infrastructure", ["infrastructure", "pipeline", "tank"]),
        ],
        "Environment": [
            ("deforestation", ["deforestation", "forest loss", "tree cutting"]),
            ("pollution", ["pollution", "waste", "garbage"]),
            ("habitat loss", ["habitat", "biodiversity", "ecosystem"]),
        ],
        "Women Empowerment": [
            ("gender inequality", ["inequality", "discrimination", "bias"]),
            ("lack of livelihood opportunities", ["livelihood", "employment", "income"]),
            ("domestic violence", ["violence", "abuse", "safety"]),
        ],
        "Rural Development": [
            ("poor infrastructure", ["road", "connectivity", "electrification"]),
            ("agricultural challenges", ["irrigation", "crop", "farming"]),
            ("lack of sanitation", ["sanitation", "toilet", "hygiene"]),
        ],
        "Skill Development": [
            ("unemployment", ["unemploy", "jobless", "livelihood"]),
            ("skill gap", ["skill gap", "training", "vocational"]),
            ("technology access", ["digital", "computer", "technology"]),
        ],
    }
    
    for problem, keywords in problem_map.get(sector, []):
        if any(kw in text_lower for kw in keywords):
            return problem
    
    return f"Social development challenges in {sector.lower()} sector"


def _assess_impact_level(text: str) -> str:
    text_lower = text.lower()
    
    high_indicators = ["significant", "transformative", "large-scale", "major", 
                        "comprehensive", "life-changing", "sustainable"]
    medium_indicators = ["moderate", "meaningful", "important", "positive"]
    
    high_count = sum(1 for kw in high_indicators if kw in text_lower)
    medium_count = sum(1 for kw in medium_indicators if kw in text_lower)
    
    if high_count >= 2:
        return "High expected impact"
    elif high_count >= 1 or medium_count >= 2:
        return "Moderate-to-high expected impact"
    elif medium_count >= 1:
        return "Moderate expected impact"
    else:
        return "Impact requires further assessment"


def _extract_implementation(text: str) -> str:
    text_lower = text.lower()
    
    methods = []
    if any(kw in text_lower for kw in ["phase", "stage", "timeline", "schedule"]):
        methods.append("Phased implementation approach")
    if any(kw in text_lower for kw in ["partner", "collaboration", "ngo", "organization"]):
        methods.append("Partnership-based delivery")
    if any(kw in text_lower for kw in ["training", "capacity building", "workshop"]):
        methods.append("Includes training/capacity building")
    if any(kw in text_lower for kw in ["monitor", "evaluation", "assessment", "tracking"]):
        methods.append("Monitoring & evaluation planned")
    if any(kw in text_lower for kw in ["community", "participat", "stakeholder"]):
        methods.append("Community participation model")
    
    return "; ".join(methods) if methods else "Standard implementation approach"


def _estimate_feasibility(text: str, risk_level: str) -> float:
    base = {"low": 0.8, "medium": 0.6, "high": 0.4}.get(risk_level, 0.6)
    text_lower = text.lower()
    
    # Adjust based on positive indicators
    if any(kw in text_lower for kw in ["proven", "established", "track record", "experienced"]):
        base += 0.1
    if any(kw in text_lower for kw in ["pilot", "successful", "tested"]):
        base += 0.05
    if any(kw in text_lower for kw in ["challenging", "difficult", "remote", "conflict"]):
        base -= 0.1
    
    return round(np.clip(base, 0.1, 0.95), 2)


def _estimate_community_need(text: str) -> float:
    text_lower = text.lower()
    score = 0.5
    
    high_need_kw = ["severe", "critical", "urgent", "desperate", "acute", 
                     "underserved", "marginalized", "poverty", "deprived"]
    medium_need_kw = ["moderate", "significant", "notable", "important"]
    
    high_count = sum(1 for kw in high_need_kw if kw in text_lower)
    medium_count = sum(1 for kw in medium_need_kw if kw in text_lower)
    
    score += high_count * 0.08 + medium_count * 0.04
    
    return round(np.clip(score, 0.1, 0.95), 2)
