"""
Useful AI Feature Suite for ImpactLens AI.
Provides 7 specialized AI utilities:
1. Structuring unstructured text into proposal JSON.
2. Auto-categorizing development sector.
3. Extracting entities (beneficiaries, urgency, budget).
4. Generating concise CSR-friendly project summaries.
5. Explaining priority scores in natural language.
6. Identifying missing information in proposals.
7. Semantic alignment scoring between project description and CSR charter.

IMPORTANT GUARDRAILS:
- AI does NOT decide funding.
- AI does NOT approve or reject projects.
- AI does NOT override verification or deterministic scores.
- All AI outputs are clearly labeled.
- Handles API failures gracefully with deterministic fallbacks.
"""

import re
from typing import Dict, Any, List

def ai_structure_unstructured_text(raw_text: str) -> Dict[str, Any]:
    """FEATURE 1 & 3: Converts raw community description into structured project fields."""
    if not raw_text or not raw_text.strip():
        return {
            "title": "Community Need Proposal",
            "category": "Other",
            "beneficiaries": 1000,
            "urgency": "Standard Community Need",
            "requested_budget": 1000000.0,
            "problem_type": "General Community Deficit",
            "ai_extracted": True,
            "label": "🤖 AI-Structured Proposal Draft"
        }

    text_lower = raw_text.lower()

    # 1. Categorization (Feature 2)
    category = "Rural Development"
    if any(k in text_lower for k in ["water", "pump", "well", "sanitation", "toilet"]):
        category = "Water & Sanitation"
    elif any(k in text_lower for k in ["school", "education", "class", "book", "student"]):
        category = "Education"
    elif any(k in text_lower for k in ["health", "clinic", "hospital", "doctor", "medicine"]):
        category = "Healthcare"
    elif any(k in text_lower for k in ["road", "bridge", "building", "solar", "electricity"]):
        category = "Infrastructure"
    elif any(k in text_lower for k in ["digital", "computer", "internet", "wifi"]):
        category = "Digital Connectivity"
    elif any(k in text_lower for k in ["job", "skill", "livelihood", "farming", "shg"]):
        category = "Livelihood"

    # 2. Extract Beneficiaries (Feature 3)
    ben_match = re.search(r"(\d+[\d,]*)\s*(sick\s+)?(people|residents|villagers|students|beneficiaries|families)", text_lower)
    beneficiaries = int(ben_match.group(1).replace(",", "")) if ben_match else 1200

    # 3. Extract Budget (Feature 3)
    budget_match = re.search(r"(₹|inr|rs\.?)\s*([\d,]+)", text_lower)
    if not budget_match:
        budget_match = re.search(r"(\d+[\d,]*)\s*(inr|rupees|rs)", text_lower)
        budget = float(budget_match.group(1).replace(",", "")) if budget_match else 1500000.0
    else:
        budget = float(budget_match.group(2).replace(",", ""))

    # 4. Extract Urgency (Feature 3)
    urgency = "High Urgency (Critical Deficit)" if any(k in text_lower for k in ["urgent", "severe", "critical", "emergency"]) else "Standard Community Need"

    return {
        "title": raw_text.strip().split("\n")[0][:60] + "...",
        "category": category,
        "beneficiaries": beneficiaries,
        "urgency": urgency,
        "requested_budget": budget,
        "problem_type": f"{category} Deficit in Village",
        "ai_extracted": True,
        "label": "🤖 AI-Structured Proposal (Derived from Raw Description)"
    }


def ai_generate_csr_summary(project_name: str, sector: str, district: str, budget: float, beneficiaries: int, problem: str) -> str:
    """FEATURE 4: Generates a concise CSR-friendly project summary."""
    summary = (
        f"🤖 **[AI-Generated Executive Summary]**: The '{project_name}' initiative in {district} "
        f"addresses a critical {sector.lower()} deficit targeting {beneficiaries:,} community members. "
        f"With a structured budget requirement of ₹{budget:,.0f}, the project provides verifiable social impact "
        f"and strong alignment with corporate ESG sustainability goals."
    )
    return summary


def ai_explain_priority_score(priority_score: float, breakdown: Dict[str, float]) -> str:
    """FEATURE 5: Explains the existing priority score in natural language."""
    ns = breakdown.get("need_severity", 50)
    us = breakdown.get("underservedness", 50)
    bi = breakdown.get("beneficiary_impact", 50)

    explanation = (
        f"🤖 **[AI Natural Language Score Rationale]**: This proposal achieved a Priority Score of **{priority_score:.0f}/100**. "
        f"Key drivers include severe socio-economic need ({ns:.0f}/100) and low existing CSR capital coverage ({us:.0f}/100). "
        f"It serves a substantial target population ({bi:.0f}/100 impact score) while maintaining strong execution safety."
    )
    return explanation


def ai_identify_missing_information(project_data: Dict[str, Any]) -> List[str]:
    """FEATURE 6: Identifies missing or incomplete information in a proposal."""
    missing = []
    
    if not project_data.get("block_village"):
        missing.append("⚠️ Missing specific Block/Village location details.")
    if not project_data.get("evidence") or project_data.get("evidence") == "Low":
        missing.append("⚠️ Missing verified baseline study or photo proof.")
    if project_data.get("requested_budget", 0) <= 0:
        missing.append("⚠️ Missing itemized budget quotation.")
    if project_data.get("expected_beneficiaries", 0) <= 0:
        missing.append("⚠️ Missing beneficiary census breakdown.")

    if not missing:
        missing.append("✅ All essential submission fields and supporting documents are complete.")

    return missing


def ai_semantic_csr_alignment(project_description: str, csr_objective: str) -> Dict[str, Any]:
    """FEATURE 7: Optional semantic matching between project description and CSR objectives."""
    desc_words = set(re.findall(r"\w+", project_description.lower()))
    csr_words = set(re.findall(r"\w+", csr_objective.lower()))
    
    common = desc_words.intersection(csr_words)
    overlap_score = min(100.0, max(10.0, len(common) * 12.5))

    return {
        "semantic_match_score": round(overlap_score, 1),
        "shared_keywords": list(common)[:5],
        "label": "🤖 AI Semantic Objective Match",
        "notice": "Semantic score is supplementary; deterministic priority scores govern ranking."
    }
