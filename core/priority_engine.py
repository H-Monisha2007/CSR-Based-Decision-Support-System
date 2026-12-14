"""
Project Priority Engine for ImpactLens AI — CSR Portfolio Optimizer.
Calculates transparent, component-based Priority Scores (0-100) using:

Initial Weighting Architecture:
- Need Severity = 20%
- Beneficiary Impact = 20%
- Underservedness = 20%
- Expected ML Impact = 20%
- CSR Alignment = 10%
- Feasibility = 10%
TOTAL = 100%

Provides transparent score breakdowns and understandable natural-language reasons.
"""

from typing import Dict, List, Tuple, Any, Optional

# Initial Default Priority Weight Architecture (Sum = 1.0)
INITIAL_PRIORITY_WEIGHTS = {
    "need_severity": 0.20,
    "beneficiary_impact": 0.20,
    "underservedness": 0.20,
    "expected_impact": 0.20,
    "csr_alignment": 0.10,
    "feasibility": 0.10
}

DEFAULT_PRIORITIES = {
    "need_severity": 20,
    "beneficiary_impact": 20,
    "underservedness": 20,
    "expected_impact": 20,
    "csr_alignment": 10,
    "feasibility": 10
}

ALL_SECTORS = [
    "Education", "Healthcare", "Clean Water", "Environment",
    "Women Empowerment", "Rural Development", "Skill Development"
]


def compute_explainable_priority(
    need_severity: float,       # 0 - 100
    beneficiary_impact: float,   # 0 - 100
    underservedness: float,      # 0 - 100
    csr_alignment: float,        # 0 - 100
    feasibility: float,          # 0 - 100
    expected_impact: Optional[float] = None, # 0 - 100 (ML Predicted Impact Score)
    weights: Optional[Dict[str, float]] = None,
    project_dict: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Computes a transparent 0-100 Priority Score combining multi-dimensional need & feasibility metrics with ML Expected Impact.

    Parameters:
    -----------
    need_severity: Regional need score (0-100)
    beneficiary_impact: Beneficiary reach score (0-100)
    underservedness: Underservedness gap index (0-100)
    csr_alignment: Sector & strategic alignment score (0-100)
    feasibility: Execution feasibility & low-risk score (0-100)
    expected_impact: ML model predicted impact score (0-100)
    weights: Custom or default weight dictionary
    project_dict: Raw project proposal dictionary for auto-ML prediction if expected_impact is missing

    Returns:
    --------
    Dict containing total priority_score_100, component breakdowns, weights used, and summary justification.
    """
    if weights is None:
        weights = INITIAL_PRIORITY_WEIGHTS

    # Automatically compute ML expected_impact if missing and project_dict is provided
    if expected_impact is None:
        if project_dict is not None:
            from core.ml.predictor import predict_expected_impact
            expected_impact = predict_expected_impact(project_dict)
        else:
            raise ValueError("expected_impact must be provided, or project_dict must be supplied for automatic prediction.")

    # 1. Component Score Bounding & Normalization (0 - 100)
    ns = min(100.0, max(0.0, float(need_severity)))
    bi = min(100.0, max(0.0, float(beneficiary_impact)))
    us = min(100.0, max(0.0, float(underservedness)))
    ca = min(100.0, max(0.0, float(csr_alignment)))
    fb = min(100.0, max(0.0, float(feasibility)))
    ei = min(100.0, max(0.0, float(expected_impact)))

    # 2. Weighted Sum (0 - 100)
    if "expected_impact" in weights:
        total_score = (
            weights.get("need_severity", 0.20) * ns +
            weights.get("beneficiary_impact", 0.20) * bi +
            weights.get("underservedness", 0.20) * us +
            weights.get("expected_impact", 0.20) * ei +
            weights.get("csr_alignment", 0.10) * ca +
            weights.get("feasibility", 0.10) * fb
        )
    else:
        # Legacy fallback if weights dict doesn't specify expected_impact key
        total_score = (
            weights.get("need_severity", 0.25) * ns +
            weights.get("beneficiary_impact", 0.25) * bi +
            weights.get("underservedness", 0.20) * us +
            weights.get("csr_alignment", 0.15) * ca +
            weights.get("feasibility", 0.15) * fb
        )

    total_score_100 = round(min(100.0, max(0.0, total_score)), 1)

    # 3. Generate Understandable Natural Language Reasons
    reasons_list = []
    if ns >= 85:
        reasons_list.append("addresses a severe social deficit")
    elif ns >= 60:
        reasons_list.append("addresses a moderate social deficit")

    if bi >= 85:
        reasons_list.append("affects a large beneficiary population")

    if us >= 85:
        reasons_list.append("has very low existing CSR coverage")

    if ei >= 80:
        reasons_list.append(f"is predicted by ML model to achieve strong outcome impact ({ei:.1f}/100)")
    elif ei <= 40:
        reasons_list.append(f"has moderate ML predicted impact ({ei:.1f}/100)")

    if ca >= 85:
        reasons_list.append("is strongly aligned with available CSR opportunities")

    if fb >= 85:
        reasons_list.append("has high execution safety and proven track record")

    if reasons_list:
        summary_reason = "High priority because the project " + ", ".join(reasons_list) + "."
    else:
        summary_reason = "Standard priority project with balanced metrics across need, reach, ML impact, and feasibility."

    return {
        "priority_score_100": total_score_100,
        "breakdown": {
            "need_severity": round(ns, 1),
            "beneficiary_impact": round(bi, 1),
            "underservedness": round(us, 1),
            "expected_impact": round(ei, 1),
            "csr_alignment": round(ca, 1),
            "feasibility": round(fb, 1)
        },
        "weights_used": weights,
        "summary_reason": summary_reason
    }


def normalize_weights(raw_weights: Dict[str, float]) -> Tuple[Dict[str, float], bool]:
    """Normalizes raw slider values (0 to 100) so the sum equals 1.0."""
    total_sum = sum(raw_weights.values())
    if total_sum == 0:
        return {k: 0.0 for k in raw_weights}, False
    return {k: round(v / total_sum, 4) for k, v in raw_weights.items()}, True


def get_priority_summary(normalized_weights: Dict[str, float], preferred_sectors: List[str]) -> str:
    """Generates human-readable summary of current priority setup."""
    top_priorities = sorted(normalized_weights.items(), key=lambda x: x[1], reverse=True)[:3]
    top_str = ", ".join([f"{k.replace('_', ' ').title()} ({v*100:.1f}%)" for k, v in top_priorities if v > 0])
    sectors_str = ", ".join(preferred_sectors) if preferred_sectors else "All Sectors Eligible"
    return f"Top Focus Areas: {top_str} | Preferred Sectors: {sectors_str}"
