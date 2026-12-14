"""
CSR Project Matching Engine for ImpactLens AI.
Calculates deterministic, explainable CSR Match Scores (0 - 100%) based on:
1. CSR Focus Sector Alignment (30%)
2. Geographic Preference Alignment (25%)
3. Budget Requirement & Limits (20%)
4. Beneficiary Alignment (15%)
5. Evidence & Risk Preferences (10%)

Pipeline:
RECOMMEND → CSR REVIEWS → CSR DECIDES
"""

from typing import Dict, List, Any
import datetime

def calculate_csr_match(
    project: Dict[str, Any],
    csr_org: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Computes a deterministic match score between a single project proposal and a CSR organization profile.
    Only VERIFIED or eligible projects should enter this calculation.
    """
    reasons = []
    score_components = {}

    # 1. CSR Focus Area Match (30 Points)
    proj_sector = str(project.get("sector", "")).strip().lower()
    focus_areas = [s.strip().lower() for s in str(csr_org.get("csr_focus_areas", "")).split(",") if s.strip()]
    
    if proj_sector in focus_areas:
        focus_score = 30.0
        reasons.append(f"✓ Sector '{project.get('sector')}' matches CSR focus areas")
    elif any(f in proj_sector or proj_sector in f for f in focus_areas):
        focus_score = 20.0
        reasons.append(f"✓ Sector '{project.get('sector')}' closely relates to CSR focus")
    else:
        focus_score = 5.0
        reasons.append(f"△ Sector '{project.get('sector')}' is outside primary CSR focus")
    score_components["focus_match"] = focus_score

    # 2. Geography Match (25 Points)
    proj_district = str(project.get("district", "")).strip().lower()
    pref_geos = [d.strip().lower() for d in str(csr_org.get("preferred_geographies", "")).split(",") if d.strip()]
    
    if proj_district in pref_geos:
        geo_score = 25.0
        reasons.append(f"✓ Target district '{project.get('district')}' matches preferred geographies")
    elif not pref_geos or "all" in pref_geos:
        geo_score = 20.0
        reasons.append("✓ Project location eligible across statewide CSR mandate")
    else:
        geo_score = 10.0
        reasons.append(f"△ Geographic preference for '{project.get('district')}' is weaker")
    score_components["geo_match"] = geo_score

    # 3. Budget Compatibility (20 Points)
    req_budget = float(project.get("requested_budget", 0))
    avail_budget = float(csr_org.get("available_budget", 10000000))
    min_size = float(csr_org.get("min_project_size", 50000))
    max_size = float(csr_org.get("max_project_size", 5000000))

    if req_budget <= avail_budget and min_size <= req_budget <= max_size:
        budget_score = 20.0
        reasons.append(f"✓ Funding requirement (₹{req_budget:,.0f}) fits within CSR budget caps")
    elif req_budget <= avail_budget:
        budget_score = 15.0
        reasons.append(f"✓ Budget compatible with available CSR pool (₹{avail_budget:,.0f})")
    else:
        budget_score = 0.0
        reasons.append(f"❌ Funding requirement exceeds total available CSR budget")
    score_components["budget_match"] = budget_score

    # 4. Beneficiary Alignment (15 Points)
    ben_count = int(project.get("expected_beneficiaries", 0))
    ben_pref = str(csr_org.get("beneficiary_preferences", "")).lower()
    region_type = str(project.get("region_type", "Rural")).lower()

    if "rural" in ben_pref and region_type == "rural":
        ben_score = 15.0
        reasons.append(f"✓ High beneficiary volume ({ben_count:,} rural residents) directly fulfills CSR mandate")
    elif ben_count >= 500:
        ben_score = 12.0
        reasons.append(f"✓ Reaches substantial community population ({ben_count:,} beneficiaries)")
    else:
        ben_score = 8.0
        reasons.append(f"✓ Localized community reach ({ben_count:,} beneficiaries)")
    score_components["beneficiary_match"] = ben_score

    # 5. Project & Evidence Preferences (10 Points)
    evidence = str(project.get("evidence_quality", "Medium")).title()
    risk = str(project.get("execution_risk", "Low")).title()
    
    if evidence == "High" and risk == "Low":
        pref_score = 10.0
        reasons.append("✓ High baseline evidence quality and low execution risk")
    elif evidence in ["High", "Medium"] and risk in ["Low", "Medium"]:
        pref_score = 8.0
        reasons.append("✓ Verified evidence baseline and manageable execution risk")
    else:
        pref_score = 4.0
        reasons.append("△ Standard evidence quality")
    score_components["preference_match"] = pref_score

    # Calculate Total Match Score (0 - 100%)
    total_match = sum(score_components.values())
    total_match_pct = int(round(min(100.0, max(0.0, total_match))))

    return {
        "project_id": project.get("project_id"),
        "csr_id": csr_org.get("id", "CSR-ORG-001"),
        "match_score_pct": total_match_pct,
        "score_components": score_components,
        "matching_reasons": reasons,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
    }


def compute_all_matches(
    projects_list: List[Dict[str, Any]],
    csr_org: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Batch computes deterministic CSR match scores across all candidate projects."""
    matches = []
    for proj in projects_list:
        m = calculate_csr_match(proj, csr_org)
        matches.append(m)

    # Sort descending by match_score_pct
    matches.sort(key=lambda x: x["match_score_pct"], reverse=True)
    return matches
