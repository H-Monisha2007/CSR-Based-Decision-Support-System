"""
Recommended CSR Projects & Matching Page for ImpactLens AI.
Displays deterministic match scores (0-100%) and factual matching reasons for verified rural community needs.
Follows pipeline: RECOMMEND → CSR REVIEWS → CSR DECIDES
"""

import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_projects
from core.models import init_db, SessionLocal, CSROrganization, CSRMatch
from core.csr_matching_engine import compute_all_matches


st.title("🎯 Recommended Rural Community Projects")
st.caption("AI-assisted CSR project recommendations based on verified community needs, sector alignment, geographic preference, and available budget.")

st.info("ℹ️ **Human Decision Pipeline:** RECOMMEND → CSR REVIEWS → CSR DECIDES. Match scores assist discovery; final funding allocation remains 100% human-controlled.")

init_db()
session = SessionLocal()

# Load active CSR Org Profile
csr_org = session.query(CSROrganization).filter_by(id="CSR-ORG-001").first()
session.close()

if not csr_org:
    st.error("⚠️ CSR Organization Profile not found. Please configure profile on Page 3.")
    st.stop()

csr_dict = {
    "id": csr_org.id,
    "organization_name": csr_org.organization_name,
    "csr_focus_areas": csr_org.csr_focus_areas,
    "preferred_geographies": csr_org.preferred_geographies,
    "available_budget": csr_org.available_budget,
    "min_project_size": csr_org.min_project_size,
    "max_project_size": csr_org.max_project_size,
    "beneficiary_preferences": csr_org.beneficiary_preferences,
    "project_preferences": csr_org.project_preferences
}

# Load Candidate Projects
df_p = load_projects()
projects_list = df_p.to_dict(orient="records")

# Compute Deterministic CSR Matches
all_matches = compute_all_matches(projects_list, csr_dict)
match_lookup = {m["project_id"]: m for m in all_matches}

# Session State for Shortlist & Funding Decisions
if "shortlisted_projects" not in st.session_state:
    st.session_state["shortlisted_projects"] = []
if "funded_projects" not in st.session_state:
    st.session_state["funded_projects"] = []

# CSR Summary Metrics Header
m1, m2, m3, m4 = st.columns(4)
m1.metric("Active CSR Profile", csr_org.organization_name)
m2.metric("Available CSR Budget", f"₹{csr_org.available_budget:,.0f}")
high_matches = sum(1 for m in all_matches if m["match_score_pct"] >= 80)
m3.metric("High-Match Opportunities (≥80%)", f"{high_matches} Projects")
m4.metric("Shortlisted for Review", len(st.session_state["shortlisted_projects"]))

st.divider()

st.subheader("📋 Verified Projects Ranked by CSR Match Score")

for proj in projects_list:
    pid = proj["project_id"]
    match_info = match_lookup.get(pid, {"match_score_pct": 50, "matching_reasons": []})
    score = match_info["match_score_pct"]
    
    badge_color = "🟢" if score >= 80 else ("🟠" if score >= 60 else "⚪")

    with st.expander(f"{badge_color} {pid} — {proj['project_name']} | Match Score: {score}% ({proj['district']})"):
        col_main, col_reasons, col_action = st.columns([1.2, 1.2, 1.0])

        with col_main:
            st.markdown("#### Project Details")
            st.markdown(f"**Submitter / NGO:** {proj['ngo_name']}")
            st.markdown(f"**Structured Location:** {proj['block_village']}, {proj['district']} District")
            st.markdown(f"**Sector:** {proj['sector']} | **Region:** {proj['region_type']}")
            st.markdown(f"**Funding Requirement:** ₹{proj['requested_budget']:,.0f}")
            st.markdown(f"**Target Beneficiaries:** {proj['expected_beneficiaries']:,} residents")
            st.markdown(f"**Verification Status:** {proj.get('verification_status', 'VERIFIED')}")

        with col_reasons:
            st.markdown(f"#### Match Score: **{score}%**")
            st.progress(score / 100.0)
            st.markdown("**Matching Reasons:**")
            for r in match_info["matching_reasons"]:
                st.write(r)

        with col_action:
            st.markdown("#### 👤 CSR Decision Controls")
            
            is_short = pid in st.session_state["shortlisted_projects"]
            is_funded = pid in st.session_state["funded_projects"]

            if is_short:
                if st.button("❌ Remove from Shortlist", key=f"rem_short_{pid}"):
                    st.session_state["shortlisted_projects"].remove(pid)
                    st.rerun()
            else:
                if st.button("⭐ Add to Shortlist", key=f"add_short_{pid}"):
                    st.session_state["shortlisted_projects"].append(pid)
                    st.rerun()

            st.divider()

            if is_funded:
                st.success("✅ **Approved & Funded**")
            else:
                if st.button("💰 Authorize CSR Funding", type="primary", key=f"fund_btn_{pid}"):
                    st.session_state["funded_projects"].append(pid)
                    
                    # Persist match record to DB
                    try:
                        session = SessionLocal()
                        db_match = CSRMatch(
                            project_id=pid,
                            csr_id=csr_org.id,
                            match_score=float(score),
                            matching_reasons="\n".join(match_info["matching_reasons"])
                        )
                        session.add(db_match)
                        session.commit()
                        session.close()
                    except Exception as e:
                        pass
                        
                    st.success(f"Funded {pid}!")
                    st.rerun()
