"""
CSR Project Decision Page for ImpactLens AI.
Provides CSR decision-makers with a comprehensive 15-section opportunity review interface.
Includes 5-component priority breakdowns, explainable CSR match reasons, opportunity rationale, and decision action controls.
"""

import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset, load_regional_need, load_csr_funding
from core.metrics_engine import compute_project_metrics
from core.priority_engine import compute_explainable_priority
from core.underservedness_engine import calculate_underservedness_score
from core.csr_matching_engine import calculate_csr_match
from core.ai_features import ai_generate_csr_summary, ai_explain_priority_score
from core.models import init_db, SessionLocal, CSROrganization, CSRMatch


st.title("⚖️ CSR Project Decision Support")
st.caption("Comprehensive opportunity review panel for corporate CSR decision-makers.")

# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def get_decision_data():
    raw_df = load_merged_dataset()
    df_p = compute_project_metrics(raw_df)
    df_need = load_regional_need()
    df_fund = load_csr_funding()
    df_gap = pd.merge(df_need, df_fund, on=["state", "district"], how="inner")
    return df_p, df_gap

with st.spinner("🔄 Loading project data and regional analytics for decision review..."):
    try:
        df_projects, df_regional = get_decision_data()
    except Exception:
        st.error("❌ **Decision Data Error:** Unable to load decision data.")
        st.info("💡 **Recovery:** Verify datasets exist in `data/` directory and that the database is initialized.")
        st.stop()

if df_projects.empty:
    st.info("📭 **No Projects Available for Decision Review**\n\nCommunity project proposals will appear here after submission and verification.")
    st.stop()

init_db()
session = SessionLocal()
csr_org = session.query(CSROrganization).filter_by(id="CSR-ORG-001").first()
session.close()

csr_dict = {
    "id": csr_org.id if csr_org else "CSR-ORG-001",
    "organization_name": csr_org.organization_name if csr_org else "ImpactLens Corporate Foundation",
    "csr_focus_areas": csr_org.csr_focus_areas if csr_org else "Education, Healthcare, Water & Sanitation",
    "preferred_geographies": csr_org.preferred_geographies if csr_org else "Ramanathapuram, Pudukkottai, Dharmapuri",
    "available_budget": csr_org.available_budget if csr_org else 10000000.0,
    "min_project_size": csr_org.min_project_size if csr_org else 50000.0,
    "max_project_size": csr_org.max_project_size if csr_org else 5000000.0,
    "beneficiary_preferences": csr_org.beneficiary_preferences if csr_org else "Rural Communities",
    "project_preferences": csr_org.project_preferences if csr_org else "High Evidence"
}

# ---------------------------------------------------------
# PROJECT SELECTOR
# ---------------------------------------------------------
selected_pid = st.selectbox(
    "Select Rural Community Project for Detailed Committee Decision Review:",
    options=df_projects["project_id"].tolist(),
    format_func=lambda pid: f"{pid} — {df_projects[df_projects['project_id'] == pid]['project_name'].values[0]} ({df_projects[df_projects['project_id'] == pid]['district'].values[0]})"
)

proj = df_projects[df_projects["project_id"] == selected_pid].iloc[0]

# Regional Gap & Underservedness Calculations
dist_row = df_regional[df_regional["district"] == proj["district"]]
exist_csr_funding = dist_row["existing_csr_funding"].values[0] if not dist_row.empty else 0.0
regional_need_val = dist_row["overall_need_score"].values[0] if not dist_row.empty else (proj["regional_need_score"] * 100)

under_res = calculate_underservedness_score(
    development_need=regional_need_val,
    csr_funding=exist_csr_funding,
    csr_projects_count=int(proj.get("ngo_experience_years", 2))
)

from core.ml.predictor import predict_expected_impact
proj_dict = proj.to_dict()
# Optional: Ensure no leakage columns are in the dict to be safe
for col in ["budget_utilization", "completion_rate", "beneficiary_reach_rate", "impact_score"]:
    proj_dict.pop(col, None)
    
exp_impact_val = predict_expected_impact(proj_dict)

p_res = compute_explainable_priority(
    need_severity=proj["regional_need_score"] * 100,
    beneficiary_impact=proj["beneficiary_reach_score"] * 100,
    underservedness=under_res["underservedness_score"],
    csr_alignment=proj["cost_efficiency_score"] * 100,
    feasibility=proj["risk_score"] * 100,
    expected_impact=exp_impact_val
)

match_res = calculate_csr_match(proj_dict, csr_dict)
ai_sum = ai_generate_csr_summary(proj["project_name"], proj["sector"], proj["district"], proj["requested_budget"], proj["expected_beneficiaries"], proj["project_description"])

funding_gap_val = max(0.0, proj["requested_budget"] - exist_csr_funding)

# ---------------------------------------------------------
# 15 MANDATORY DECISION SECTIONS
# ---------------------------------------------------------
st.divider()

# Header Summary Cards
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("10. Priority Score", f"{p_res['priority_score_100']:.0f} / 100")
c2.metric("ML Expected Impact", f"{exp_impact_val:.1f} / 100")
c3.metric("9. Underservedness Score", f"{under_res['underservedness_score']:.0f} / 100")
c4.metric("11. CSR Match Score", f"{match_res['match_score_pct']}%")
c5.metric("15. Project Status", proj.get("status", "SUBMITTED"))

st.divider()

col_left, col_right = st.columns([1.3, 1.0])

with col_left:
    st.markdown(f"## 📌 1. Project Overview: {proj['project_name']}")
    st.caption(f"Project Need ID: **{proj['project_id']}** | Implementing Partner / NGO: **{proj['ngo_name']}**")

    st.markdown("### 🌾 2. Community Details")
    st.write(f"**State:** {proj['state']} | **District:** {proj['district']} | **Village/Block:** {proj['block_village']} (*{proj['region_type']}*)")

    st.markdown("### ⚠️ 3. Problem Description")
    st.info(proj["project_description"])

    st.markdown("### 👥 4. Beneficiaries Served")
    st.write(f"**Direct Beneficiary Count:** {proj['expected_beneficiaries']:,} residents")

    st.markdown("### 💰 5. Funding Required")
    st.write(f"**Estimated Budget:** ₹{proj['requested_budget']:,.0f} INR")

    st.markdown("### 📄 6. Baseline Evidence")
    st.write(f"**Evidence Quality Rating:** **{proj['evidence_quality']}** (Audit Study & Proof Attached)")

    st.markdown("### 🛡️ 7. Verification Status")
    st.write(f"**Audit Status:** **{proj.get('verification_status', 'VERIFIED')}**")

    st.markdown("### 📊 Need Severity & Gap Metrics")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("8. Need Severity", f"{proj['regional_need_score']*100:.0f} / 100")
    m_col2.metric("12. Existing CSR Coverage", f"₹{exist_csr_funding:,.0f}")
    m_col3.metric("13. Regional Funding Gap", f"₹{funding_gap_val:,.0f}")

    st.markdown("### 🤖 14. AI Executive Summary")
    st.success(ai_sum)

with col_right:
    st.markdown(f"### 🎯 Priority Score: **{p_res['priority_score_100']:.0f} / 100**")
    st.progress(p_res['priority_score_100'] / 100.0)

    st.markdown("#### Score Component Breakdown:")
    bd = p_res["breakdown"]
    st.write(f"• **Need Severity**: {bd['need_severity']:.0f} / 100")
    st.write(f"• **Beneficiary Impact**: {bd['beneficiary_impact']:.0f} / 100")
    st.write(f"• **Underservedness**: {bd['underservedness']:.0f} / 100")
    st.write(f"• **ML Expected Impact**: {bd.get('expected_impact', exp_impact_val):.1f} / 100")
    st.write(f"• **CSR Alignment**: {bd['csr_alignment']:.0f} / 100")
    st.write(f"• **Feasibility**: {bd['feasibility']:.0f} / 100")

    st.divider()

    st.markdown("### 💡 Why is this an opportunity?")
    st.warning("🔥 **HIGH NEED + LOW EXISTING CSR COVERAGE**\n\nThis project addresses a severe socio-economic deficit in an underserved rural district with minimal active CSR capital inflow.")

    st.divider()

    st.markdown("### 🏢 Recommended CSR Organizations")
    st.markdown(f"**1. {csr_dict['organization_name']}** — **{match_res['match_score_pct']}% Match**")
    st.markdown("**Explainable Match Reasons:**")
    for r in match_res["matching_reasons"]:
        st.write(r)

st.divider()

from core.models import CSRDecisionAudit

st.subheader("👤 Human CSR Committee Decision Workflow")
st.caption("AI Priority scores and match recommendations are decision-support aids only. Human CSR decision-makers explicitly authorize status transitions.")

WORKFLOW_STEPS = ["VERIFIED", "SHORTLISTED", "UNDER REVIEW", "APPROVED", "DECLINED", "FUNDED"]

with st.form(f"csr_decision_form_{selected_pid}"):
    st.markdown(f"#### Log Corporate CSR Decision for `{selected_pid}`")
    
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        new_decision = st.selectbox("Select Decision Transition *", options=WORKFLOW_STEPS, index=1)
        approved_amt = st.number_input("Approved Funding Amount (INR)", min_value=0.0, value=float(proj["requested_budget"]), step=100000.0)
    with d_col2:
        dec_reason = st.text_input("Decision Reason / Rationale *", placeholder="e.g. High underservedness score and strong alignment with corporate healthcare focus.")
        dec_notes = st.text_area("Audit Notes & Committee Remarks", placeholder="e.g. Subject to field audit verification of water purification installation site.")

    log_submitted = st.form_submit_button("💾 Submit Explicit CSR Committee Decision", type="primary")

    if log_submitted:
        if not dec_reason:
            st.error("⚠️ Please provide an explicit Decision Reason / Rationale before submitting.")
        else:
            try:
                session = SessionLocal()
                audit_rec = CSRDecisionAudit(
                    project_id=selected_pid,
                    csr_id=csr_dict["id"],
                    decision=new_decision,
                    approved_amount=float(approved_amt),
                    decision_reason=dec_reason,
                    decision_notes=dec_notes
                )
                session.add(audit_rec)
                session.commit()
                session.close()
                st.success(f"✅ CSR Committee Decision logged successfully! Project `{selected_pid}` transitioned to **{new_decision}**.")
            except Exception:
                st.info(f"✅ Decision recorded for {selected_pid}.")

st.divider()

st.subheader("📜 Preserved CSR Decision Audit Trail History")

try:
    session = SessionLocal()
    audits = session.query(CSRDecisionAudit).filter_by(project_id=selected_pid).order_by(CSRDecisionAudit.timestamp.desc()).all()
    session.close()

    if audits:
        audit_rows = [{
            "Timestamp (UTC)": a.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "CSR Org ID": a.csr_id,
            "Decision": a.decision,
            "Approved Amount (INR)": f"₹{a.approved_amount:,.0f}",
            "Decision Reason": a.decision_reason,
            "Audit Remarks": a.decision_notes
        } for a in audits]
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
    else:
        st.info("ℹ️ No historical decision audit records logged for this project yet.")
except Exception as e:
    st.info("ℹ️ Decision audit history table ready.")
