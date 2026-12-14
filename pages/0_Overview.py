"""
IMPACTLENS AI — CSR Decision Support for Underserved Rural Development
Overview Page (Decision Dashboard)
"""

import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset, load_regional_need, load_csr_funding
from core.metrics_engine import compute_project_metrics
from core.underservedness_engine import compute_dataset_underservedness
from core.priority_engine import compute_explainable_priority
from core.models import init_db, SessionLocal, CSROrganization
from core.csr_matching_engine import calculate_csr_match

from core.global_styles import inject_global_css

inject_global_css()

# ---------------------------------------------------------
# HEADER & SUBTITLE
# ---------------------------------------------------------
st.title("🌾 ImpactLens AI")
st.subheader("CSR Decision Support for Underserved Rural Development")
st.caption("DEMO / PROTOTYPE DATA — Synthetic benchmark data for hackathon evaluation.")
st.caption("Identify high-need communities with low existing CSR coverage, prioritize verified projects, and connect them with suitable CSR organizations.")

st.divider()

# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def load_home_data():
    raw_df = load_merged_dataset()
    df_proj = compute_project_metrics(raw_df)
    df_need = load_regional_need()
    df_fund = load_csr_funding()
    df_gap = pd.merge(df_need, df_fund, on=["state", "district"], how="inner")
    df_gap = compute_dataset_underservedness(df_gap)
    return df_proj, df_gap

try:
    df_projects, df_regional = load_home_data()
except Exception:
    st.error("❌ Unable to load dashboard data. Please ensure data files exist.")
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
    "available_budget": csr_org.available_budget if csr_org else 15000000.0,
    "min_project_size": csr_org.min_project_size if csr_org else 100000.0,
    "max_project_size": csr_org.max_project_size if csr_org else 5000000.0,
    "beneficiary_preferences": csr_org.beneficiary_preferences if csr_org else "Rural Communities",
    "project_preferences": csr_org.project_preferences if csr_org else "High Evidence"
}

# ---------------------------------------------------------
# SECTION 1 — KEY METRICS (5 CLEAN KPI CARDS)
# ---------------------------------------------------------
tot_projects = len(df_projects)
verif_cnt = len(df_projects[df_projects["verification_status"].isin(["VERIFIED", "Field Verified", "Audit Approved"])])
high_priority_cnt = sum(1 for _, r in df_projects.iterrows() if (r["regional_need_score"] * 100) >= 70)
underserved_cnt = len(df_regional[df_regional["underservedness_score_100"] >= 70])
tot_req = df_projects["requested_budget"].sum()
tot_exist = df_regional["existing_csr_funding"].sum()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Verified Projects", f"{verif_cnt} / {tot_projects}")
m2.metric("High-Priority Projects", f"{high_priority_cnt}")
m3.metric("Potentially Underserved Districts", f"{underserved_cnt}")
m4.metric("Total Funding Requested", f"₹{tot_req/100000:,.1f} Lakh")
m5.metric("Existing CSR Funding", f"₹{tot_exist/100000:,.1f} Lakh")

st.divider()

# ---------------------------------------------------------
# SECTION 2 — POTENTIALLY UNDERSERVED CSR OPPORTUNITIES
# ---------------------------------------------------------
st.header("🎯 Potentially Underserved CSR Opportunities")
st.caption("High development need combined with low existing CSR coverage.")

opp_rows = []
for idx, row in df_projects.iterrows():
    need_score_100 = row["regional_need_score"] * 100
    fund_gap_100 = row["funding_gap_score"] * 100
    
    proj_dict = row.to_dict()
    for col in ["budget_utilization", "completion_rate", "beneficiary_reach_rate", "impact_score"]:
        proj_dict.pop(col, None)
        
    p_res = compute_explainable_priority(
        need_severity=need_score_100,
        beneficiary_impact=row["beneficiary_reach_score"] * 100,
        underservedness=fund_gap_100,
        csr_alignment=row["cost_efficiency_score"] * 100,
        feasibility=row["risk_score"] * 100,
        project_dict=proj_dict
    )
    
    match_res = calculate_csr_match(row.to_dict(), csr_dict)
    dist_match = df_regional[df_regional["district"] == row["district"]]
    exist_fund = dist_match["existing_csr_funding"].values[0] if not dist_match.empty else 0.0
    under_score = dist_match["underservedness_score_100"].values[0] if not dist_match.empty else fund_gap_100
    
    cov_level = "Very Low" if exist_fund == 0 else ("Low" if exist_fund <= 1000000 else "Moderate")

    opp_rows.append({
        "id": row["project_id"],
        "title": row["project_name"],
        "district": row["district"],
        "state": row["state"],
        "category": row["sector"],
        "verification": row.get("verification_status", "VERIFIED"),
        "priority_score": p_res["priority_score_100"],
        "underservedness_score": under_score,
        "beneficiaries": row["expected_beneficiaries"],
        "funding_required": row["requested_budget"],
        "csr_coverage": cov_level,
        "funding_gap": max(0.0, row["requested_budget"] - exist_fund),
        "match_pct": match_res["match_score_pct"],
        "row_data": row
    })

df_opps = pd.DataFrame(opp_rows)
# Filter top underserved opportunities
top_opps = df_opps.sort_values(by=["underservedness_score", "priority_score"], ascending=False).head(4)

for _, item in top_opps.iterrows():
    with st.container():
        st.markdown(f"### {item['title']} ({item['id']})")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"**Location:** {item['district']}, {item['state']}\n\n**Category:** {item['category']}")
        c2.markdown(f"**Verification:** {item['verification']}\n\n**Beneficiaries:** {item['beneficiaries']:,}")
        c3.markdown(f"**Priority Score:** {item['priority_score']:.0f} / 100\n\n**Underservedness Score:** {item['underservedness_score']:.0f} / 100")
        c4.markdown(f"**Funding Required:** ₹{item['funding_required']/100000:,.1f} Lakh\n\n**CSR Coverage:** {item['csr_coverage']} (Gap: ₹{item['funding_gap']/100000:,.1f} Lakh)")
        
        st.write(f"**Recommended CSR Partner Match:** {csr_dict['organization_name']} — **{item['match_pct']}% Match**")
        st.caption(f"Problem: {item['row_data']['project_description']}")
        st.divider()

st.divider()

# ---------------------------------------------------------
# SECTION 3 — FUNDING GAP ANALYTICS
# ---------------------------------------------------------
st.header("📈 Where CSR Coverage Falls Short")
st.caption("District-level analytics comparing development need, existing CSR capital, and requested funding deficits.")

df_gap_table = df_regional[["district", "overall_need_score", "number_of_projects", "existing_csr_funding", "underservedness_score_100"]].copy()

# Add requested funding from projects
proj_req = df_projects.groupby("district")["requested_budget"].sum().reset_index()
df_gap_table = pd.merge(df_gap_table, proj_req, on="district", how="left").fillna(0.0)

df_gap_table["funding_gap"] = df_gap_table.apply(lambda r: max(0.0, r["requested_budget"] - r["existing_csr_funding"]), axis=1)

df_disp_gap = df_gap_table.rename(columns={
    "district": "District",
    "overall_need_score": "Development Need",
    "number_of_projects": "Existing CSR Projects",
    "existing_csr_funding": "Existing CSR Funding (INR)",
    "requested_budget": "Funding Requested (INR)",
    "funding_gap": "Funding Gap (INR)",
    "underservedness_score_100": "Underservedness Score"
})

df_disp_gap["Existing CSR Funding (INR)"] = df_disp_gap["Existing CSR Funding (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_disp_gap["Funding Requested (INR)"] = df_disp_gap["Funding Requested (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_disp_gap["Funding Gap (INR)"] = df_disp_gap["Funding Gap (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_disp_gap["Underservedness Score"] = df_disp_gap["Underservedness Score"].apply(lambda x: f"{x:.0f}/100")

st.dataframe(df_disp_gap.sort_values(by="Development Need", ascending=False), use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------
# SECTION 4 — HIGH-PRIORITY PROJECTS
# ---------------------------------------------------------
st.header("📋 High-Priority Verified Projects")
st.caption("Compact directory of top priority community project submissions.")

df_p_table = df_opps[["id", "title", "district", "category", "priority_score", "underservedness_score", "funding_required", "verification"]].copy()
df_p_table.rename(columns={
    "id": "ID",
    "title": "Project Title",
    "district": "Location",
    "category": "Category",
    "priority_score": "Priority",
    "underservedness_score": "Underservedness",
    "funding_required": "Funding Required (INR)",
    "verification": "Status"
}, inplace=True)

df_p_table["Priority"] = df_p_table["Priority"].apply(lambda x: f"{x:.0f}/100")
df_p_table["Underservedness"] = df_p_table["Underservedness"].apply(lambda x: f"{x:.0f}/100")
df_p_table["Funding Required (INR)"] = df_p_table["Funding Required (INR)"].apply(lambda x: f"₹{x:,.0f}")

st.dataframe(df_p_table.sort_values(by="Priority", ascending=False), use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------
# SECTION 5 — RECOMMENDED CSR PARTNERS
# ---------------------------------------------------------
st.header("🏢 Recommended CSR Partners")
st.caption("Corporate CSR partner compatibility for top prioritized community opportunities.")

flagship_proj = df_projects[df_projects["project_id"] == "PRJ-001"].iloc[0]
m_flag = calculate_csr_match(flagship_proj.to_dict(), csr_dict)

rc1, rc2 = st.columns([1.2, 1.0])
with rc1:
    st.markdown(f"### {csr_dict['organization_name']}")
    st.markdown(f"**Match Score:** `{m_flag['match_score_pct']}% Match`")
    st.markdown("**Matching Reasons:**")
    for r in m_flag["matching_reasons"]:
        st.write(r)

with rc2:
    st.info(f"Targeting: `{flagship_proj['project_name']}` ({flagship_proj['district']})")
    st.write(f"Funding Gap: ₹{flagship_proj['requested_budget']:,.0f}")
    st.caption("CSR Organizations remain the final decision-makers. No auto-funding.")

st.divider()

# ---------------------------------------------------------
# SECTION 6 — RECENT ACTIVITY
# ---------------------------------------------------------
st.header("⏱️ Recent Platform Activity")

activities = [
    {"Time": "10 mins ago", "Action": "Project Submitted", "Details": "Kadaladi Solar Water Plant submitted by Kadaladi Panchayat"},
    {"Time": "1 hour ago", "Action": "Project Verified", "Details": "Harur School Sanitation Project verified by Admin"},
    {"Time": "3 hours ago", "Action": "Project Shortlisted", "Details": "PRJ-001 shortlisted by ImpactLens Corporate Foundation"},
    {"Time": "1 day ago", "Action": "Project Approved", "Details": "Gandarvakkottai Clinic Equipment approved for ₹12 Lakh funding"},
    {"Time": "2 days ago", "Action": "Project Progress Updated", "Details": "Kurinjipadi Water Well reached 60% construction completion"}
]

st.dataframe(pd.DataFrame(activities), use_container_width=True, hide_index=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🌾 ImpactLens AI")
st.sidebar.caption("CSR Decision Support Platform v2.0")
