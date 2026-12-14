"""
CSR Decision Support Dashboard for ImpactLens AI.
Centered around Underserved Opportunities, Priority Projects, Funding Deficits, and CSR Matches.
Maps are strictly secondary/optional visualization components.
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset, load_regional_need, load_csr_funding
from core.metrics_engine import compute_project_metrics
from core.underservedness_engine import compute_dataset_underservedness
from core.priority_engine import compute_explainable_priority
from core.models import init_db, SessionLocal, CSROrganization
from core.csr_matching_engine import calculate_csr_match


from core.global_styles import inject_global_css

inject_global_css()

st.title("📊 CSR Decision Support Dashboard")
st.caption("Discover high-need communities overlooked by CSR, understand verified needs, and connect them with suitable organizations.")

# ---------------------------------------------------------
# DATA LOADING & COMPUTATIONS
# ---------------------------------------------------------
@st.cache_data
def load_dashboard_data():
    raw_df = load_merged_dataset()
    df_proj = compute_project_metrics(raw_df)
    
    df_need = load_regional_need()
    df_fund = load_csr_funding()
    
    df_gap = pd.merge(df_need, df_fund, on=["state", "district"], how="inner")
    df_gap = compute_dataset_underservedness(df_gap)
    return df_proj, df_gap

with st.spinner("🔄 Loading verified rural community needs and regional analytics..."):
    try:
        df_projects, df_regional = load_dashboard_data()
    except Exception:
        st.error("❌ **Dashboard Data Error:** Unable to load project analytics data.")
        st.info("💡 **Recovery:** Verify CSV datasets exist in data directory.")
        st.stop()

if df_projects.empty:
    st.info("📭 **No Project Submissions Found**\n\nThe opportunity pipeline is empty. Community leaders can submit rural development needs through the **Community Needs** page.")
    st.stop()

# Load Active CSR Profile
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
# TOP METRICS CARDS (6 Key Indicators)
# ---------------------------------------------------------
tot_projects = len(df_projects)
verif_projects = len(df_projects[df_projects["verification_status"].isin(["VERIFIED", "Field Verified", "Audit Approved"])])
high_priority_cnt = sum(1 for _, r in df_projects.iterrows() if (r["regional_need_score"] * 100) >= 70)
underserved_districts_cnt = len(df_regional[df_regional["underservedness_score_100"] >= 70])
tot_req_funding = df_projects["requested_budget"].sum()
tot_exist_funding = df_regional["existing_csr_funding"].sum()
funding_gap = max(0.0, tot_req_funding - tot_exist_funding)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Verified Rural Projects", f"{verif_projects} / {tot_projects}")
k2.metric("High-Priority Needs", f"{high_priority_cnt} Needs")
k3.metric("Underserved Districts", f"{underserved_districts_cnt} Districts")
k4.metric("Total Funding Needed", f"₹{tot_req_funding:,.0f}")
k5.metric("Existing CSR Capital", f"₹{tot_exist_funding:,.0f}")
k6.metric("Regional Funding Deficit", f"₹{funding_gap:,.0f}", delta="Capital Shortfall", delta_color="inverse")

st.divider()

# ---------------------------------------------------------
# MULTI-ATTRIBUTE FILTERS
# ---------------------------------------------------------
st.sidebar.header("🔍 Dashboard Filters")
f_state = st.sidebar.selectbox("State", ["All", "Tamil Nadu"])

all_districts = ["All"] + sorted(list(df_projects["district"].unique()))
f_district = st.sidebar.selectbox("District", all_districts)

all_categories = ["All"] + sorted(list(df_projects["sector"].unique()))
f_category = st.sidebar.selectbox("Category / Sector", all_categories)

all_verif = ["All"] + sorted(list(df_projects["verification_status"].unique()))
f_verif = st.sidebar.selectbox("Verification Status", all_verif)

min_b = int(df_projects["requested_budget"].min())
max_b = int(df_projects["requested_budget"].max())
f_budget = st.sidebar.slider("Funding Required Range (INR)", min_value=min_b, max_value=max_b, value=(min_b, max_b), step=500000)

# Filter Dataset
filtered_df = df_projects.copy()

if f_district != "All":
    filtered_df = filtered_df[filtered_df["district"] == f_district]
if f_category != "All":
    filtered_df = filtered_df[filtered_df["sector"] == f_category]
if f_verif != "All":
    filtered_df = filtered_df[filtered_df["verification_status"] == f_verif]

filtered_df = filtered_df[
    (filtered_df["requested_budget"] >= f_budget[0]) &
    (filtered_df["requested_budget"] <= f_budget[1])
]

# ---------------------------------------------------------
# MAIN SECTION: UNDERSERVED CSR OPPORTUNITIES
# ---------------------------------------------------------
st.subheader("🎯 Underserved CSR Opportunities")
st.caption("Ranked table of rural development opportunities featuring calculated Priority, Underservedness, and CSR Match Scores.")

# Process rows with calculated engines
opp_rows = []
for idx, row in filtered_df.iterrows():
    need_score_100 = row["regional_need_score"] * 100
    fund_gap_100 = row["funding_gap_score"] * 100
    
    proj_dict = row.to_dict()
    for col in ["budget_utilization", "completion_rate", "beneficiary_reach_rate", "impact_score"]:
        proj_dict.pop(col, None)
        
    # Priority Score calculation
    p_res = compute_explainable_priority(
        need_severity=need_score_100,
        beneficiary_impact=row["beneficiary_reach_score"] * 100,
        underservedness=fund_gap_100,
        csr_alignment=row["cost_efficiency_score"] * 100,
        feasibility=row["risk_score"] * 100,
        project_dict=proj_dict
    )
    
    # CSR Match calculation
    match_res = calculate_csr_match(row.to_dict(), csr_dict)
    
    # Find district existing funding
    dist_match = df_regional[df_regional["district"] == row["district"]]
    exist_fund = dist_match["existing_csr_funding"].values[0] if not dist_match.empty else 0.0
    under_score = dist_match["underservedness_score_100"].values[0] if not dist_match.empty else fund_gap_100

    opp_rows.append({
        "ID": row["project_id"],
        "Project Title": row["project_name"],
        "District": row["district"],
        "Category": row["sector"],
        "Priority Score": f"{p_res['priority_score_100']:.0f}/100",
        "Underservedness Score": f"{under_score:.0f}/100",
        "Existing CSR Coverage": f"₹{exist_fund:,.0f}",
        "Funding Required": f"₹{row['requested_budget']:,.0f}",
        "Beneficiaries": f"{row['expected_beneficiaries']:,}",
        "Recommended Match": f"{match_res['match_score_pct']}%",
        "Verification": row.get("verification_status", "VERIFIED")
    })

df_opp_display = pd.DataFrame(opp_rows)
st.dataframe(df_opp_display, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------
# OPEN FULL PROJECT INSPECTOR
# ---------------------------------------------------------
st.subheader("🔍 Full Project Opportunity Inspector")
sel_pid = st.selectbox("Select Project Opportunity to Inspect Details:", options=filtered_df["project_id"].tolist())

if sel_pid:
    proj_data = filtered_df[filtered_df["project_id"] == sel_pid].iloc[0]
    m_info = calculate_csr_match(proj_data.to_dict(), csr_dict)

    c_det1, c_det2 = st.columns([1.2, 1.0])
    with c_det1:
        st.markdown(f"### {proj_data['project_name']} (`{sel_pid}`)")
        st.markdown(f"**Submitter Lead / NGO:** {proj_data['ngo_name']}")
        st.markdown(f"**Structured Location:** {proj_data['block_village']}, {proj_data['district']} District (*{proj_data['region_type']}*)")
        st.markdown(f"**Funding Required:** ₹{proj_data['requested_budget']:,.0f} | **Beneficiaries:** {proj_data['expected_beneficiaries']:,}")
        st.info(f"**Problem Description:** {proj_data['project_description']}")

    with c_det2:
        st.markdown(f"#### Recommended CSR Match: **{m_info['match_score_pct']}%**")
        st.progress(m_info['match_score_pct'] / 100.0)
        st.markdown("**CSR Matching Reasons:**")
        for r in m_info["matching_reasons"]:
            st.write(r)

st.divider()

# ---------------------------------------------------------
# SECONDARY / OPTIONAL VISUALIZATION: CSR OPPORTUNITY MAP
# ---------------------------------------------------------
with st.expander("🗺️ View Secondary CSR Opportunity Map & Need Deficit Scatter"):
    st.caption("Secondary visualization mapping regional overall social need against existing CSR capital. (Independent of Google Maps API).")
    
    fig_map = px.scatter(
        df_regional,
        x="existing_csr_funding",
        y="overall_need_score",
        size="underservedness_score_100",
        color="gap_category",
        hover_name="district",
        title="Regional CSR Capital Deficit Scatter",
        labels={"existing_csr_funding": "Existing CSR Funding (INR)", "overall_need_score": "Overall Need Score (0-100)"}
    )
    st.plotly_chart(fig_map, use_container_width=True)
