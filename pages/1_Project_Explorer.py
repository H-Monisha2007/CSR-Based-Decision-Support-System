import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics


st.title("🔍 Project Explorer")
st.caption("Search, filter, and analyze rural development proposals across regions and sectors.")

# Load Data
@st.cache_data
def get_explorer_data():
    try:
        df = load_merged_dataset()
        df = compute_project_metrics(df)
        return df
    except Exception as e:
        return pd.DataFrame()

df_projects = get_explorer_data()

if df_projects.empty:
    st.warning("No project data available. Please generate datasets or seed demo data.")
    st.stop()

# ---------------------------------------------------------
# FILTERS
# ---------------------------------------------------------
with st.expander("🔎 Search & Filter Projects", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        search_query = st.text_input("Search (ID, Name, NGO)")
        sector_filter = st.multiselect("Sector", options=sorted(df_projects["sector"].dropna().unique()))
    with col2:
        state_filter = st.multiselect("State", options=sorted(df_projects["state"].dropna().unique()))
        district_filter = st.multiselect("District", options=sorted(df_projects["district"].dropna().unique()))
    with col3:
        status_filter = st.multiselect("Verification Status", options=sorted(df_projects["verification_status"].dropna().unique()))
        evidence_filter = st.multiselect("Evidence Quality", options=sorted(df_projects["evidence_quality"].dropna().unique()))
    with col4:
        min_funding = float(df_projects["requested_budget"].min())
        max_funding = float(df_projects["requested_budget"].max())
        funding_range = st.slider("Funding Range (INR)", min_value=min_funding, max_value=max_funding, value=(min_funding, max_funding), step=100000.0)

# Filter Application
filtered_df = df_projects.copy()

if search_query:
    q = search_query.lower()
    filtered_df = filtered_df[
        filtered_df["project_id"].str.lower().str.contains(q) |
        filtered_df["project_name"].str.lower().str.contains(q) |
        filtered_df["ngo_name"].str.lower().str.contains(q)
    ]

if sector_filter:
    filtered_df = filtered_df[filtered_df["sector"].isin(sector_filter)]
if state_filter:
    filtered_df = filtered_df[filtered_df["state"].isin(state_filter)]
if district_filter:
    filtered_df = filtered_df[filtered_df["district"].isin(district_filter)]
if status_filter:
    filtered_df = filtered_df[filtered_df["verification_status"].isin(status_filter)]
if evidence_filter:
    filtered_df = filtered_df[filtered_df["evidence_quality"].isin(evidence_filter)]

filtered_df = filtered_df[
    (filtered_df["requested_budget"] >= funding_range[0]) &
    (filtered_df["requested_budget"] <= funding_range[1])
]

# ---------------------------------------------------------
# KPIs
# ---------------------------------------------------------
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
total_projects = len(filtered_df)
total_budget = filtered_df["requested_budget"].sum() if total_projects > 0 else 0
total_beneficiaries = filtered_df["expected_beneficiaries"].sum() if total_projects > 0 else 0
verified_projects = len(filtered_df[filtered_df["verification_status"].str.upper() == "VERIFIED"]) if "verification_status" in filtered_df else 0

# Count high priority projects based on underservedness_index roughly >= 0.7
high_priority = len(filtered_df[filtered_df["underservedness_index"] >= 0.7]) if "underservedness_index" in filtered_df else 0

kpi1.metric("Total Projects", f"{total_projects}")
kpi2.metric("Verified Projects", f"{verified_projects}")
kpi3.metric("High-Priority", f"{high_priority}")
kpi4.metric("Total Funding Req.", f"₹{total_budget / 10000000:.2f} Cr")
kpi5.metric("Total Beneficiaries", f"{total_beneficiaries:,}")

st.divider()

if filtered_df.empty:
    st.info("No projects match the current filter criteria.")
else:
    # ---------------------------------------------------------
    # PROJECT TABLE
    # ---------------------------------------------------------
    st.markdown("### 📋 Project Directory")
    display_cols = ["project_id", "project_name", "sector", "district", "requested_budget", "expected_beneficiaries", "verification_status", "underservedness_index"]
    show_df = filtered_df[display_cols].copy()
    st.dataframe(show_df, use_container_width=True, hide_index=True)

    st.divider()

    # ---------------------------------------------------------
    # PROJECT DETAILS SELECTOR
    # ---------------------------------------------------------
    st.markdown("### 🔍 Detailed Project View")
    selected_project_id = st.selectbox("Select a Project ID for detailed analysis", options=filtered_df["project_id"].tolist())

    if selected_project_id:
        selected_proj = filtered_df[filtered_df["project_id"] == selected_project_id].iloc[0]
        
        st.markdown(f"#### {selected_proj['project_name']}")
        
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown(f"**NGO:** {selected_proj['ngo_name']}")
            st.markdown(f"**Sector:** {selected_proj['sector']}")
            st.markdown(f"**Location:** {selected_proj['district']}, {selected_proj['state']}")
        with d2:
            st.markdown(f"**Budget:** ₹{selected_proj['requested_budget']:,.2f}")
            st.markdown(f"**Beneficiaries:** {selected_proj['expected_beneficiaries']:,}")
            st.markdown(f"**Duration:** {selected_proj['duration_months']} months")
        with d3:
            st.markdown(f"**Verification:** {selected_proj['verification_status']}")
            st.markdown(f"**Evidence Quality:** {selected_proj['evidence_quality']}")
            st.markdown(f"**Execution Risk:** {selected_proj.get('execution_risk', 'Unknown')}")
            
        st.markdown("**Description:**")
        st.write(selected_proj.get("project_description", "No description available."))
        
        st.markdown("#### ⚙️ Calculated Engine Scores")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Underservedness Index", f"{selected_proj.get('underservedness_index', 0.0) * 100:.1f}/100")
        s2.metric("Regional Need Score", f"{selected_proj.get('regional_need_score', 0.0) * 100:.1f}/100")
        s3.metric("Beneficiary Reach", f"{selected_proj.get('beneficiary_reach_score', 0.0) * 100:.1f}/100")
        s4.metric("Cost Efficiency", f"{selected_proj.get('cost_efficiency_score', 0.0) * 100:.1f}/100")
