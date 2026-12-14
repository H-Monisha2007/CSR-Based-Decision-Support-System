"""
CSR Coverage & Funding Gap Analytics Page for ImpactLens AI.
Analyzes regional CSR distribution, high-need / low-coverage opportunities, and funding deficits across rural districts.
Explicitly labels stored data vs calculated indicators vs demo data without claiming causation.
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_regional_need, load_csr_funding, load_merged_dataset
from core.need_gap_engine import compute_regional_need_gap
from core.underservedness_engine import compute_dataset_underservedness
from core.metrics_engine import compute_project_metrics


st.title("📈 CSR Coverage & Funding Gap Analytics")
st.caption("Visualizing corporate CSR capital distribution, target district needs, and potentially underserved development opportunities.")

st.info("ℹ️ **Data Provenance & Responsible Analytics Notice:** Data displayed below is labeled as **Calculated Indicators** derived from **Synthetic Benchmark Data**. Highlighted patterns represent *potentially underserved opportunities* and do not claim direct causation.")

# ---------------------------------------------------------
# DATA PROCESSING
# ---------------------------------------------------------
@st.cache_data
def get_analytics_data():
    df_need = load_regional_need()
    df_fund = load_csr_funding()
    df_gap = compute_regional_need_gap(df_need, df_fund)
    df_under = compute_dataset_underservedness(df_gap)
    
    # Merge project proposal demand
    df_proj = compute_project_metrics(load_merged_dataset())
    proj_agg = df_proj.groupby("district").agg(
        new_funding_requested=("requested_budget", "sum"),
        project_count=("project_id", "count")
    ).reset_index()
    
    df_merged = pd.merge(df_under, proj_agg, on="district", how="left")
    df_merged["new_funding_requested"] = df_merged["new_funding_requested"].fillna(0.0)
    df_merged["funding_gap"] = df_merged["overall_need_score"] * 100000 - df_merged["existing_csr_funding"]
    df_merged["funding_gap"] = df_merged["funding_gap"].apply(lambda x: max(0.0, x))
    return df_merged, df_proj

try:
    df_analytics, df_projects = get_analytics_data()
except Exception:
    st.error("Error loading analytics datasets. Please check data files.")
    st.stop()

# ---------------------------------------------------------
# TOP METRIC SUMMARY CARDS
# ---------------------------------------------------------
tot_districts = len(df_analytics)
high_need_low_cov = len(df_analytics[(df_analytics["overall_need_score"] >= 70) & (df_analytics["existing_csr_funding"] <= 5000000)])
tot_exist_csr = df_analytics["existing_csr_funding"].sum()
tot_new_req = df_analytics["new_funding_requested"].sum()
net_gap = df_analytics["funding_gap"].sum()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Target Districts", f"{tot_districts} Districts", help="🏷️ Stored Census Data")
m2.metric("Potentially Underserved", f"{high_need_low_cov} Opportunities", delta="High Need + Low CSR", delta_color="inverse")
m3.metric("Existing CSR Funding", f"₹{tot_exist_csr:,.0f}", help="🏷️ Stored CSR Allocations")
m4.metric("New Funding Requested", f"₹{tot_new_req:,.0f}", help="🏷️ Active Project Proposals")
m5.metric("Net Regional Deficit", f"₹{net_gap:,.0f}", help="📊 Calculated Indicator", delta="Capital Shortfall", delta_color="inverse")

st.divider()

# ---------------------------------------------------------
# 5 USEFUL VISUALIZATIONS
# ---------------------------------------------------------
st.subheader("📊 Visual Analytics & Opportunity Patterns")

v_col1, v_col2 = st.columns(2)

with v_col1:
    st.markdown("#### 1. Need vs CSR Coverage Scatter")
    st.caption("Highlights potentially underserved opportunities in the upper-left quadrant (High Need + Low Coverage).")
    
    fig_scat = px.scatter(
        df_analytics,
        x="existing_csr_funding",
        y="overall_need_score",
        size="underservedness_score_100",
        color="gap_category",
        hover_name="district",
        title="Development Need vs Existing CSR Coverage",
        labels={"existing_csr_funding": "Existing CSR Funding (INR)", "overall_need_score": "Development Need Score (0-100)"}
    )
    fig_scat.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="High Need (70)")
    fig_scat.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_scat, use_container_width=True)

with v_col2:
    st.markdown("#### 2. Existing CSR Funding by District")
    st.caption("Existing corporate CSR capital distribution across target districts.")
    
    fig_csr_bar = px.bar(
        df_analytics.sort_values(by="existing_csr_funding", ascending=False),
        x="district",
        y="existing_csr_funding",
        color="district",
        title="Existing CSR Funding Distribution (INR)",
        labels={"existing_csr_funding": "CSR Funding (INR)", "district": "District"}
    )
    fig_csr_bar.update_layout(height=350, showlegend=False, xaxis_tickangle=-35, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_csr_bar, use_container_width=True)

st.divider()

v_col3, v_col4 = st.columns(2)

with v_col3:
    st.markdown("#### 3. Community Needs by Sector Category")
    st.caption("Distribution of submitted project proposals by development category.")
    
    cat_df = df_projects.groupby("sector")["requested_budget"].sum().reset_index()
    fig_cat_pie = px.pie(
        cat_df,
        names="sector",
        values="requested_budget",
        title="Funding Demand by Sector Category",
        hole=0.3
    )
    fig_cat_pie.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_cat_pie, use_container_width=True)

with v_col4:
    st.markdown("#### 4. High-Need / Low-Coverage Opportunities")
    st.caption("Districts ranked by calculated Underservedness Score (0-100).")
    
    df_under_sort = df_analytics.sort_values(by="underservedness_score_100", ascending=True)
    fig_under_bar = px.bar(
        df_under_sort,
        x="underservedness_score_100",
        y="district",
        orientation="h",
        color="underservedness_score_100",
        color_continuous_scale="Reds",
        title="Potentially Underserved Opportunity Index",
        labels={"underservedness_score_100": "Underservedness Score", "district": "District"}
    )
    fig_under_bar.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_under_bar, use_container_width=True)

st.divider()

st.markdown("#### 5. Regional Funding Gap vs Requested Capital")
fig_gap_bar = px.bar(
    df_analytics,
    x="district",
    y=["existing_csr_funding", "new_funding_requested", "funding_gap"],
    barmode="group",
    title="Comparison: Existing Funding, Requested Capital & Net Deficit by District",
    labels={"value": "Capital (INR)", "district": "District", "variable": "Funding Metric"}
)
fig_gap_bar.update_layout(height=380, xaxis_tickangle=-35, margin=dict(l=20, r=20, t=40, b=20))
st.plotly_chart(fig_gap_bar, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# DISTRICT ANALYTICS DIRECTORY TABLE
# ---------------------------------------------------------
st.subheader("📋 District CSR Coverage & Opportunity Directory")

disp_cols = [
    "district", "overall_need_score", "number_of_projects",
    "existing_csr_funding", "new_funding_requested", "funding_gap",
    "underservedness_score_100", "gap_category"
]

df_table = df_analytics[disp_cols].sort_values(by="underservedness_score_100", ascending=False).copy()
df_table.rename(columns={
    "district": "District",
    "overall_need_score": "Development Need",
    "number_of_projects": "Existing Projects",
    "existing_csr_funding": "Existing CSR Funding (INR)",
    "new_funding_requested": "New Requested (INR)",
    "funding_gap": "Funding Deficit (INR)",
    "underservedness_score_100": "Underservedness Score",
    "gap_category": "Opportunity Priority"
}, inplace=True)

df_table["Existing CSR Funding (INR)"] = df_table["Existing CSR Funding (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_table["New Requested (INR)"] = df_table["New Requested (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_table["Funding Deficit (INR)"] = df_table["Funding Deficit (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_table["Underservedness Score"] = df_table["Underservedness Score"].apply(lambda x: f"{x:.0f}/100")

st.dataframe(df_table, use_container_width=True, hide_index=True)
