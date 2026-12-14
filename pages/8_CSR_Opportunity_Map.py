"""
CSR Opportunity Map Page for ImpactLens AI.
Displays an optional, non-blocking geographic visualization of rural development needs and project locations.

IMPORTANT SAFETY NOTICE:
- The map is strictly an OPTIONAL visual aid.
- The map does NOT determine project priority, funding, or CSR matching.
- Does NOT require live GPS location or Google Maps API key to function.
"""

import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_regional_need, load_csr_funding, load_merged_dataset
from core.need_gap_engine import compute_regional_need_gap
from core.underservedness_engine import compute_dataset_underservedness
from core.metrics_engine import compute_project_metrics
from core.csr_opportunity_map import render_csr_opportunity_map


st.title("🗺️ CSR Opportunity Map")
st.caption("Optional visual geographic representation of rural development needs, CSR capital coverage, and project opportunity tiers.")

st.info("ℹ️ **Optional Visualization Notice:** This map is a visual reporting aid. Priority scoring, CSR matching, and funding decisions operate 100% autonomously without map dependencies or Google Maps API requirements.")

# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def get_map_page_data():
    df_need = load_regional_need()
    df_fund = load_csr_funding()
    df_gap = compute_regional_need_gap(df_need, df_fund)
    df_under = compute_dataset_underservedness(df_gap)
    df_proj = compute_project_metrics(load_merged_dataset())
    return df_under, df_proj

try:
    df_regional, df_projects = get_map_page_data()
except Exception:
    st.error("Error loading map datasets. Please check data files.")
    st.stop()

# Provider Selector (Map Provider Replaceable)
st.sidebar.header("🗺️ Map Configuration")
map_provider = st.sidebar.selectbox(
    "Select Map Provider",
    options=["Plotly Carto-Positron (Offline / Default)", "OpenStreetMap / Folium (Optional)", "Google Maps JS API (Optional)"]
)

# ---------------------------------------------------------
# RENDER MAP
# ---------------------------------------------------------
fig_map = render_csr_opportunity_map(df_regional, df_projects, provider=map_provider)
st.plotly_chart(fig_map, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# OPPORTUNITY TIER BREAKDOWN DIRECTORY
# ---------------------------------------------------------
st.subheader("📋 Opportunity Classification Tier Summary")

t1, t2, t3 = st.columns(3)

with t1:
    high_tier = df_regional[df_regional["underservedness_score_100"] >= 75]
    st.markdown("#### 🔴 High-Need / Low-Coverage Areas")
    st.caption(f"{len(high_tier)} Target Districts")
    for _, r in high_tier.iterrows():
        st.write(f"• **{r['district']}** (Score: `{r['underservedness_score_100']:.0f}/100`) — Existing CSR: ₹{r['existing_csr_funding']:,.0f}")

with t2:
    med_tier = df_regional[(df_regional["underservedness_score_100"] >= 50) & (df_regional["underservedness_score_100"] < 75)]
    st.markdown("#### 🟠 Medium Opportunity Areas")
    st.caption(f"{len(med_tier)} Target Districts")
    for _, r in med_tier.iterrows():
        st.write(f"• **{r['district']}** (Score: `{r['underservedness_score_100']:.0f}/100`) — Existing CSR: ₹{r['existing_csr_funding']:,.0f}")

with t3:
    well_tier = df_regional[df_regional["underservedness_score_100"] < 50]
    st.markdown("#### 🟢 Well-Served Areas")
    st.caption(f"{len(well_tier)} Target Districts")
    for _, r in well_tier.iterrows():
        st.write(f"• **{r['district']}** (Score: `{r['underservedness_score_100']:.0f}/100`) — Existing CSR: ₹{r['existing_csr_funding']:,.0f}")
