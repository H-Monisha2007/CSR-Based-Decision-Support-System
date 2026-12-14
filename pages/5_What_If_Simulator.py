"""
Phase 8: What-If Scenario Simulator Page for ImpactLens AI.
Allows users to run parallel OR-Tools optimization solvers to compare two portfolio scenarios (Scenario A vs. Scenario B).
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset
from core.metrics_engine import compute_project_metrics
from core.priority_engine import DEFAULT_PRIORITIES, ALL_SECTORS, normalize_weights
from core.scenario_engine import compare_scenarios


st.title("🧪 What-If Scenario Simulator")
st.caption("Compare two funding scenarios side-by-side using real Google OR-Tools portfolio optimization solvers.")

# ---------------------------------------------------------
# FETCH BASE DATA & SESSION PRIORITIES
# ---------------------------------------------------------
@st.cache_data
def get_base_data():
    return compute_project_metrics(load_merged_dataset())

df_projects = get_base_data()

if "normalized_priorities" not in st.session_state:
    norm_w, is_val = normalize_weights(DEFAULT_PRIORITIES)
    st.session_state["raw_priorities"] = DEFAULT_PRIORITIES.copy()
    st.session_state["normalized_priorities"] = norm_w
    st.session_state["preferred_sectors"] = ALL_SECTORS.copy()

norm_priorities = st.session_state["normalized_priorities"]
pref_sectors = st.session_state["preferred_sectors"]

# ---------------------------------------------------------
# WOW DEMO PRESET BUTTON
# ---------------------------------------------------------
st.markdown("### 🚀 Ready-to-Demo Scenario Presets")
col_preset, col_reset = st.columns([2.5, 1.0])

with col_preset:
    if st.button("🔥 Quick Demo: Budget Reduced by 50% (₹1 Crore vs ₹50 Lakhs)", use_container_width=True):
        st.session_state["scen_a_budget"] = 10000000
        st.session_state["scen_b_budget"] = 5000000
        st.session_state["scen_b_hn"] = 0
        st.session_state["scen_b_rural"] = 0
        st.rerun()

# ---------------------------------------------------------
# SCENARIO CONFIGURATION CONTROLS
# ---------------------------------------------------------
col_scen_a, col_scen_b = st.columns(2)

with col_scen_a:
    st.subheader("🅰️ Scenario A (Baseline)")
    budget_a = st.number_input(
        "Scenario A Total Budget (INR)",
        min_value=500000, max_value=200000000,
        value=st.session_state.get("scen_a_budget", 10000000),
        step=500000, key="input_budget_a"
    )
    st.caption("Uses current priority weights and default baseline filters.")

with col_scen_b:
    st.subheader("🅱️ Scenario B (Modified)")
    budget_b = st.number_input(
        "Scenario B Total Budget (INR)",
        min_value=500000, max_value=200000000,
        value=st.session_state.get("scen_b_budget", 5000000),
        step=500000, key="input_budget_b"
    )
    
    with st.expander("⚙️ Customize Scenario B Strategic Constraints"):
        hn_b = st.slider("Min High-Need Allocation % (B)", 0, 100, st.session_state.get("scen_b_hn", 0), key="slider_hn_b")
        rural_b = st.slider("Min Rural Allocation % (B)", 0, 100, st.session_state.get("scen_b_rural", 0), key="slider_rural_b")
        ev_b = st.selectbox("Min Evidence Quality Filter (B)", ["All", "Medium & Above", "High Only"], key="select_ev_b")

params_a = {
    "total_budget": budget_a,
    "normalized_weights": norm_priorities,
    "preferred_sectors": pref_sectors,
    "min_high_need_pct": 0,
    "min_rural_pct": 0,
    "min_evidence_quality": "All"
}

params_b = {
    "total_budget": budget_b,
    "normalized_weights": norm_priorities,
    "preferred_sectors": pref_sectors,
    "min_high_need_pct": hn_b if "hn_b" in locals() else 0,
    "min_rural_pct": rural_b if "rural_b" in locals() else 0,
    "min_evidence_quality": ev_b if "ev_b" in locals() else "All"
}

st.divider()

# ---------------------------------------------------------
# EXECUTE PARALLEL SCENARIOS
# ---------------------------------------------------------
with st.spinner("Running Google OR-Tools optimization solvers for both scenarios..."):
    sim_result = compare_scenarios(df_projects, params_a, params_b)

if sim_result["status"] == "INFEASIBLE":
    st.error("❌ **Infeasible Optimization formulation in one or both scenarios.**")
    st.write(sim_result["message"])
    st.stop()

res_a = sim_result["res_a"]
res_b = sim_result["res_b"]
deltas = sim_result["deltas"]
comp = sim_result["comparison"]
sum_a = res_a["summary"]
sum_b = res_b["summary"]

# ---------------------------------------------------------
# SIDE-BY-SIDE KPI CARDS WITH DELTAS
# ---------------------------------------------------------
st.subheader("📊 Side-by-Side Portfolio Comparison")

k_col1, k_col2, k_col3, k_col4, k_col5 = st.columns(5)

k_col1.metric("Available Budget", f"₹{sum_a['total_budget']:,.0f}", delta=f"₹{deltas['budget_delta']:,.0f}", delta_color="normal")
k_col2.metric("Allocated Budget", f"₹{sum_a['allocated_budget']:,.0f}", delta=f"₹{deltas['allocated_delta']:,.0f}", delta_color="normal")
k_col3.metric("Projects Selected", f"{sum_a['projects_selected']}", delta=f"{deltas['projects_delta']}", delta_color="normal")
k_col4.metric("Target Beneficiaries", f"{sum_a['expected_beneficiaries']:,}", delta=f"{deltas['beneficiaries_delta']:,}", delta_color="normal")
k_col5.metric("Districts Covered", f"{sum_a['districts_covered']}", delta=f"{deltas['districts_delta']}", delta_color="normal")

st.divider()

# ---------------------------------------------------------
# NARRATIVE EXPLANATION: WHAT CHANGED?
# ---------------------------------------------------------
st.subheader("📝 What Changed? Executive Rationale")
st.info(f"💡 **Calculated Scenario Rationale:**\n\n{sim_result['narrative']}")

st.divider()

# ---------------------------------------------------------
# VISUAL COMPARISON CHARTS
# ---------------------------------------------------------
st.subheader("📈 Visual Comparative Analytics")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### Budget & Beneficiary Comparison")
    df_comp_kpi = pd.DataFrame([
        {"Scenario": "Scenario A", "Allocated Budget (₹ Lakhs)": sum_a["allocated_budget"]/100000, "Beneficiaries (Thousands)": sum_a["expected_beneficiaries"]/1000},
        {"Scenario": "Scenario B", "Allocated Budget (₹ Lakhs)": sum_b["allocated_budget"]/100000, "Beneficiaries (Thousands)": sum_b["expected_beneficiaries"]/1000}
    ])
    fig_kpi = px.bar(
        df_comp_kpi, x="Scenario", y=["Allocated Budget (₹ Lakhs)", "Beneficiaries (Thousands)"],
        barmode="group", title="Allocated Budget vs Beneficiary Reach"
    )
    fig_kpi.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_kpi, use_container_width=True)

with chart_col2:
    st.markdown("#### Sector Budget Distribution (A vs B)")
    df_sec_a = res_a["selected_df"].groupby("sector")["requested_budget"].sum().reset_index()
    df_sec_a["Scenario"] = "Scenario A"
    df_sec_b = res_b["selected_df"].groupby("sector")["requested_budget"].sum().reset_index()
    df_sec_b["Scenario"] = "Scenario B"
    
    df_sec_both = pd.concat([df_sec_a, df_sec_b])
    df_sec_both["Requested Budget (INR)"] = df_sec_both["requested_budget"]

    fig_sec = px.bar(
        df_sec_both, x="sector", y="Requested Budget (INR)", color="Scenario",
        barmode="group", title="Sector Allocation Comparison"
    )
    fig_sec.update_layout(height=340, xaxis_tickangle=-30, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_sec, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# PROJECT COMPOSITION DELTA TABLES
# ---------------------------------------------------------
st.subheader("🔄 Project Selection Composition Deltas")

tab_added, tab_removed, tab_common = st.tabs([
    f"➕ Projects Added in Scenario B ({comp['added_count']})",
    f"➖ Projects Dropped in Scenario B ({comp['removed_count']})",
    f"🤝 Retained in Both Scenarios ({comp['common_count']})"
])

display_cols = ["project_id", "project_name", "ngo_name", "sector", "district", "requested_budget", "expected_beneficiaries"]

with tab_added:
    if comp["added_count"] == 0:
        st.write("No new projects were added in Scenario B.")
    else:
        df_show_add = comp["added_df"][display_cols].copy()
        df_show_add["requested_budget"] = df_show_add["requested_budget"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(df_show_add, use_container_width=True, hide_index=True)

with tab_removed:
    if comp["removed_count"] == 0:
        st.write("No projects were dropped in Scenario B.")
    else:
        df_show_rem = comp["removed_df"][display_cols].copy()
        df_show_rem["requested_budget"] = df_show_rem["requested_budget"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(df_show_rem, use_container_width=True, hide_index=True)

with tab_common:
    if comp["common_count"] == 0:
        st.write("No projects are common to both scenarios.")
    else:
        df_show_com = comp["common_df"][display_cols].copy()
        df_show_com["requested_budget"] = df_show_com["requested_budget"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(df_show_com, use_container_width=True, hide_index=True)
