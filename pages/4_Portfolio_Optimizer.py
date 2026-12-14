"""
Phase 6: CSR Portfolio Optimizer Page.
Solves 0-1 Knapsack MILP optimization using Google OR-Tools based on user budget, priorities, and constraints.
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
from core.optimizer import run_portfolio_optimization
from core.explainability_engine import (
    explain_selected_project,
    explain_unselected_project,
    generate_portfolio_explanation
)


st.title("⚡ CSR Portfolio Optimizer")
st.caption("Do NOT ask 'Which project is best?' Find the best balanced portfolio of projects within your available budget.")

st.info("ℹ️ **Human-in-the-Loop Notice:** The results below represent the **Recommended Portfolio Based on Selected Priorities and Constraints**. Final funding decisions always remain with human decision-makers.")

# ---------------------------------------------------------
# FETCH PRIORITIES & DATA
# ---------------------------------------------------------
@st.cache_data
def get_base_data():
    return compute_project_metrics(load_merged_dataset())

df_projects = get_base_data()

# Ensure Priority settings exist in session state
if "normalized_priorities" not in st.session_state or "priorities_valid" not in st.session_state:
    norm_w, is_val = normalize_weights(DEFAULT_PRIORITIES)
    st.session_state["normalized_priorities"] = norm_w
    st.session_state["priorities_valid"] = is_val
    st.session_state["preferred_sectors"] = ALL_SECTORS.copy()

norm_priorities = st.session_state.get("normalized_priorities", normalize_weights(DEFAULT_PRIORITIES)[0])
pref_sectors = st.session_state.get("preferred_sectors", ALL_SECTORS.copy())

# ---------------------------------------------------------
# SIDEBAR CONTROL PANEL: BUDGET & CONSTRAINTS
# ---------------------------------------------------------
st.sidebar.header("🎯 Optimization Parameters")

# 1. Total CSR Budget Input
total_budget_input = st.sidebar.number_input(
    "Total Available CSR Budget (INR)",
    min_value=500000,
    max_value=200000000,
    value=10000000, # Default ₹1 Crore
    step=500000,
    format="%d",
    help="Enter total budget available for allocation across projects."
)

st.sidebar.subheader("🔒 Strategic Constraints")

# 2. Minimum High-Need Allocation %
min_hn_pct = st.sidebar.slider(
    "Min Allocation to High-Need Regions (%)",
    min_value=0, max_value=100, value=0, step=5,
    help="Minimum % of budget directed to districts with Overall Need Score >= 70."
)

# 3. Minimum Rural Allocation %
min_rural_pct = st.sidebar.slider(
    "Min Allocation to Rural/Semi-Urban (%)",
    min_value=0, max_value=100, value=0, step=5,
    help="Minimum % of budget directed to Rural or Semi-Urban projects."
)

# 4. Maximum Sector Concentration %
max_sector_pct = st.sidebar.slider(
    "Max Single Sector Concentration Cap (%)",
    min_value=20, max_value=100, value=100, step=5,
    help="Maximum % of total budget allowed to be absorbed by any single sector."
)

# 5. Maximum District Concentration %
max_district_pct = st.sidebar.slider(
    "Max Single District Concentration Cap (%)",
    min_value=20, max_value=100, value=100, step=5,
    help="Maximum % of total budget allowed to be absorbed by any single district."
)

# 6. Minimum Evidence Quality Filter
min_evidence_qual = st.sidebar.selectbox(
    "Minimum Evidence Quality Required",
    options=["All", "Medium & Above", "High Only"],
    help="Projects below this evidence threshold will be excluded from selection."
)

st.sidebar.divider()

# Priority Summary Box in Sidebar
st.sidebar.caption("Current Priority Weights (from Page 3):")
top_3_p = sorted(norm_priorities.items(), key=lambda x: x[1], reverse=True)[:3]
st.sidebar.caption(" • " + "\n • ".join([f"{k.replace('_', ' ').title()}: {v*100:.1f}%" for k, v in top_3_p]))

# ---------------------------------------------------------
# RUN OPTIMIZATION SOLVER
# ---------------------------------------------------------
with st.spinner("Formulating Mixed-Integer Linear Program and solving with Google OR-Tools..."):
    opt_result = run_portfolio_optimization(
        df_projects=df_projects,
        total_budget=total_budget_input,
        normalized_weights=norm_priorities,
        preferred_sectors=pref_sectors,
        min_high_need_pct=min_hn_pct,
        min_rural_pct=min_rural_pct,
        max_sector_pct=max_sector_pct,
        max_district_pct=max_district_pct,
        min_evidence_quality=min_evidence_qual
    )

# ---------------------------------------------------------
# HANDLE INFEASIBLE CASES SAFELY
# ---------------------------------------------------------
if opt_result["status"] == "INFEASIBLE":
    st.error("❌ **No feasible portfolio exists under the current constraints.**")
    
    st.markdown("### 🔍 Infeasibility Diagnosis & Likely Reasons:")
    for reason in opt_result.get("reasons", []):
        st.write(f"- ⚠️ {reason}")

    st.markdown("### 💡 Recommended Next Steps to Find a Feasible Solution:")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("💰 **Increase Budget**\nTry increasing your available CSR budget in the sidebar.")
    with c2:
        st.info("🔓 **Relax Concentration Caps**\nReduce minimum rural/high-need % constraints or raise max sector caps.")
    with c3:
        st.info("📜 **Relax Evidence Filter**\nSet Evidence Quality threshold to 'All' or 'Medium & Above'.")

    st.stop()

# ---------------------------------------------------------
# DISPLAY OPTIMAL RESULTS
# ---------------------------------------------------------
summary = opt_result["summary"]
selected_df = opt_result["selected_df"]
checks = opt_result["constraints_check"]

st.success(f"✅ **{opt_result['message']}**")

# KPI Summary Top Cards
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Available Budget", f"₹{summary['total_budget']:,.0f}")
k2.metric("Allocated Budget", f"₹{summary['allocated_budget']:,.0f}")
k3.metric("Remaining Budget", f"₹{summary['remaining_budget']:,.0f}")
k4.metric("Projects Selected", f"{summary['projects_selected']}")
k5.metric("Target Beneficiaries", f"{summary['expected_beneficiaries']:,}")
k6.metric("Districts Covered", f"{summary['districts_covered']}")

st.divider()

# ---------------------------------------------------------
# CONSTRAINT STATUS SUMMARY TABLE
# ---------------------------------------------------------
st.subheader("🛡️ Strategic Constraint Verification Summary")

c_rows = []
for c_name, c_info in checks.items():
    status_icon = "✅ PASS" if c_info["status"] == "PASS" else "❌ FAIL"
    c_rows.append({
        "Constraint Name": c_name,
        "Status": status_icon,
        "Actual Value / Limit": c_info["detail"]
    })

df_checks = pd.DataFrame(c_rows)
st.dataframe(df_checks, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------
# CHARTS SECTION
# ---------------------------------------------------------
st.subheader("📊 Portfolio Breakdown & Distribution Charts")

col_chart1, col_chart2, col_chart3 = st.columns(3)

with col_chart1:
    st.markdown("#### Budget Allocation by Project")
    fig_proj = px.pie(
        selected_df,
        values="requested_budget",
        names="project_name",
        hole=0.3,
        title="Project Budget Share"
    )
    fig_proj.update_traces(textinfo="percent+label", showlegend=False)
    fig_proj.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_proj, use_container_width=True)

with col_chart2:
    st.markdown("#### Sector Distribution")
    df_sec_grp = selected_df.groupby("sector")["requested_budget"].sum().reset_index()
    fig_sec = px.bar(
        df_sec_grp,
        x="sector",
        y="requested_budget",
        color="sector",
        labels={"requested_budget": "Allocated Budget (INR)", "sector": "Sector"},
        title="Budget by Sector"
    )
    fig_sec.update_layout(height=320, showlegend=False, xaxis_tickangle=-30, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_sec, use_container_width=True)

with col_chart3:
    st.markdown("#### District Distribution")
    df_dist_grp = selected_df.groupby("district")["requested_budget"].sum().reset_index()
    fig_dist = px.bar(
        df_dist_grp,
        x="district",
        y="requested_budget",
        color="district",
        labels={"requested_budget": "Allocated Budget (INR)", "district": "District"},
        title="Budget by District"
    )
    fig_dist.update_layout(height=320, showlegend=False, xaxis_tickangle=-30, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_dist, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# RECOMMENDED PORTFOLIO TABLE
# ---------------------------------------------------------
st.subheader("📋 Selected Projects Directory")

table_cols = [
    "project_id", "project_name", "ngo_name", "sector", "district",
    "region_type", "requested_budget", "expected_beneficiaries",
    "evidence_quality", "execution_risk", "composite_score"
]

df_rec = selected_df[table_cols].copy()
df_rec.rename(columns={
    "project_id": "ID",
    "project_name": "Project Name",
    "ngo_name": "Implementing NGO",
    "sector": "Sector",
    "district": "District",
    "region_type": "Region",
    "requested_budget": "Allocated Budget (INR)",
    "expected_beneficiaries": "Beneficiaries",
    "evidence_quality": "Evidence",
    "execution_risk": "Risk",
    "composite_score": "Match Score"
}, inplace=True)

df_rec["Allocated Budget (INR)"] = df_rec["Allocated Budget (INR)"].apply(lambda x: f"₹{x:,.0f}")
df_rec["Beneficiaries"] = df_rec["Beneficiaries"].apply(lambda x: f"{x:,}")
df_rec["Match Score"] = df_rec["Match Score"].apply(lambda x: f"{x:.3f}")

st.dataframe(df_rec, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------
# HUMAN-IN-THE-LOOP CSR COMMITTEE DECISION AUTHORITY
# ---------------------------------------------------------
st.subheader("👤 Human CSR Committee Decision & Approval Panel")
st.caption("AI assists optimization; final funding authorization remains strictly human-controlled.")

if "approved_projects" not in st.session_state:
    st.session_state["approved_projects"] = list(selected_df["project_id"])

dec_col1, dec_col2 = st.columns([1.5, 1])

with dec_col1:
    st.markdown("#### Review & Authorize AI Recommendation")
    for idx, row in selected_df.iterrows():
        pid = row["project_id"]
        is_approved = pid in st.session_state["approved_projects"]
        c_check, c_txt = st.columns([0.2, 0.8])
        val = c_check.checkbox("Approve", value=is_approved, key=f"app_{pid}")
        if val and pid not in st.session_state["approved_projects"]:
            st.session_state["approved_projects"].append(pid)
        elif not val and pid in st.session_state["approved_projects"]:
            st.session_state["approved_projects"].remove(pid)
        c_txt.markdown(f"**{pid}**: {row['project_name']} (₹{row['requested_budget']:,.0f}) — *{row['verification_status']}*")

with dec_col2:
    st.markdown("#### Authorization Summary")
    approved_count = len(st.session_state["approved_projects"])
    approved_df = selected_df[selected_df["project_id"].isin(st.session_state["approved_projects"])]
    approved_budget = approved_df["requested_budget"].sum()
    
    st.metric("Approved Projects", f"{approved_count} / {len(selected_df)}")
    st.metric("Total Authorized Allocation", f"₹{approved_budget:,.0f}")
    
    if st.button("💾 Finalize CSR Committee Allocation Decision", type="primary"):
        st.success(f"Successfully authorized funding allocation of ₹{approved_budget:,.0f} for {approved_count} projects!")

st.divider()

# ---------------------------------------------------------
# EXPLAINABILITY ENGINE PANELS
# ---------------------------------------------------------
st.subheader("💡 Decision Explainability & Auditability")

# Portfolio-Level Summary Explanation
portfolio_summary_text = generate_portfolio_explanation(summary, selected_df, len(df_projects))
st.info(f"### 📌 Portfolio Rationale Summary\n{portfolio_summary_text}")

exp_col1, exp_col2 = st.columns(2)

with exp_col1:
    st.markdown("#### ✅ Selection Rationale (Why Selected?)")
    st.caption("Factual, metric-derived evidence for each selected project:")
    
    for idx, row in selected_df.iterrows():
        reasons = explain_selected_project(row, norm_priorities, pref_sectors)
        with st.expander(f"🟢 {row['project_id']} — {row['project_name']}"):
            st.markdown(f"**Budget:** ₹{row['requested_budget']:,.0f} | **District:** {row['district']} | **Sector:** {row['sector']}")
            st.markdown("**Calculated Selection Drivers:**")
            for r in reasons:
                st.write(f"- {r}")

with exp_col2:
    st.markdown("#### ⚪ Non-Selection Context (Why Excluded?)")
    st.caption("Objective trade-off factors for candidate projects not in portfolio:")
    
    unselected_df = df_projects[~df_projects["project_id"].isin(selected_df["project_id"])].head(10)
    
    for idx, row in unselected_df.iterrows():
        reasons = explain_unselected_project(row, summary, norm_priorities, pref_sectors)
        with st.expander(f"⚪ {row['project_id']} — {row['project_name']}"):
            st.markdown(f"**Requested Budget:** ₹{row['requested_budget']:,.0f} | **District:** {row['district']} | **Sector:** {row['sector']}")
            st.markdown("**Neutral Non-Selection Drivers:**")
            for r in reasons:
                st.write(f"- {r}")

