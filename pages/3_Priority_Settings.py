"""
Phase 5: Priority & Weight Settings Page for ImpactLens AI.
Allows organizational leaders to explicitly define strategic priority weights and preferred sectors.
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.priority_engine import DEFAULT_PRIORITIES, ALL_SECTORS, normalize_weights


st.title("⚙️ Organizational Priority & Weight Settings")
st.caption("Explicitly define corporate CSR preferences. The AI will optimize portfolios strictly based on these user-defined weights.")

st.info("💡 **Core Transparency Principle:** Recommendations reflect the priorities selected by the organization. The AI does NOT secretly choose or bias objective weights.")

# ---------------------------------------------------------
# INITIALIZE SESSION STATE FOR PRIORITIES
# ---------------------------------------------------------
if "raw_priorities" not in st.session_state:
    st.session_state["raw_priorities"] = DEFAULT_PRIORITIES.copy()

if "preferred_sectors" not in st.session_state:
    st.session_state["preferred_sectors"] = ALL_SECTORS.copy()

# ---------------------------------------------------------
# UI INPUTS: SLIDERS & SECTORS
# ---------------------------------------------------------
col_sliders, col_visual = st.columns([1.2, 1.0])

with col_sliders:
    st.subheader("🎯 Configure Weight Sliders (0 – 100)")
    st.caption("Adjust sliders to reflect your CSR committee's strategic focus:")

    raw_p = {}
    
    raw_p["need_severity"] = st.slider(
        "1. Need Severity Weight (Initial Default: 25%)",
        min_value=0, max_value=100,
        value=st.session_state["raw_priorities"].get("need_severity", 25),
        help="Prioritize community needs with severe socio-economic deficits."
    )

    raw_p["beneficiary_impact"] = st.slider(
        "2. Beneficiary Impact Weight (Initial Default: 25%)",
        min_value=0, max_value=100,
        value=st.session_state["raw_priorities"].get("beneficiary_impact", 25),
        help="Prioritize initiatives serving a high volume of direct community members."
    )

    raw_p["underservedness"] = st.slider(
        "3. Underservedness Weight (Initial Default: 20%)",
        min_value=0, max_value=100,
        value=st.session_state["raw_priorities"].get("underservedness", 20),
        help="Prioritize rural communities with minimal existing CSR capital or project coverage."
    )

    raw_p["csr_alignment"] = st.slider(
        "4. CSR Alignment Weight (Initial Default: 15%)",
        min_value=0, max_value=100,
        value=st.session_state["raw_priorities"].get("csr_alignment", 15),
        help="Prioritize cost-efficiency and alignment with organizational CSR strategy."
    )

    raw_p["feasibility"] = st.slider(
        "5. Feasibility & Safety Weight (Initial Default: 15%)",
        min_value=0, max_value=100,
        value=st.session_state["raw_priorities"].get("feasibility", 15),
        help="Prioritize low-execution-risk projects and proven partner track records."
    )

    st.markdown("### 🏷️ Preferred Sectors")
    selected_sectors = st.multiselect(
        "Select target sectors eligible for priority allocation:",
        options=ALL_SECTORS,
        default=st.session_state["preferred_sectors"]
    )

# Save inputs to Session State
st.session_state["raw_priorities"] = raw_p
st.session_state["preferred_sectors"] = selected_sectors

# Compute normalized weights
norm_weights, is_valid = normalize_weights(raw_p)
st.session_state["normalized_priorities"] = norm_weights
st.session_state["priorities_valid"] = is_valid

# ---------------------------------------------------------
# VISUALIZATION & PREVIEW
# ---------------------------------------------------------
with col_visual:
    st.subheader("📊 Normalized Weight Allocation Preview")
    
    if not is_valid:
        st.error("⚠️ **All priority sliders are set to 0.**")
        st.warning("Please assign a value greater than 0 to at least one priority slider to enable portfolio optimization.")
    else:
        st.success("✅ **Priority configuration is valid.**")
        
        # Donut Chart of Normalized Weights
        labels = [k.replace("_", " ").title() for k in norm_weights.keys()]
        values = [v * 100 for v in norm_weights.values()]
        
        fig = px.pie(
            names=labels,
            values=values,
            hole=0.4,
            title="Strategic Focus Distribution (%)",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig.update_traces(textinfo="percent+label", textposition="outside")
        fig.update_layout(height=380, showlegend=False, margin=dict(l=20, r=20, t=40, b=40))
        st.plotly_chart(fig, use_container_width=True)

        # Normalized Table
        st.markdown("#### Weight Breakdown Table")
        df_norm = pd.DataFrame([
            {"Priority Dimension": k.replace("_", " ").title(), "Raw Slider (0-100)": raw_p[k], "Normalized Weight": f"{v*100:.1f}%"}
            for k, v in norm_weights.items()
        ])
        st.dataframe(df_norm, use_container_width=True, hide_index=True)

st.divider()

# Quick Reset Button
if st.button("🔄 Reset Priorities to Equal Weights (50/100)"):
    st.session_state["raw_priorities"] = DEFAULT_PRIORITIES.copy()
    st.session_state["preferred_sectors"] = ALL_SECTORS.copy()
    st.rerun()
