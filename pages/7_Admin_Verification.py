"""
Admin Verification & Audit Queue for ImpactLens AI.
Provides field audit management, verification checklist, completeness percentage, and 5-stage workflow transitions.
"""

import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_projects
from core.ai_features import ai_identify_missing_information


# ---------------------------------------------------------
# PREMIUM STYLING
# ---------------------------------------------------------
from core.global_styles import inject_global_css

inject_global_css()

st.title("🛡️ Admin Community Need Verification")
st.caption("Review community-submitted rural needs, evaluate evidence completeness, add audit notes, and update verification status.")

st.warning("⚠️ **Verification Disclaimer:** The 'Verification Completeness Percentage' represents the completeness of submitted baseline evidence and documentation. It does not replace independent on-ground field audits.")

# ---------------------------------------------------------
# DATA LOADING WITH LOADING STATE
# ---------------------------------------------------------
with st.spinner("Loading community need submissions from database..."):
    try:
        df_p = load_projects()
    except Exception:
        st.error("❌ **Error Loading Projects:** Unable to load submission database.")
        st.info("💡 **Recovery Suggestion:** Verify data files exist.")
        st.stop()

# EMPTY STATE
if df_p.empty:
    st.info("📭 **No Community Needs Submitted Yet**\n\nThe verification queue is empty. Community members can submit rural development needs through the **Community Needs** page.")
    st.stop()

# SESSION STATE for verification tracking
if "verif_state" not in st.session_state:
    st.session_state["verif_state"] = {row["project_id"]: row.get("verification_status", "UNVERIFIED") for idx, row in df_p.iterrows()}
if "audit_notes" not in st.session_state:
    st.session_state["audit_notes"] = {}

WORKFLOW_STAGES = ["UNVERIFIED", "PARTIALLY VERIFIED", "VERIFIED", "NEEDS MORE INFORMATION", "REJECTED"]

BADGE_MAP = {
    "UNVERIFIED": "badge-unverified",
    "PARTIALLY VERIFIED": "badge-partial",
    "VERIFIED": "badge-verified",
    "NEEDS MORE INFORMATION": "badge-needsinfo",
    "REJECTED": "badge-rejected"
}

# ---------------------------------------------------------
# METRICS SUMMARY WITH STATUS BADGES
# ---------------------------------------------------------
unverif_cnt = sum(1 for s in st.session_state["verif_state"].values() if s == "UNVERIFIED")
part_cnt = sum(1 for s in st.session_state["verif_state"].values() if s == "PARTIALLY VERIFIED")
verif_cnt = sum(1 for s in st.session_state["verif_state"].values() if s in ["VERIFIED", "Field Verified", "Audit Approved"])
needs_info_cnt = sum(1 for s in st.session_state["verif_state"].values() if s == "NEEDS MORE INFORMATION")
rejected_cnt = sum(1 for s in st.session_state["verif_state"].values() if s == "REJECTED")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("🔴 Unverified", unverif_cnt)
m2.metric("🟡 Partially Verified", part_cnt)
m3.metric("🟢 Verified (CSR Ready)", verif_cnt)
m4.metric("🔵 Needs More Info", needs_info_cnt)
m5.metric("⚪ Rejected", rejected_cnt)

st.divider()

# FILTER SIDEBAR
st.sidebar.header("🔍 Verification Filters")
status_filter = st.sidebar.selectbox("Filter by Status", ["All"] + WORKFLOW_STAGES)
district_filter = st.sidebar.selectbox("Filter by District", ["All"] + sorted(df_p["district"].unique().tolist()))

# ---------------------------------------------------------
# AUDIT QUEUE
# ---------------------------------------------------------
st.subheader("📋 Community Need Audit Queue")

for idx, row in df_p.iterrows():
    pid = row["project_id"]
    curr_status = st.session_state["verif_state"].get(pid, "UNVERIFIED")
    
    # Normalize legacy statuses
    if curr_status in ["Community Submitted"]:
        curr_status = "UNVERIFIED"
    elif curr_status in ["Audit Approved", "Field Verified"]:
        curr_status = "VERIFIED"

    # Apply filters
    if status_filter != "All" and curr_status != status_filter:
        continue
    if district_filter != "All" and row["district"] != district_filter:
        continue

    badge_class = BADGE_MAP.get(curr_status, "badge-unverified")

    with st.expander(f"📌 {pid} — {row['project_name']} ({row['district']}) | {curr_status}"):
        col_info, col_check, col_act = st.columns([1.2, 1.1, 1.0])

        with col_info:
            st.markdown("#### 📋 Need & Location Details")
            st.html(f'<span class="status-badge {badge_class}">{curr_status}</span>')
            st.markdown(f"**Submitter / NGO:** {row['ngo_name']}")
            st.markdown(f"**Location:** {row['block_village']}, {row['district']} (*{row['region_type']}*)")
            st.markdown(f"**Budget:** ₹{row['requested_budget']:,.0f} | **Beneficiaries:** {row['expected_beneficiaries']:,}")
            st.markdown(f"**Category:** {row['sector']} | **Evidence Quality:** {row['evidence_quality']}")
            st.info(f"**Problem Description:** {row['project_description']}")

            # AI Missing Info Audit (Feature 6)
            missing_items = ai_identify_missing_information(row.to_dict())
            st.markdown("**🤖 AI Evidence Gap Analysis:**")
            for mi in missing_items:
                st.write(mi)

        with col_check:
            st.markdown("#### 📝 Verification Evidence Checklist")
            chk_loc = st.checkbox("✓ Location provided (Block/Village)", value=True, key=f"chk_loc_{pid}")
            chk_ben = st.checkbox("✓ Beneficiary estimate provided", value=True, key=f"chk_ben_{pid}")
            chk_ev = st.checkbox("✓ Problem evidence uploaded", value=row["evidence_quality"] in ["High", "Medium"], key=f"chk_ev_{pid}")
            chk_fund = st.checkbox("✓ Funding estimate provided", value=True, key=f"chk_fund_{pid}")
            chk_gov = st.checkbox("✓ Government/NGO support info", value=row["ngo_experience_years"] > 2, key=f"chk_gov_{pid}")
            chk_quote = st.checkbox("✓ Supporting quotation provided", value=row["evidence_quality"] == "High", key=f"chk_quote_{pid}")

            total_items = 6
            passed_items = sum([chk_loc, chk_ben, chk_ev, chk_fund, chk_gov, chk_quote])
            completeness_pct = int((passed_items / total_items) * 100)

            color_class = "completeness-high" if completeness_pct >= 80 else ("completeness-med" if completeness_pct >= 50 else "completeness-low")
            st.html(f'<strong>Verification Completeness:</strong> <span class="{color_class}">{completeness_pct}%</span>')
            st.progress(completeness_pct / 100.0)

        with col_act:
            st.markdown("#### ⚙️ Admin Actions & Status")
            
            status_index = WORKFLOW_STAGES.index(curr_status) if curr_status in WORKFLOW_STAGES else 0
            new_stage = st.selectbox(
                "Update Verification Status:",
                options=WORKFLOW_STAGES,
                index=status_index,
                key=f"stage_sel_{pid}"
            )
            st.session_state["verif_state"][pid] = new_stage

            notes = st.text_area("Audit Notes / Remarks", value=st.session_state["audit_notes"].get(pid, ""), placeholder="Enter field verification remarks...", key=f"note_{pid}")
            st.session_state["audit_notes"][pid] = notes

            if st.button("💾 Save Verification Status", key=f"btn_save_{pid}"):
                st.success(f"✅ Updated `{pid}` → **{new_stage}** (Completeness: {completeness_pct}%)")
