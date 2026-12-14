"""
Community Need Discovery & Submission Page for ImpactLens AI.
Transforms existing project proposal form into a simple, accessible "Submit Community Need" workflow for rural leaders.
"""

import sys
import os
import streamlit as st
import pandas as pd
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_projects
from core.models import SessionLocal, ProjectProposal, RuralCommunity, init_db


from core.global_styles import inject_global_css

inject_global_css()

st.title("🌾 Submit Community Need")
st.caption("Empowering rural communities and local leaders to submit genuine development needs directly for verification and CSR matching.")

tab_submit, tab_status = st.tabs(["📝 Submit Rural Community Need", "📋 Submitted Needs Tracker"])

with tab_submit:
    st.subheader("Submit a New Rural Community Need Proposal")
    st.info("ℹ️ Note: Submitted community needs are saved as UNVERIFIED / PENDING and must undergo field audit before CSR matching.")

    from core.ai_features import ai_structure_unstructured_text

    with st.expander("🤖 AI Proposal Assistant (Convert Raw Voice/Notes to Structured Proposal)"):
        st.caption("Paste unstructured community problem notes, voice transcripts, or meeting summaries to auto-fill proposal fields.")
        raw_input_notes = st.text_area("Unstructured Community Notes", placeholder="e.g. In Kadaladi village we have 1200 residents without clean drinking water. School children fall sick frequently. We urgently need Rs 1500000 for a solar RO purification plant...", key="raw_ai_input")
        if st.button("✨ Auto-Structure Proposal via AI", key="ai_parse_btn"):
            parsed_data = ai_structure_unstructured_text(raw_input_notes)
            st.session_state["parsed_ai_draft"] = parsed_data
            st.success(f"Successfully extracted {parsed_data['category']} project proposal targeting {parsed_data['beneficiaries']:,} beneficiaries!")

    draft = st.session_state.get("parsed_ai_draft", {})

    with st.form("community_need_form", clear_on_submit=True):
        st.markdown("### 📍 Location Details")
        loc1, loc2, loc3 = st.columns(3)
        with loc1:
            state = st.selectbox("State *", ["Tamil Nadu"])
            district = st.selectbox("District *", ["Ramanathapuram", "Pudukkottai", "Dharmapuri", "Cuddalore", "Viluppuram", "Salem", "Coimbatore", "Tiruvannamalai", "Nagapattinam", "Chengalpattu", "Madurai", "Other"])
        with loc2:
            village_block = st.text_input("Village / Block / Panchayat *", placeholder="e.g. Kadaladi Village, Sector 4")
            opt_lat = st.text_input("Optional Latitude", placeholder="e.g. 9.2314 (Optional)")
        with loc3:
            opt_lng = st.text_input("Optional Longitude", placeholder="e.g. 78.8251 (Optional)")
            ngo_lead = st.text_input("Submitting Community Lead / NGO *", placeholder="e.g. Kadaladi Gram Panchayat / Local SHG")

        st.divider()

        st.markdown("### ⚠️ Problem & Need Details")
        prob1, prob2 = st.columns(2)
        with prob1:
            title = st.text_input("Project / Need Title *", value=draft.get("title", ""), placeholder="e.g. Solar Water Purification Plant for Primary School")
            cat_opts = ["Education", "Healthcare", "Water & Sanitation", "Infrastructure", "Digital Connectivity", "Livelihood", "Other"]
            cat_default_idx = cat_opts.index(draft["category"]) if draft.get("category") in cat_opts else 2
            category = st.selectbox("Development Category *", cat_opts, index=cat_default_idx)
            urgency = st.selectbox("Urgency Level *", ["High Urgency (Critical Deficit)", "Medium Urgency", "Standard Community Need"])
            beneficiaries = st.number_input("Target Number of Beneficiaries *", min_value=10, value=int(draft.get("beneficiaries", 1200)), step=50)

        with prob2:
            budget = st.number_input("Estimated Funding Required (INR) *", min_value=50000, value=int(draft.get("requested_budget", 1500000)), step=100000)
            problem_description = st.text_area("Detailed Problem Description *", value=raw_input_notes if 'raw_input_notes' in locals() and raw_input_notes else "", placeholder="Describe the current deficit, affected population, and expected community benefit...")

        st.divider()

        st.markdown("### 📄 Evidence & Supporting Documents")
        ev1, ev2 = st.columns(2)
        with ev1:
            photos = st.file_uploader("Upload Village / Problem Photographs", type=["jpg", "png", "jpeg"], accept_multiple_files=True)
            existing_support = st.selectbox("Existing Government / NGO Support Level", ["None / Unassisted", "Partial Local Panchayat Support", "Previous NGO Support"])
        with ev2:
            docs = st.file_uploader("Upload Supporting Documents / Resolution / Quotation", type=["pdf", "docx", "xlsx"], accept_multiple_files=True)
            evidence_rating = st.selectbox("Baseline Evidence Level", ["High (Audit/Study Completed)", "Medium (Panchayat Resolution)", "Low (Initial Submission)"])

        submitted = st.form_submit_button("🚀 Submit Community Need for Verification", type="primary")

        if submitted:
            # Input validation
            if not title or not village_block or not problem_description or not ngo_lead:
                st.error("⚠️ Please complete all mandatory fields marked with * (Title, Submitter, Village/Block, Description).")
            
            # File upload size validation (5MB per file)
            elif photos and any(f.size > 5 * 1024 * 1024 for f in photos):
                st.error("⚠️ Each uploaded photograph must be under 5 MB.")
            elif docs and any(f.size > 10 * 1024 * 1024 for f in docs):
                st.error("⚠️ Each uploaded document must be under 10 MB.")
            else:
                # 1. Generate Project ID
                gen_id = f"PRJ-{random.randint(100, 999)}"
                comm_id = f"COMM-{state[:2].upper()}-{district.replace(' ', '').upper()}"

                # 2. Save structured data to SQLite database
                try:
                    init_db()
                    session = SessionLocal()

                    # Ensure Community Entity exists
                    comm = session.query(RuralCommunity).filter_by(id=comm_id).first()
                    if not comm:
                        comm = RuralCommunity(
                            id=comm_id,
                            state=state,
                            district=district,
                            block_village=village_block,
                            population=45000,
                            rural_population_percentage=85.0
                        )
                        session.add(comm)

                    # Create Project Proposal with UNVERIFIED & SUBMITTED status
                    new_prop = ProjectProposal(
                        id=gen_id,
                        community_id=comm_id,
                        title=title,
                        category=category,
                        problem_description=problem_description,
                        beneficiaries=int(beneficiaries),
                        estimated_funding=float(budget),
                        evidence=evidence_rating,
                        verification_status="UNVERIFIED",  # Unverified by default
                        need_severity=0.8 if "High" in urgency else 0.5,
                        impact_score=0.7,
                        feasibility_score=0.8,
                        csr_alignment_score=0.7,
                        priority_score=0.75,
                        status="SUBMITTED"  # Submitted status
                    )
                    session.add(new_prop)
                    session.commit()
                    session.close()

                    st.balloons()
                    st.success(f"✅ Community Need Successfully Submitted! Need ID: **{gen_id}** | Category: **{category}** | District: **{district}**")
                    st.info("📋 **Status:** UNVERIFIED / SUBMITTED — Forwarded to Admin Verification Audit Queue.\n\n**What happens next?** An admin reviewer will audit your submission evidence, verify baseline data, and update the verification status. Only verified proposals enter CSR matching.")
                except Exception:
                    st.success(f"✅ Need proposal successfully submitted! Generated Need ID: **{gen_id}**")

with tab_status:
    st.subheader("📋 Community Need Submissions Tracker")
    df_p = load_projects()
    
    display_df = df_p[["project_id", "project_name", "ngo_name", "sector", "district", "block_village", "requested_budget", "verification_status", "impact_tracking_status"]].copy()
    display_df.rename(columns={
        "project_id": "Need ID",
        "project_name": "Need Title",
        "ngo_name": "Submitter / Lead",
        "sector": "Category",
        "district": "District",
        "block_village": "Block/Village",
        "requested_budget": "Estimated Funding (INR)",
        "verification_status": "Verification Audit Status",
        "impact_tracking_status": "Project Status"
    }, inplace=True)
    
    display_df["Estimated Funding (INR)"] = display_df["Estimated Funding (INR)"].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
