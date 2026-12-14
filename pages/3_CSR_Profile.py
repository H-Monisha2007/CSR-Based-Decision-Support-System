"""
CSR Organization Profile Management Page for ImpactLens AI.
Allows corporate CSR leaders to configure focus sectors, preferred geography, budget limits, and beneficiary preferences.
"""

import sys
import os
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.models import init_db, SessionLocal, CSROrganization


st.title("🏢 CSR Corporate Organization Profile")
st.caption("Configure your corporate CSR focus areas, geographic preferences, budget limits, and beneficiary priorities.")

init_db()
session = SessionLocal()

# Load or initialize single profile
csr_org = session.query(CSROrganization).filter_by(id="CSR-ORG-001").first()

if not csr_org:
    csr_org = CSROrganization(
        id="CSR-ORG-001",
        organization_name="ImpactLens Corporate Foundation",
        description="Dedicated to funding high-need rural development and sustainable infrastructure projects across underserved communities.",
        csr_focus_areas="Education, Healthcare, Water & Sanitation, Rural Development, Livelihood",
        preferred_states="Tamil Nadu",
        preferred_geographies="Ramanathapuram, Pudukkottai, Dharmapuri, Cuddalore, Viluppuram",
        available_budget=10000000.0,
        min_project_size=200000.0,
        max_project_size=3000000.0,
        beneficiary_preferences="Rural Communities, Women, Youth, Small Farmers",
        project_preferences="High Baseline Evidence, Low Execution Risk"
    )
    session.add(csr_org)
    session.commit()

ALL_SECTORS = [
    "Education", "Healthcare", "Water & Sanitation", "Infrastructure",
    "Digital Connectivity", "Livelihood", "Rural Development", "Environment", "Women Empowerment"
]

ALL_DISTRICTS = [
    "Ramanathapuram", "Pudukkottai", "Dharmapuri", "Cuddalore", "Viluppuram",
    "Salem", "Coimbatore", "Tiruvannamalai", "Nagapattinam", "Chengalpattu", "Madurai"
]

with st.form("csr_profile_form"):
    st.markdown("### 🏢 1. Organization Details")
    c_name, c_budget = st.columns([1.5, 1])
    with c_name:
        org_name = st.text_input("Organization Name *", value=csr_org.organization_name)
        org_desc = st.text_area("Corporate Charter / Mission Description", value=csr_org.description or "")
    with c_budget:
        avail_budget = st.number_input("Total Available Annual CSR Budget (INR) *", min_value=500000, value=int(csr_org.available_budget), step=500000)

    st.divider()

    st.markdown("### 🎯 2. Strategic CSR Focus Sectors")
    curr_focus = [s.strip() for s in (csr_org.csr_focus_areas or "").split(",") if s.strip() in ALL_SECTORS]
    selected_focus = st.multiselect("Select Core CSR Focus Areas *", options=ALL_SECTORS, default=curr_focus)

    st.divider()

    st.markdown("### 🗺️ 3. Geographic Preferences")
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        pref_state = st.selectbox("Preferred State", options=["Tamil Nadu"])
    with g_col2:
        curr_geos = [d.strip() for d in (csr_org.preferred_geographies or "").split(",") if d.strip() in ALL_DISTRICTS]
        selected_geos = st.multiselect("Preferred Districts / Target Regions", options=ALL_DISTRICTS, default=curr_geos)

    st.divider()

    st.markdown("### 💰 4. Project Funding Constraints")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        min_size = st.number_input("Minimum Project Funding Size (INR)", min_value=50000, value=int(csr_org.min_project_size or 100000), step=50000)
    with f_col2:
        max_size = st.number_input("Maximum Project Funding Size (INR)", min_value=500000, value=int(csr_org.max_project_size or 5000000), step=100000)

    st.divider()

    st.markdown("### 👥 5. Beneficiary & Project Type Preferences")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        ben_pref = st.text_input("Target Beneficiary Preferences", value=csr_org.beneficiary_preferences or "Rural Communities, Women, Youth")
    with p_col2:
        proj_pref = st.text_input("Project / NGO Type Preferences", value=csr_org.project_preferences or "High Evidence Quality, Experienced NGO Partner")

    submitted = st.form_submit_button("💾 Save CSR Profile Configuration", type="primary")

    if submitted:
        csr_org.organization_name = org_name
        csr_org.description = org_desc
        csr_org.available_budget = float(avail_budget)
        csr_org.csr_focus_areas = ", ".join(selected_focus)
        csr_org.preferred_states = pref_state
        csr_org.preferred_geographies = ", ".join(selected_geos)
        csr_org.min_project_size = float(min_size)
        csr_org.max_project_size = float(max_size)
        csr_org.beneficiary_preferences = ben_pref
        csr_org.project_preferences = proj_pref

        session.commit()
        st.success("✅ CSR Organization Profile updated successfully! These parameters will now govern CSR Matching & Portfolio Optimization.")

session.close()
