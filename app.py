"""
IMPACTLENS AI — CSR Decision Support for Underserved Rural Development
Main Application Entrypoint / Navigation Router

This file defines the top-level sidebar structure. It intentionally
contains no page logic itself — every existing page/feature from the
original project is preserved unchanged inside pages/*.py and is simply
grouped here under 5 collapsible top-level navigation sections.

Only the LEFT SIDEBAR is customized here. The main dashboard / page
content is rendered entirely by the individual page modules and is
untouched by this file.
"""

import sys
import os
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="ImpactLens AI — CSR Decision Dashboard",
    page_icon="\U0001F33E",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# PAGE DEFINITIONS
# Every page/feature that existed in the original project is
# referenced here exactly once — nothing removed, nothing disabled.
# (No icons: emojis are not used in the sidebar navigation.)
# ---------------------------------------------------------
overview_page = st.Page("pages/0_Overview.py", title="Dashboard", default=True)

# Needs & Opportunities
community_needs_page = st.Page("pages/1_Community_Needs.py", title="Community Needs")
project_explorer_page = st.Page("pages/1_Project_Explorer.py", title="Project Explorer")
discover_opportunities_page = st.Page("pages/2_Discover_Opportunities.py", title="Discover Opportunities")
regional_need_gap_page = st.Page("pages/2_Regional_Need_Gap.py", title="Regional Need Gap")
csr_opportunity_map_page = st.Page("pages/8_CSR_Opportunity_Map.py", title="CSR Opportunity Map")

# Scoring & Recommendations
priority_settings_page = st.Page("pages/3_Priority_Settings.py", title="Priority Settings")
recommended_projects_page = st.Page("pages/4_Recommended_Projects.py", title="Recommended Projects")
project_decision_page = st.Page("pages/5_Project_Decision.py", title="Project Decision")

# Deep Learning & NLP Intelligence
ai_prediction_page = st.Page("pages/9_AI_Prediction.py", title="AI Impact Prediction")
model_performance_page = st.Page("pages/10_Model_Performance.py", title="Model Performance")
explainability_page = st.Page("pages/11_Explainability.py", title="Explainable AI")

# Portfolio Planning
csr_profile_page = st.Page("pages/3_CSR_Profile.py", title="CSR Profile")
portfolio_optimizer_page = st.Page("pages/4_Portfolio_Optimizer.py", title="Portfolio Optimizer")
what_if_simulator_page = st.Page("pages/5_What_If_Simulator.py", title="What-If Simulator")

# Monitoring & Governance
impact_tracking_page = st.Page("pages/6_Impact_Tracking.py", title="Impact Tracking")
admin_verification_page = st.Page("pages/7_Admin_Verification.py", title="Admin Verification")

# ---------------------------------------------------------
# 6 TOP-LEVEL SIDEBAR SECTIONS (order matters)
# ---------------------------------------------------------
nav_sections = {
    "Overview": [
        overview_page,
    ],
    "Needs & Opportunities": [
        community_needs_page,
        project_explorer_page,
        discover_opportunities_page,
        regional_need_gap_page,
        csr_opportunity_map_page,
    ],
    "Deep Learning & NLP": [
        ai_prediction_page,
        model_performance_page,
        explainability_page,
    ],
    "Scoring & Recommendations": [
        priority_settings_page,
        recommended_projects_page,
        project_decision_page,
    ],
    "Portfolio Planning": [
        csr_profile_page,
        portfolio_optimizer_page,
        what_if_simulator_page,
    ],
    "Monitoring & Governance": [
        impact_tracking_page,
        admin_verification_page,
    ],
}

# Register every page with Streamlit's router, but hide the built-in
# sidebar navigation widget — a custom collapsible one is rendered below.
pg = st.navigation(nav_sections, position="hidden")

# ===========================================================
# CUSTOM COLLAPSIBLE SIDEBAR (sidebar-only change)
# ===========================================================
active_title = pg.title

active_section = None
for _section, _pages in nav_sections.items():
    if any(p.title == active_title for p in _pages):
        active_section = _section
        break

if "sidebar_expanded_section" not in st.session_state:
    st.session_state.sidebar_expanded_section = active_section

st.html("""
<style>
/* Force a fixed, known-light sidebar background so text contrast is
   guaranteed regardless of theme / dark-mode preference. */
section[data-testid="stSidebar"] {
    background-color: #F8FAFC !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.75rem;
}

/* ---- Parent section rows ---- */
div[class*="st-key-navparent-"] button {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.4rem 0.35rem !important;
    border-radius: 6px !important;
}
div[class*="st-key-navparent-"] button:hover {
    background-color: #E5E7EB !important;
}
/* Target every descendant of the button (p, span, div, markdown wrapper)
   so no inherited/theme color can hide the label in any state. */
div[class*="st-key-navparent-"] button,
div[class*="st-key-navparent-"] button * {
    color: #0F172A !important;
    fill: #0F172A !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    opacity: 1 !important;
}

/* ---- Child link rows ---- */
div[class*="st-key-navchild-"] button {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.32rem 0.35rem 0.32rem 0.85rem !important;
    border-radius: 6px !important;
    margin: 0 !important;
}
div[class*="st-key-navchild-"] button:hover {
    background-color: #E5E7EB !important;
}
div[class*="st-key-navchild-"] button,
div[class*="st-key-navchild-"] button * {
    color: #1E293B !important;
    fill: #1E293B !important;
    font-weight: 400 !important;
    font-size: 0.83rem !important;
    opacity: 1 !important;
}

/* ---- Active child page — subtle highlight, still high contrast ---- */
div[class*="st-key-navchild-active-"] button {
    background-color: #E0E7FF !important;
}
div[class*="st-key-navchild-active-"] button:hover {
    background-color: #C7D2FE !important;
}
div[class*="st-key-navchild-active-"] button,
div[class*="st-key-navchild-active-"] button * {
    color: #312E81 !important;
    fill: #312E81 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

div[class*="st-key-navsection-"] {
    margin-bottom: 0.05rem;
}

.navlogo-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A !important;
    margin-bottom: 0.05rem;
}
.navlogo-caption {
    font-size: 0.72rem;
    color: #475569 !important;
    margin-bottom: 0.6rem;
}
.nav-divider {
    border: none;
    border-top: 1px solid #CBD5E1;
    margin: 0.4rem 0 0.6rem 0;
}
</style>
""")

with st.sidebar:
    st.markdown('<div class="navlogo-title">ImpactLens AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="navlogo-caption">CSR Decision Support Platform v2.0</div>', unsafe_allow_html=True)
    st.markdown('<hr class="nav-divider" />', unsafe_allow_html=True)

    for section_name, section_pages in nav_sections.items():
        is_expanded = st.session_state.sidebar_expanded_section == section_name
        chevron = "\u25BE" if is_expanded else "\u25B8"  # ▾ expanded, ▸ collapsed

        with st.container(key=f"navsection-{section_name}"):
            with st.container(key=f"navparent-{section_name}"):
                if st.button(
                    f"{chevron}  {section_name}",
                    key=f"navparent_btn-{section_name}",
                    use_container_width=True,
                ):
                    st.session_state.sidebar_expanded_section = (
                        None if is_expanded else section_name
                    )
                    st.rerun()

            if is_expanded:
                for page in section_pages:
                    is_active = page.title == active_title
                    state = "active" if is_active else "inactive"
                    with st.container(key=f"navchild-{state}-{section_name}-{page.title}"):
                        if st.button(
                            page.title,
                            key=f"navchild_btn-{section_name}-{page.title}",
                            use_container_width=True,
                        ):
                            st.switch_page(page)

pg.run()
