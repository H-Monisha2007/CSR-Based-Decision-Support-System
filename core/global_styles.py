"""
Global Styling and Theme Utilities for ImpactLens AI.
Provides single shared CSS injection and HTML component helper routines across Streamlit pages.
"""

import streamlit as st

GLOBAL_CSS = """<style>
.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

.badge-demo {
    display: inline-block;
    background-color: #FEF3C7;
    color: #92400E;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.25rem 0.6rem;
    border-radius: 4px;
    letter-spacing: 0.03em;
}

.badge-verified {
    display: inline-block;
    background-color: #D1FAE5;
    color: #065F46;
    padding: 0.25rem 0.6rem;
    border-radius: 4px;
    font-weight: 600;
    font-size: 0.78rem;
}

.status-badge {
    display: inline-block;
    padding: 0.25rem 0.6rem;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
}

.badge-unverified { background-color: #FEE2E2; color: #991B1B; }
.badge-partial { background-color: #FEF3C7; color: #92400E; }
.badge-needsinfo { background-color: #DBEAFE; color: #1E40AF; }
.badge-rejected { background-color: #F3F4F6; color: #6B7280; }

.completeness-high { color: #059669; font-weight: 700; }
.completeness-med { color: #D97706; font-weight: 700; }
.completeness-low { color: #DC2626; font-weight: 700; }

.confirm-box {
    background-color: #ECFDF5;
    border: 1px solid #6EE7B7;
    border-radius: 10px;
    padding: 1.2rem;
    margin: 0.5rem 0;
}
.confirm-box h4 { color: #065F46; margin-bottom: 0.3rem; font-size: 1.1rem; }
.confirm-box p { color: #047857; font-size: 0.9rem; margin-bottom: 0.2rem; }
</style>"""

def inject_global_css():
    """Injects global CSS exactly once into Streamlit session without returning raw text."""
    st.html(GLOBAL_CSS)

