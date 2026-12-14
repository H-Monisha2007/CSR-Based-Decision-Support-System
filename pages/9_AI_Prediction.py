"""
AI Impact Prediction Page for ImpactLensMap.

Allows users to:
1. Upload or paste a raw CSR proposal text.
2. Use NLP / Transformer extraction to extract structured project info.
3. Pass structured features into the Deep Learning (Keras MLP) model.
4. View predicted social impact score (%) with supporting factor explanations.
"""

import sys
import os
import streamlit as st
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.config import (
    DL_MODEL_PATH, PREPROCESSING_PATH, ALL_SECTORS, INDIAN_STATES,
)
from utils.preprocessing import CSRPreprocessor
from models.impact_predictor import load_trained_model, predict_impact
from nlp.proposal_extractor import extract_proposal_info, generate_structured_features
from utils.explanations import explain_prediction

# st.set_page_config(page_title="AI Impact Prediction — ImpactLensMap", layout="wide")

st.title("🤖 AI Impact Prediction Engine")
st.caption("Deep Learning Impact Score Prediction + NLP Proposal Understanding")

# Responsible AI Banner
st.info(
    "ℹ️ **Human-in-the-Loop AI Decision Support:** "
    "This model predicts expected social impact (0–100%) based on synthetic training patterns. "
    "Predictions are decision-support indicators, NOT guaranteed real-world outcomes. "
    "Final funding decisions remain with human CSR reviewers."
)

st.markdown("---")

tab1, tab2 = st.tabs(["📝 NLP Proposal Extraction", "🎛️ Manual Feature Entry"])

# ── TAB 1: NLP Proposal Extraction ──
with tab1:
    st.subheader("1. Enter or Upload CSR Proposal")
    
    sample_proposal = (
        "Rural Education Initiative in Dharmapuri, Tamil Nadu. "
        "Proposed by Asha Foundation with a requested budget of ₹20,00,000 over 12 months. "
        "The project aims to equip government schools with digital classrooms and smart boards, "
        "benefiting 500 students in high-need rural blocks. "
        "Implementing team has 7 years of experience with high past performance."
    )
    
    proposal_input = st.text_area(
        "Paste CSR Proposal Text:",
        value=sample_proposal,
        height=150,
        help="Paste a text description or proposal summary. NLP will extract structured fields automatically."
    )
    
    if st.button("🔍 Analyze Proposal with NLP", type="primary", use_container_width=True):
        if not proposal_input.strip():
            st.warning("Please enter proposal text first.")
        else:
            with st.spinner("Processing proposal text with NLP..."):
                extracted = extract_proposal_info(proposal_input)
                structured = generate_structured_features(extracted)
            
            st.success("✅ NLP Feature Extraction Complete!")
            
            col_ext1, col_ext2, col_ext3, col_ext4 = st.columns(4)
            with col_ext1:
                st.metric("Detected Sector", extracted.get("sector", "N/A"))
            with col_ext2:
                st.metric("Est. Beneficiaries", f"{extracted.get('expected_beneficiaries', 0):,}")
            with col_ext3:
                st.metric("Risk Level", extracted.get("risk_level", "medium").title())
            with col_ext4:
                st.metric("Extraction Method", extracted.get("extraction_method", "N/A"))
            
            with st.expander("📄 View Full Extracted Information"):
                st.json(extracted)
            
            # Predict using DL Model
            st.markdown("### 🧠 Deep Learning Impact Prediction")
            
            if not os.path.exists(DL_MODEL_PATH) or not os.path.exists(PREPROCESSING_PATH):
                st.error("⚠️ Deep Learning model not found. Please train the model first by running `python training/train_model.py`.")
            else:
                with st.spinner("Running TensorFlow/Keras MLP model..."):
                    preprocessor = CSRPreprocessor.load(PREPROCESSING_PATH)
                    model = load_trained_model(DL_MODEL_PATH)
                    
                    df_input = pd.DataFrame([structured])
                    X_input = preprocessor.transform(df_input)
                    pred_score = float(predict_impact(model, X_input)[0])
                    
                    explanation = explain_prediction(structured, pred_score)
                
                # Display Results
                res_col1, res_col2 = st.columns([1, 2])
                with res_col1:
                    st.metric(
                        "Predicted Social Impact Score",
                        f"{pred_score * 100:.1f}%",
                        help="Sigmoid output of Keras MLP (0.0 to 1.0)"
                    )
                    st.caption(f"**Score Band:** {explanation['score_label']}")
                    st.caption(explanation['score_description'])
                
                with res_col2:
                    st.markdown("#### Key Contributing Factors")
                    for factor in explanation["top_contributions"][:5]:
                        st.write(
                            f"• **{factor['display_name']}**: {factor['value']} "
                            f"({factor['strength']} strength — {factor['direction']} contribution)"
                        )
                
                st.caption(f"⚠️ *{explanation['disclaimer']}*")

# ── TAB 2: Manual Feature Entry ──
with tab2:
    st.subheader("Interactive Model Prediction")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        m_name = st.text_input("Project Name", "Rural Clean Water Project")
        m_sector = st.selectbox("Sector", ALL_SECTORS, index=2)
        m_state = st.selectbox("State", INDIAN_STATES, index=0)
        m_district = st.text_input("District", "Dharmapuri")
        m_region = st.selectbox("Region", ["North", "South", "East", "West", "Central"], index=1)
        m_beneficiaries = st.number_input("Beneficiaries Count", min_value=10, max_value=500000, value=1500)
    
    with col2:
        m_budget = st.number_input("Requested Budget (INR)", min_value=10000.0, max_value=50000000.0, value=1500000.0, step=100000.0)
        m_duration = st.slider("Duration (Months)", 1, 36, 12)
        m_need = st.slider("Community Need Score", 0.0, 1.0, 0.85, 0.05)
        m_feasibility = st.slider("Implementation Feasibility", 0.0, 1.0, 0.80, 0.05)
        m_prev_perf = st.slider("NGO Previous Performance", 0.0, 1.0, 0.75, 0.05)
    
    with col3:
        m_priority = st.slider("Organization Priority", 0.0, 1.0, 0.70, 0.05)
        m_risk = st.slider("Project Risk Score", 0.0, 1.0, 0.20, 0.05, help="Higher = riskier")
        m_existing_funding = st.number_input("Existing Regional Funding (INR)", 0.0, 100000000.0, 2000000.0, 500000.0)
        m_gap = st.slider("Funding Gap Score", 0.0, 1.0, 0.75, 0.05)
        m_success_rate = st.slider("Past Success Rate", 0.0, 1.0, 0.80, 0.05)
    
    if st.button("🚀 Run Neural Network Prediction", type="primary", use_container_width=True):
        if not os.path.exists(DL_MODEL_PATH) or not os.path.exists(PREPROCESSING_PATH):
            st.error("⚠️ Deep Learning model not found. Please train the model first.")
        else:
            manual_features = {
                "sector": m_sector,
                "region": m_region,
                "state": m_state,
                "district": m_district,
                "beneficiaries": m_beneficiaries,
                "requested_budget": m_budget,
                "previous_performance": m_prev_perf,
                "implementation_feasibility": m_feasibility,
                "community_need": m_need,
                "organization_priority": m_priority,
                "project_risk": m_risk,
                "existing_funding": m_existing_funding,
                "funding_gap": m_gap,
                "project_duration": m_duration,
                "past_success_rate": m_success_rate,
            }
            
            with st.spinner("Processing through Keras MLP..."):
                preprocessor = CSRPreprocessor.load(PREPROCESSING_PATH)
                model = load_trained_model(DL_MODEL_PATH)
                
                df_manual = pd.DataFrame([manual_features])
                X_m = preprocessor.transform(df_manual)
                pred_val = float(predict_impact(model, X_m)[0])
                
                exp_m = explain_prediction(manual_features, pred_val)
            
            st.success("✅ Prediction Completed!")
            
            c_res1, c_res2 = st.columns([1, 2])
            with c_res1:
                st.metric("Predicted Social Impact", f"{pred_val * 100:.1f}%")
                st.caption(f"**Classification:** {exp_m['score_label']}")
            
            with c_res2:
                st.markdown("#### Approximate Feature Importance")
                for item in exp_m["top_contributions"][:6]:
                    st.write(f"• **{item['display_name']}**: {item['value']} ({item['strength']})")
