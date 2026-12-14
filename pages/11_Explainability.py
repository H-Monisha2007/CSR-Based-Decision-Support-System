"""
Explainable AI Page for ImpactLensMap.

Provides transparent explanations for:
1. Individual project impact prediction scores.
2. Portfolio optimizer recommendations and project selection trade-offs.

IMPORTANT: Explanations are approximate feature-contribution analyses,
not exact causal claims.
"""

import sys
import os
import streamlit as st
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.config import CSR_DATASET_PATH, DL_MODEL_PATH, PREPROCESSING_PATH
from utils.preprocessing import CSRPreprocessor
from models.impact_predictor import load_trained_model, predict_impact
from utils.explanations import explain_prediction, generate_portfolio_explanation

# st.set_page_config(page_title="Explainable AI — ImpactLensMap", layout="wide")

st.title("💡 Explainable AI & Decision Transparency")
st.caption("Understand why specific projects received predicted scores and were selected in the portfolio")

st.warning(
    "⚠️ **Responsible AI & Explainability Scope:** "
    "The explanations below provide an approximate, transparent feature-contribution breakdown "
    "to help human CSR reviewers understand model outputs. "
    "They are NOT exact causal explanations and should be interpreted as decision-support indicators."
)

st.markdown("---")

tab1, tab2 = st.tabs(["🔍 Single Project Score Explanation", "📊 Portfolio Selection Rationale"])

# ── TAB 1: Single Project Explanation ──
with tab1:
    st.subheader("1. Inspect Project Prediction Factors")
    
    if not os.path.exists(CSR_DATASET_PATH):
        st.error("Dataset missing. Run training/generate_dataset.py")
    else:
        df_projects = pd.read_csv(CSR_DATASET_PATH)
        project_names = df_projects["project_name"].tolist()
        
        selected_name = st.selectbox("Select Project to Explain:", project_names)
        
        selected_row = df_projects[df_projects["project_name"] == selected_name].iloc[0].to_dict()
        
        # Run prediction & explanation
        if os.path.exists(DL_MODEL_PATH) and os.path.exists(PREPROCESSING_PATH):
            preprocessor = CSRPreprocessor.load(PREPROCESSING_PATH)
            model = load_trained_model(DL_MODEL_PATH)
            
            X_p = preprocessor.transform(pd.DataFrame([selected_row]))
            pred_score = float(predict_impact(model, X_p)[0])
            
            exp_data = explain_prediction(selected_row, pred_score)
            
            st.markdown("### Prediction Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Predicted Impact Score", f"{pred_score * 100:.1f}%")
            with col2:
                st.metric("Classification", exp_data["score_label"])
            with col3:
                st.metric("Budget Requested", f"₹{selected_row.get('requested_budget', 0):,.0f}")
            
            st.markdown("### Feature Contribution Breakdown")
            
            contributions = exp_data["all_contributions"]
            df_contrib = pd.DataFrame(contributions)
            
            st.dataframe(
                df_contrib[["display_name", "value", "strength", "direction", "contribution"]].rename(columns={
                    "display_name": "Feature",
                    "value": "Input Value",
                    "strength": "Signal Strength",
                    "direction": "Impact Direction",
                    "contribution": "Approx. Score Contribution",
                }),
                use_container_width=True,
            )
            
            st.caption(f"💡 *Summary Narrative:* {exp_data['summary']}")
            st.caption(f"⚠️ *{exp_data['disclaimer']}*")
        else:
            st.warning("Deep Learning model missing. Train model first.")

# ── TAB 2: Portfolio Selection Rationale ──
with tab2:
    st.subheader("2. Why Certain Projects Were Selected vs. Excluded")
    
    st.markdown("""
    The OR-Tools optimizer selects candidate projects by maximizing total **Portfolio Utility**:
    
    $$\\text{Utility} = w_1 \\cdot \\text{Predicted Impact} + w_2 \\cdot \\text{Community Need} + w_3 \\cdot \\text{Funding Gap} + w_4 \\cdot \\text{Priority} + w_5 \\cdot \\text{Feasibility}$$
    
    subject to:
    - Total available budget limit
    - Maximum sector concentration limits
    - Maximum regional concentration limits
    - Maximum risk threshold
    """)
    
    st.markdown("### Selection Trade-Off Principles")
    st.write("1. **High Impact + High Need**: Primary candidates for selection unless budget is exceeded.")
    st.write("2. **High Budget vs. Remaining Allocation**: Projects with large budgets may be unselected if cheaper high-utility alternatives fit the remaining budget better.")
    st.write("3. **Risk Cap Filter**: Projects exceeding the risk threshold are automatically excluded regardless of predicted impact.")
    st.write("4. **Concentration Constraints**: When a sector or state reaches its cap, additional projects in that sector are excluded to ensure geographic and sectoral fairness.")
