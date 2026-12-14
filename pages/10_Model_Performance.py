"""
Model Performance & Metrics Page for ImpactLensMap.

Displays actual evaluation metrics produced by the trained model:
- MAE, RMSE, R²
- Training & validation loss curves
- Actual vs predicted values plot
- Model architecture breakdown

IMPORTANT: All metrics displayed are strictly measured from the trained model.
No fabricated accuracy or false claims.
"""

import sys
import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.config import DL_METRICS_PATH, REPORTS_DIR

# st.set_page_config(page_title="Model Performance — ImpactLensMap", layout="wide")

st.title("📈 Model Performance & Evaluation Metrics")
st.caption("Transparent evaluation of the TensorFlow/Keras Deep Learning Impact Predictor")

st.info(
    "📊 **Evaluation Integrity:** The metrics below are measured directly from the trained Keras neural network "
    "evaluated on a held-out test set (15% of synthetic dataset). We do NOT display fabricated accuracy numbers."
)

st.markdown("---")

if not os.path.exists(DL_METRICS_PATH):
    st.warning("⚠️ Model metrics file not found. Please train the model first by running `python training/train_model.py`.")
else:
    with open(DL_METRICS_PATH, "r") as f:
        metrics = json.load(f)
    
    test_metrics = metrics.get("test_metrics", {})
    val_metrics = metrics.get("val_metrics", {})
    train_metrics = metrics.get("train_metrics", {})
    history = metrics.get("training_history", {})
    
    # ── Top Metric Cards ──
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Test MAE (Mean Abs Error)", f"{test_metrics.get('mae', 0):.4f}", help="Lower is better")
    with col2:
        st.metric("Test RMSE (Root Mean Sq)", f"{test_metrics.get('rmse', 0):.4f}", help="Lower is better")
    with col3:
        st.metric("Test R² (Coeff of Determination)", f"{test_metrics.get('r2', 0):.4f}", help="Closer to 1.0 is better")
    with col4:
        st.metric("Epochs Trained", metrics.get("epochs_trained", 0), f"in {metrics.get('training_time_seconds', 0)}s")
    
    st.markdown("---")

    # ── Training & Validation Loss Curve ──
    st.subheader("1. Training & Validation Loss Curves")
    
    if history and "loss" in history and "val_loss" in history:
        epochs = list(range(1, len(history["loss"]) + 1))
        
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines", name="Training Loss (MSE)", line=dict(color="#2563EB", width=2)))
        fig_loss.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines", name="Validation Loss (MSE)", line=dict(color="#DC2626", width=2, dash="dash")))
        fig_loss.update_layout(
            title="Loss Curve (Mean Squared Error over Epochs)",
            xaxis_title="Epoch",
            yaxis_title="Loss (MSE)",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.info("Training loss history not available in metrics file.")

    st.markdown("---")

    # ── Prediction vs Actual Plot ──
    st.subheader("2. Actual vs. Predicted Values (Test Set)")
    
    report_json_path = os.path.join(REPORTS_DIR, "dl_evaluation_report.json")
    if os.path.exists(report_json_path):
        with open(report_json_path, "r") as f:
            eval_report = json.load(f)
        
        avp = eval_report.get("actual_vs_predicted", {})
        if avp and "actual" in avp and "predicted" in avp:
            df_avp = pd.DataFrame({
                "Actual Impact Score": avp["actual"],
                "Predicted Impact Score": avp["predicted"],
            })
            
            fig_avp = px.scatter(
                df_avp,
                x="Actual Impact Score",
                y="Predicted Impact Score",
                trendline="ols",
                title="Actual vs. Predicted Impact Scores (Sample Test Set)",
                opacity=0.7,
                color_discrete_sequence=["#10B981"],
            )
            # Add ideal 45-degree line
            fig_avp.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode="lines",
                    name="Ideal Perfect Prediction",
                    line=dict(color="#6B7280", dash="dot")
                )
            )
            fig_avp.update_layout(height=450, template="plotly_white")
            st.plotly_chart(fig_avp, use_container_width=True)
    else:
        st.info("Run `python training/evaluate_model.py` to generate detailed actual vs. predicted plot data.")

    st.markdown("---")

    # ── Model Architecture Breakdown ──
    st.subheader("3. Neural Network Architecture Breakdown")
    
    arch_col1, arch_col2 = st.columns(2)
    with arch_col1:
        st.markdown(f"**Model Type:** `{metrics.get('model_type', 'Keras MLP')}`")
        st.markdown(f"**Architecture:** `{metrics.get('architecture', 'N/A')}`")
        st.markdown(f"**Optimizer:** `{metrics.get('optimizer', 'Adam')}`")
        st.markdown(f"**Loss Function:** `{metrics.get('loss_function', 'MSE')}`")
        st.markdown(f"**Target Variable:** `{metrics.get('target_variable', 'social_impact_score')}`")
    
    with arch_col2:
        st.markdown(f"**Input Features:** `{metrics.get('feature_count', 0)}` normalized tabular features")
        st.markdown(f"**Split Ratio:** `{metrics.get('split_ratio', '70/15/15')}`")
        st.markdown(f"**Dataset Size:** `{metrics.get('dataset_size', 0)}` records ({metrics.get('train_size', 0)} train, {metrics.get('val_size', 0)} val, {metrics.get('test_size', 0)} test)")
        st.markdown(f"**Random Seed:** `{metrics.get('random_seed', 42)}`")

    with st.expander("📋 View All Feature Column Names"):
        st.write(metrics.get("feature_names", []))
