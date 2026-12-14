"""
ImpactLens AI — ML Module for CSR Impact Prediction.
"""

from core.ml.predictor import load_model, predict_expected_impact, predict_expected_impact_batch

__all__ = ["load_model", "predict_expected_impact", "predict_expected_impact_batch"]
