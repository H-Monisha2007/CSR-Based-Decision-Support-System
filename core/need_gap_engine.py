"""
Need Gap Engine for ImpactLens AI — CSR Portfolio Optimizer.
Calculates regional funding gap indicators, priority categories, and funding allocation metrics.
"""

import pandas as pd
import numpy as np


def min_max_normalize(series: pd.Series, default_val: float = 0.5) -> pd.Series:
    """Helper function to min-max normalize a numeric series to [0.0, 1.0]."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(default_val, index=series.index)
    return (series - min_val) / (max_val - min_val)


def compute_regional_need_gap(df_need: pd.DataFrame, df_funding: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates regional funding gap indicators combining overall need score and existing CSR funding.

    Documented Formula:
    -------------------
    1. norm_need = min_max_normalize(overall_need_score)
    2. norm_funding = min_max_normalize(existing_csr_funding)
    3. inverted_norm_funding = 1.0 - norm_funding
    4. funding_gap_score = (0.60 * norm_need) + (0.40 * inverted_norm_funding)

    Category Mapping:
    -----------------
    - funding_gap_score >= 0.70  -> 'High Priority Gap'
    - 0.40 <= score < 0.70       -> 'Moderate Gap'
    - score < 0.40               -> 'Lower Gap'
    """
    # Merge need and funding datasets on state & district
    df = pd.merge(df_need, df_funding, on=["state", "district"], how="inner")

    # 1. Normalize Overall Need Score [0.0, 1.0]
    df["norm_need"] = min_max_normalize(df["overall_need_score"])

    # 2. Normalize Existing CSR Funding [0.0, 1.0]
    df["norm_funding"] = min_max_normalize(df["existing_csr_funding"])

    # 3. Invert Normalized Funding (Lower funding produces higher gap value)
    df["inverted_norm_funding"] = 1.0 - df["norm_funding"]

    # 4. Transparent Weighted Combination
    # Formula: 60% Weight to Need + 40% Weight to Funding Deficit
    df["funding_gap_score"] = (0.60 * df["norm_need"]) + (0.40 * df["inverted_norm_funding"])
    df["funding_gap_score"] = df["funding_gap_score"].round(4)

    # 5. Categorize Gap Priority
    def classify_gap(score: float) -> str:
        if score >= 0.70:
            return "High Priority Gap"
        elif score >= 0.40:
            return "Moderate Gap"
        else:
            return "Lower Gap"

    df["gap_category"] = df["funding_gap_score"].apply(classify_gap)

    return df
