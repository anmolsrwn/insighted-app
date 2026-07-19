"""
InsightEd — Batch Prediction Utilities
Runs model inference with dynamic threshold and assigns risk tiers.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def batch_predict(
    df_clean: pd.DataFrame,
    X_scaled: np.ndarray,
    model: RandomForestClassifier,
    threshold: float = 0.5,
    feature_names: list = None
) -> pd.DataFrame:
    """
    Run batch inference on scaled feature matrix.

    Args:
        df_clean:      Cleaned DataFrame with student_id and feature columns.
        X_scaled:      Scaled feature matrix aligned to df_clean rows.
        model:         Trained RandomForestClassifier.
        threshold:     Risk classification boundary (0–1). Default 0.5.
        feature_names: List of feature column names (for reference).

    Returns:
        DataFrame with columns: student_id, risk_score, risk_tier,
        plus all original feature columns.
    """
    probs = model.predict_proba(X_scaled)[:, 1]

    results = df_clean.copy().reset_index(drop=True)
    results["risk_score"] = probs.round(4)
    results["risk_tier"] = results["risk_score"].apply(
        lambda p: assign_tier(p, threshold)
    )
    return results


def assign_tier(prob: float, threshold: float) -> str:
    """
    Assign a risk tier based on probability and dynamic threshold.
    High:   prob >= threshold
    Medium: prob >= threshold * 0.6 (60% of threshold)
    Low:    otherwise
    """
    if prob >= threshold:
        return "High"
    elif prob >= threshold * 0.6:
        return "Medium"
    else:
        return "Low"


