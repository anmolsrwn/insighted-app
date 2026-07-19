"""
InsightEd — Preprocessing & Validation Utilities
Handles CSV schema validation and feature scaling for inference.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH = os.path.join(BASE_DIR, "model", "feature_names.json")


def load_feature_names() -> list:
    """Load the expected feature names saved during training."""
    with open(FEATURES_PATH, "r") as f:
        return json.load(f)


def validate_csv(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate the uploaded CSV against the required schema.
    Returns (is_valid, list_of_error_messages).
    """
    errors = []
    feature_names = load_feature_names()

    # Must have student_id
    if "student_id" not in df.columns:
        errors.append("❌ Missing required column: `student_id`")

    # Check all model features are present
    missing_features = [f for f in feature_names if f not in df.columns]
    if missing_features:
        errors.append(f"❌ Missing {len(missing_features)} required feature column(s): `{', '.join(missing_features[:5])}{'...' if len(missing_features) > 5 else ''}`")

    if errors:
        return False, errors

    # Check for nulls in feature columns
    null_counts = df[feature_names].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        errors.append(f"⚠️ Columns with missing values: {', '.join(cols_with_nulls.index.tolist()[:5])}. These rows will be dropped.")

    # Check numeric types
    non_numeric = []
    for col in feature_names:
        if col in df.columns:
            try:
                pd.to_numeric(df[col], errors="raise")
            except (ValueError, TypeError):
                non_numeric.append(col)
    if non_numeric:
        errors.append(f"❌ Non-numeric values found in columns: {', '.join(non_numeric[:5])}")
        return False, errors

    # Warn but don't fail on nulls
    is_valid = not any(e.startswith("❌") for e in errors)
    return is_valid, errors


def prepare_features(df: pd.DataFrame, scaler: StandardScaler) -> Tuple[np.ndarray, pd.DataFrame, List, int]:
    """
    Extract, clean, and scale feature matrix for inference.
    Returns (X_scaled, cleaned_df, feature_names, dropped_count).
    """
    feature_names = load_feature_names()
    df_clean = df.copy()

    # Convert features to numeric, coerce errors to NaN
    for col in feature_names:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    # Drop rows with any null features
    before = len(df_clean)
    df_clean = df_clean.dropna(subset=feature_names).reset_index(drop=True)
    dropped = before - len(df_clean)

    X = df_clean[feature_names].values
    X_scaled = scaler.transform(X)

    return X_scaled, df_clean, feature_names, dropped
