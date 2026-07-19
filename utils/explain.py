"""
InsightEd — SHAP Explainability Utilities
Provides global (cohort-level) and local (per-student) SHAP explanations
using TreeExplainer optimized for Random Forest.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from typing import Tuple, List


def get_explainer(model: RandomForestClassifier):
    """Create and return a SHAP TreeExplainer."""
    return shap.TreeExplainer(model)


def get_shap_values(explainer, X_scaled: np.ndarray) -> np.ndarray:
    """
    Compute SHAP values for a scaled feature matrix.
    Returns values for the positive class (dropout = 1).
    """
    sv = explainer.shap_values(X_scaled)
    # For RF binary classification: sv is list of [class0, class1] arrays
    if isinstance(sv, list) and len(sv) == 2:
        return sv[1]  # class 1 = dropout
    # Newer SHAP returns a 3D array (n_samples, n_features, n_classes)
    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        return sv[:, :, 1]
    return sv


def get_global_shap_figure(
    shap_values: np.ndarray,
    feature_names: List[str],
    max_display: int = 15
) -> plt.Figure:
    """
    Generate a cohort-level SHAP summary (beeswarm) plot.
    Returns the matplotlib Figure created by shap.summary_plot.
    """
    # Close any existing figures to avoid stale state
    plt.close("all")

    # shap.summary_plot creates its own figure internally
    shap.summary_plot(
        shap_values,
        features=pd.DataFrame(shap_values, columns=feature_names),
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=(10, 6),
        color_bar=True,
    )

    fig = plt.gcf()
    fig.patch.set_facecolor("#0e1117")

    for ax_item in fig.get_axes():
        ax_item.set_facecolor("#0e1117")
        ax_item.tick_params(colors="#e0e0e0", labelsize=9)
        ax_item.xaxis.label.set_color("#e0e0e0")
        ax_item.yaxis.label.set_color("#e0e0e0")
        ax_item.title.set_color("#e0e0e0")
        for spine in ax_item.spines.values():
            spine.set_edgecolor("#444")

    plt.tight_layout()
    return fig


def get_local_shap_figure(
    explainer,
    X_row_scaled: np.ndarray,
    feature_names: List[str],
    max_display: int = 10
) -> Tuple[plt.Figure, List[str], List[Tuple]]:
    """
    Generate a per-student SHAP waterfall plot.
    Returns:
        fig           - matplotlib Figure
        top_features  - list of top feature name strings
        top_drivers   - list of (feature_name, shap_value) tuples, sorted by |shap|
    """
    plt.close("all")

    sv = explainer.shap_values(X_row_scaled)
    if isinstance(sv, list) and len(sv) == 2:
        values = sv[1][0]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        values = sv[0, :, 1]
    else:
        values = sv[0]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(base_value[1])
    else:
        base_value = float(base_value)

    # Sort by absolute SHAP value
    importance = list(zip(feature_names, values))
    importance_sorted = sorted(importance, key=lambda x: abs(x[1]), reverse=True)
    top_features = [f for f, _ in importance_sorted[:5]]
    top_drivers = importance_sorted[:8]  # (feature, shap_val)

    # Build SHAP Explanation object for waterfall
    explanation = shap.Explanation(
        values=np.array(values),
        base_values=base_value,
        data=X_row_scaled[0],
        feature_names=feature_names,
    )

    # waterfall_plot creates its own figure
    shap.waterfall_plot(explanation, max_display=max_display, show=False)

    fig = plt.gcf()
    fig.patch.set_facecolor("#0e1117")
    for ax_item in fig.get_axes():
        ax_item.set_facecolor("#161b22")
        ax_item.tick_params(colors="#e0e0e0", labelsize=8)
        ax_item.xaxis.label.set_color("#e0e0e0")
        for spine in ax_item.spines.values():
            spine.set_edgecolor("#444")

    plt.tight_layout()
    return fig, top_features, top_drivers


def get_feature_importance_df(
    shap_values: np.ndarray,
    feature_names: List[str]
) -> pd.DataFrame:
    """Return a DataFrame of mean absolute SHAP values per feature, sorted descending."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "Feature": feature_names,
        "Mean |SHAP|": mean_abs.round(4)
    }).sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)
    return df
