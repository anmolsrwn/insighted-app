"""
InsightEd — Model Training Script
Downloads the UCI 'Predict Students Dropout and Academic Success' dataset,
applies SMOTE for class imbalance, trains a Random Forest classifier,
benchmarks against Logistic Regression, and saves all artifacts.
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DATASET_PATH = os.path.join(DATA_DIR, "dataset.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "dropout_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "eval_metrics.json")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.json")

# ─── 1. Download / Load Dataset ───────────────────────────────────────────────
def load_dataset():
    if os.path.exists(DATASET_PATH):
        print("✅ Dataset already exists, loading from disk...")
        # Auto-detect separator (ucimlrepo saves comma-sep; direct URL is semicolon-sep)
        return pd.read_csv(DATASET_PATH, sep=None, engine="python")

    print("📥 Downloading UCI dataset via ucimlrepo...")
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=697)
        X_raw = dataset.data.features
        y_raw = dataset.data.targets
        df = X_raw.copy()
        df["Target"] = y_raw.values.ravel()
        df.to_csv(DATASET_PATH, index=False)
        print(f"✅ Dataset saved to {DATASET_PATH}")
        return df
    except Exception as e:
        print(f"⚠️  ucimlrepo failed ({e}), trying direct URL download...")
        import urllib.request
        url = "https://archive.ics.uci.edu/static/public/697/data.csv"
        urllib.request.urlretrieve(url, DATASET_PATH)
        df = pd.read_csv(DATASET_PATH, sep=";")
        print(f"✅ Dataset downloaded from URL and saved to {DATASET_PATH}")
        return df


# ─── 2. Preprocess ────────────────────────────────────────────────────────────
def preprocess(df):
    # Keep only Dropout vs Graduate/Enrolled (binary: Dropout=1, else=0)
    # The UCI dataset Target column has: 'Dropout', 'Graduate', 'Enrolled'
    df = df.copy()

    unique_vals = list(df["Target"].unique())
    print(f"Unique target values: {unique_vals}")
    if "Dropout" in unique_vals or "Dropout " in unique_vals:
        df["dropout"] = (df["Target"].astype(str).str.strip() == "Dropout").astype(int)
    else:
        df["dropout"] = (df["Target"] == 0).astype(int)

    df = df.drop(columns=["Target"], errors="ignore")

    # Drop any non-numeric columns
    df = df.select_dtypes(include=[np.number])

    # Separate features / target
    X = df.drop(columns=["dropout"])
    y = df["dropout"]

    feature_names = list(X.columns)
    print(f"📊 Features: {len(feature_names)}, Samples: {len(df)}, Dropout rate: {y.mean():.2%}")
    return X, y, feature_names


# ─── 3. Train ─────────────────────────────────────────────────────────────────
def train():
    df = load_dataset()
    X, y, feature_names = preprocess(df)

    # Save feature names for inference-time validation
    with open(FEATURES_PATH, "w") as f:
        json.dump(feature_names, f)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # SMOTE — oversample minority class (dropout) on train set only
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"📈 After SMOTE — class distribution: {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

    # ── Random Forest ──────────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_res, y_train_res)

    y_pred_rf = rf.predict(X_test_scaled)
    y_prob_rf = rf.predict_proba(X_test_scaled)[:, 1]

    rf_metrics = {
        "model": "Random Forest",
        "precision": round(precision_score(y_test, y_pred_rf, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred_rf, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred_rf, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob_rf), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_rf).tolist(),
        "n_features": len(feature_names),
        "n_train_samples": len(X_train_res),
        "n_test_samples": len(X_test),
    }
    print(f"🌲 Random Forest — Precision: {rf_metrics['precision']}, Recall: {rf_metrics['recall']}, F1: {rf_metrics['f1']}, AUC: {rf_metrics['roc_auc']}")

    # ── Logistic Regression (benchmark) ───────────────────────────────────────
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train_res, y_train_res)

    y_pred_lr = lr.predict(X_test_scaled)
    y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]

    lr_metrics = {
        "model": "Logistic Regression",
        "precision": round(precision_score(y_test, y_pred_lr, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred_lr, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred_lr, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob_lr), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_lr).tolist(),
    }
    print(f"📉 Logistic Regression — Precision: {lr_metrics['precision']}, Recall: {lr_metrics['recall']}, F1: {lr_metrics['f1']}, AUC: {lr_metrics['roc_auc']}")

    # ── Save Artifacts ────────────────────────────────────────────────────────
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    metrics = {
        "random_forest": rf_metrics,
        "logistic_regression": lr_metrics,
        "feature_names": feature_names,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"✅ Model saved to {MODEL_PATH}")
    print(f"✅ Scaler saved to {SCALER_PATH}")
    print(f"✅ Metrics saved to {METRICS_PATH}")

    # ── Generate sample upload CSV ────────────────────────────────────────────
    sample_path = os.path.join(DATA_DIR, "sample_upload.csv")
    sample_df = X_test.head(20).copy()
    sample_df.insert(0, "student_id", [f"S{i:04d}" for i in range(1, 21)])
    sample_df.to_csv(sample_path, index=False)
    print(f"✅ Sample upload CSV saved to {sample_path}")

    return rf, scaler, feature_names, metrics


if __name__ == "__main__":
    train()
