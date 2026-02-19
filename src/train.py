from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

FEATURE_ORDER = [
    "bureau_score",
    "income_monthly",
    "tenure_months",
    "location_stability",
    "device_consistency",
    "age",
]

def make_synthetic_data(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    bureau_score = rng.normal(650, 70, size=n).clip(300, 850)
    income_monthly = rng.lognormal(mean=np.log(30000), sigma=0.5, size=n).clip(6000, 250000)
    tenure_months = rng.integers(0, 120, size=n)
    location_stability = rng.uniform(0, 1, size=n)
    device_consistency = rng.uniform(0, 1, size=n)
    age = rng.integers(18, 70, size=n)

    # Create a probabilistic target to mimic "approval propensity"
    # (purely synthetic; no real-world calibration intended)
    score = (
        0.004 * (bureau_score - 600)
        + 0.000008 * (income_monthly - 20000)
        + 0.012 * (tenure_months / 12)
        + 0.8 * (location_stability - 0.5)
        + 0.6 * (device_consistency - 0.5)
        - 0.01 * (age - 35) / 10
    )
    prob = 1 / (1 + np.exp(-score))
    y = rng.binomial(1, prob).astype(int)

    df = pd.DataFrame({
        "bureau_score": bureau_score,
        "income_monthly": income_monthly,
        "tenure_months": tenure_months,
        "location_stability": location_stability,
        "device_consistency": device_consistency,
        "age": age,
        "target": y,
    })
    return df

def main() -> None:
    df = make_synthetic_data()

    X = df[FEATURE_ORDER]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Basic metric (AUC)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    model_artifact = {
        "model": model,
        "feature_order": FEATURE_ORDER,
        "model_version": "1.0.0",
        "metric_auc": float(auc),
    }

    model_path = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    dump(model_artifact, model_path)
    print(f"[OK] Saved model to: {model_path}")
    print(f"[OK] AUC (synthetic holdout): {auc:.4f}")

if __name__ == "__main__":
    main()
