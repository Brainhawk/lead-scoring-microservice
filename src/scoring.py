from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from joblib import load

DEFAULT_MODEL_PATH = "models/model.joblib"

_ARTIFACT: Optional[Dict[str, Any]] = None  # module-level cache


@dataclass(frozen=True)
class ScoreResult:
    lead_score: float
    risk_band: str
    top_drivers: List[str]
    model_version: str


def _model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_artifact(force_reload: bool = False) -> Dict[str, Any]:
    global _ARTIFACT
    if _ARTIFACT is not None and not force_reload:
        return _ARTIFACT

    path = _model_path()
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python src/train.py` first.")

    _ARTIFACT = load(path)
    return _ARTIFACT


def model_info() -> Dict[str, Any]:
    try:
        artifact = load_artifact()
        return {
            "model_path": str(_model_path()),
            "model_version": artifact.get("model_version", "unknown"),
            "feature_count": len(artifact.get("feature_order", [])),
            "metric_auc": artifact.get("metric_auc", None),
        }
    except Exception as e:
        return {
            "model_path": str(_model_path()),
            "error": str(e),
        }


def _risk_band(p: float) -> str:
    if p >= 0.75:
        return "low"
    if p >= 0.50:
        return "medium"
    return "high"


def _top_drivers_rf(model: Any, feature_order: List[str], x: np.ndarray) -> List[str]:
    """
    RandomForest: use feature_importances_ weighted by input magnitude
    as a quick explanation proxy (not SHAP, but more meaningful than raw magnitude alone).
    """
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        v = np.abs(x.astype(float))
        idx = np.argsort(-v)[:3]
        return [feature_order[i] for i in idx.tolist()]

    v = np.abs(x.astype(float))
    weights = (importances * (v / (v.max() + 1e-9))).astype(float)
    idx = np.argsort(-weights)[:3]
    return [feature_order[i] for i in idx.tolist()]


def score(payload: Dict[str, Any]) -> ScoreResult:
    artifact = load_artifact()
    model = artifact["model"]
    feature_order: List[str] = artifact["feature_order"]
    model_version: str = artifact.get("model_version", "unknown")

    x = np.array([payload.get(f, 0) for f in feature_order], dtype=float).reshape(1, -1)
    p = float(model.predict_proba(x)[0, 1])

    drivers = _top_drivers_rf(model, feature_order, x.flatten())

    return ScoreResult(
        lead_score=round(p, 4),
        risk_band=_risk_band(p),
        top_drivers=drivers,
        model_version=model_version,
    )
