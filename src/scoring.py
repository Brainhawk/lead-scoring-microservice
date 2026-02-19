from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from joblib import load

DEFAULT_MODEL_PATH = "models/model.joblib"

@dataclass(frozen=True)
class ScoreResult:
    lead_score: float
    risk_band: str
    top_drivers: List[str]
    model_version: str

def load_artifact() -> Dict[str, Any]:
    model_path = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python src/train.py` first."
        )
    return load(model_path)

def _risk_band(p: float) -> str:
    # simple bands
    if p >= 0.75:
        return "low"
    if p >= 0.50:
        return "medium"
    return "high"

def _top_drivers(feature_order: List[str], x: np.ndarray) -> List[str]:
    # Demo heuristic: return 3 most "salient" features by normalized magnitude.
    # (Not a true explanation; for demo only.)
    v = np.abs(x.astype(float))
    denom = np.maximum(v.max(), 1e-9)
    w = v / denom
    idx = np.argsort(-w)[:3]
    return [feature_order[i] for i in idx.tolist()]

def score(payload: Dict[str, Any]) -> ScoreResult:
    artifact = load_artifact()
    model = artifact["model"]
    feature_order: List[str] = artifact["feature_order"]
    model_version: str = artifact.get("model_version", "unknown")

    # Build vector in correct order
    x = np.array([payload.get(f, 0) for f in feature_order], dtype=float).reshape(1, -1)

    # Predict probability of "good outcome" (class 1)
    p = float(model.predict_proba(x)[0, 1])

    drivers = _top_drivers(feature_order, x.flatten())
    return ScoreResult(
        lead_score=round(p, 4),
        risk_band=_risk_band(p),
        top_drivers=drivers,
        model_version=model_version,
    )
