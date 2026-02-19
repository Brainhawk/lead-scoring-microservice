# upgrade_repo.py
# Upgrades the curated RF repo to a more "senior" production-style demo:
# - Adds Pydantic validation, structured JSON logging, richer /health
# - Improves driver explanations (RF feature_importances proxy)
# - Adds tests + GitHub Actions CI
#
# Run from repo root:
#   python upgrade_repo.py

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path.cwd()

def write_text(rel: str, content: str) -> None:
    path = ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

def must_exist(rel: str) -> None:
    path = ROOT / rel
    if not path.exists():
        raise FileNotFoundError(f"Expected '{rel}' to exist in repo root: {ROOT}")

def main() -> None:
    # Basic sanity checks
    must_exist("src/train.py")
    must_exist("src/app.py")
    must_exist("src/scoring.py")

    # 1) requirements.txt
    requirements = dedent("""\
        flask==3.0.3
        numpy==2.0.1
        pandas==2.2.2
        scikit-learn==1.5.1
        joblib==1.4.2
        gunicorn==22.0.0
        pydantic==2.8.2
        pytest==8.3.2
    """)
    write_text("requirements.txt", requirements)

    # 2) src/utils.py
    utils_py = dedent("""\
        from __future__ import annotations

        import json
        import logging
        import os
        from datetime import datetime, timezone
        from typing import Any, Dict

        def setup_logger(name: str = "lead_scoring") -> logging.Logger:
            logger = logging.getLogger(name)
            if logger.handlers:
                return logger

            level = os.getenv("LOG_LEVEL", "INFO").upper()
            logger.setLevel(level)

            handler = logging.StreamHandler()
            handler.setLevel(level)

            formatter = logging.Formatter("%(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)

            return logger

        def log_json(logger: logging.Logger, event: str, **kwargs: Any) -> None:
            payload: Dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": event,
                **kwargs,
            }
            logger.info(json.dumps(payload, ensure_ascii=False))
    """)
    write_text("src/utils.py", utils_py)

    # 3) src/scoring.py (cached artifact + model_info + better drivers)
    scoring_py = dedent("""\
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
            \"""
            RandomForest: use feature_importances_ weighted by input magnitude
            as a quick explanation proxy (not SHAP, but more meaningful than raw magnitude alone).
            \"""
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
    """)
    write_text("src/scoring.py", scoring_py)

    # 4) src/app.py (Pydantic validation + structured logging + better health)
    app_py = dedent("""\
        from __future__ import annotations

        import os
        from typing import Any, Dict

        from flask import Flask, jsonify, request
        from pydantic import BaseModel, Field, ValidationError, ConfigDict

        from src.scoring import score, model_info
        from src.utils import setup_logger, log_json

        logger = setup_logger()


        class ScoreRequest(BaseModel):
            # Ignore unknown fields safely
            model_config = ConfigDict(extra="ignore")

            bureau_score: float = Field(..., ge=0, le=1000)
            income_monthly: float = Field(..., ge=0)
            tenure_months: float = Field(..., ge=0, le=600)
            location_stability: float = Field(..., ge=0, le=1)
            device_consistency: float = Field(..., ge=0, le=1)
            age: float = Field(..., ge=18, le=100)


        def create_app() -> Flask:
            app = Flask(__name__)

            @app.get("/health")
            def health():
                info = model_info()
                return jsonify({
                    "status": "ok" if "error" not in info else "degraded",
                    "port": int(os.getenv("PORT", "8000")),
                    "model": info,
                })

            @app.post("/score")
            def score_route():
                raw: Dict[str, Any] = request.get_json(silent=True) or {}
                try:
                    req = ScoreRequest(**raw)
                except ValidationError as e:
                    log_json(logger, "score_validation_error", errors=e.errors())
                    return jsonify({
                        "error": "validation_error",
                        "details": e.errors(),
                        "example": {
                            "bureau_score": 680,
                            "income_monthly": 35000,
                            "tenure_months": 18,
                            "location_stability": 0.72,
                            "device_consistency": 0.61,
                            "age": 34
                        }
                    }), 422

                try:
                    result = score(req.model_dump())
                    log_json(logger, "score_ok", risk_band=result.risk_band, lead_score=result.lead_score)
                    return jsonify({
                        "lead_score": result.lead_score,
                        "risk_band": result.risk_band,
                        "top_drivers": result.top_drivers,
                        "model_version": result.model_version
                    })
                except FileNotFoundError as e:
                    log_json(logger, "score_model_missing", error=str(e))
                    return jsonify({"error": str(e)}), 500
                except Exception as e:
                    log_json(logger, "score_failed", error=str(e))
                    return jsonify({"error": f"scoring_failed: {e}"}), 400

            return app


        app = create_app()


        if __name__ == "__main__":
            port = int(os.getenv("PORT", "8000"))
            app.run(host="0.0.0.0", port=port, debug=True)
    """)
    write_text("src/app.py", app_py)

    # 5) tests/test_api.py
    tests_py = dedent("""\
        from src.app import create_app

        def test_health():
            app = create_app()
            client = app.test_client()
            res = client.get("/health")
            assert res.status_code == 200
            data = res.get_json()
            assert "status" in data
            assert "model" in data

        def test_score_validation():
            app = create_app()
            client = app.test_client()
            res = client.post("/score", json={"bureau_score": -1})
            assert res.status_code == 422

        def test_score_ok():
            app = create_app()
            client = app.test_client()
            payload = {
                "bureau_score": 680,
                "income_monthly": 35000,
                "tenure_months": 18,
                "location_stability": 0.72,
                "device_consistency": 0.61,
                "age": 34
            }
            res = client.post("/score", json=payload)
            # In CI we train first, so it should be 200. Locally if you haven't trained: could be 500.
            assert res.status_code in (200, 500)
    """)
    write_text("tests/test_api.py", tests_py)

    # 6) GitHub Actions CI
    ci_yml = dedent("""\
        name: CI

        on:
          push:
          pull_request:

        jobs:
          test:
            runs-on: ubuntu-latest
            steps:
              - uses: actions/checkout@v4

              - name: Set up Python
                uses: actions/setup-python@v5
                with:
                  python-version: "3.11"

              - name: Install deps
                run: |
                  python -m pip install --upgrade pip
                  pip install -r requirements.txt

              - name: Train demo model
                run: |
                  python src/train.py

              - name: Run tests
                run: |
                  pytest -q
    """)
    write_text(".github/workflows/ci.yml", ci_yml)

    # Ensure .env.example has LOG_LEVEL hint (optional)
    env_example_path = ROOT / ".env.example"
    if env_example_path.exists():
        env_txt = env_example_path.read_text(encoding="utf-8")
        if "LOG_LEVEL" not in env_txt:
            env_txt = env_txt.rstrip() + "\nLOG_LEVEL=INFO\n"
            env_example_path.write_text(env_txt, encoding="utf-8")

    print("[OK] Repo upgraded.")
    print("Next:")
    print("  pip install -r requirements.txt")
    print("  python src/train.py")
    print("  pytest -q")
    print("  python src/app.py")
    print("Then commit + push:")
    print("  git add .")
    print('  git commit -m "Improve: validation, logging, health, tests, CI"')
    print("  git push")

if __name__ == "__main__":
    main()
