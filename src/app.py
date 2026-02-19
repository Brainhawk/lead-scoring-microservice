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
