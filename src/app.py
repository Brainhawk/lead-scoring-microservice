from __future__ import annotations

import os
from flask import Flask, jsonify, request

from src.scoring import score

def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_version": os.getenv("MODEL_VERSION", "1.0.0")})

    @app.post("/score")
    def score_route():
        payload = request.get_json(silent=True) or {}
        try:
            result = score(payload)
            return jsonify({
                "lead_score": result.lead_score,
                "risk_band": result.risk_band,
                "top_drivers": result.top_drivers,
                "model_version": result.model_version
            })
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 500
        except Exception as e:
            return jsonify({"error": f"scoring_failed: {e}"}), 400

    return app

app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, debug=True)
