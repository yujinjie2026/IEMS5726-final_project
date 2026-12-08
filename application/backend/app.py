"""Flask REST API and static frontend server for PowerFin-AE."""

from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from db import (
    get_company_series,
    get_overview_stats,
    init_db,
    list_audit_notes,
    list_companies,
    resolve_db_path,
)
from model_service import get_model_status, get_rankings, simulate_perturbation

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"


def create_app(db_path: Path | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    active_db = init_db(db_path=db_path or resolve_db_path())
    app.config["DB_PATH"] = active_db

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/api/health")
    def health():
        overview = get_overview_stats(app.config["DB_PATH"])
        return jsonify(
            {
                "ok": True,
                "db_path": str(app.config["DB_PATH"]),
                "kpis": overview["kpis"],
                "model": get_model_status(),
            }
        )

    @app.get("/api/overview")
    def overview():
        data = get_overview_stats(app.config["DB_PATH"])
        data["model"] = get_model_status()
        return jsonify(data)

    @app.get("/api/companies")
    def companies():
        return jsonify({"items": list_companies(app.config["DB_PATH"])})

    @app.get("/api/companies/<stock_code>")
    def company_detail(stock_code: str):
        data = get_company_series(stock_code, app.config["DB_PATH"])
        if data is None:
            return jsonify({"error": f"Company '{stock_code}' not found"}), 404
        return jsonify(data)

    @app.get("/api/audit-notes")
    def audit_notes():
        pending_only = request.args.get("pending_only", "0") in {"1", "true", "yes"}
        items = list_audit_notes(pending_only=pending_only, db_path=app.config["DB_PATH"])
        return jsonify({"pending_only": pending_only, "count": len(items), "items": items})

    @app.get("/api/rankings")
    def rankings():
        version = request.args.get("model", "500")
        return jsonify(get_rankings(model_version=version, db_path=app.config["DB_PATH"]))

    @app.post("/api/simulate")
    def simulate():
        payload = request.get_json(silent=True) or {}
        stock_code = str(payload.get("stock_code", "")).strip()
        quarter = str(payload.get("quarter", "")).strip()
        if not stock_code or not quarter:
            return jsonify({"error": "Both 'stock_code' and 'quarter' are required."}), 400
        try:
            ocf_delta_pct = float(payload.get("ocf_delta_pct", 0.0))
            rev_delta_pct = float(payload.get("rev_delta_pct", 0.0))
        except (TypeError, ValueError):
            return jsonify({"error": "Perturbation percentages must be numeric."}), 400
        try:
            result = simulate_perturbation(
                stock_code=stock_code,
                quarter=quarter,
                ocf_delta_pct=ocf_delta_pct,
                rev_delta_pct=rev_delta_pct,
                db_path=app.config["DB_PATH"],
            )
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PowerFin-AE web application.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=5050, help="Bind port (default 5050).")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug reloader.")
    args = parser.parse_args()

    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
