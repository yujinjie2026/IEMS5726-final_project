"""FastAPI + Jinja2 web application for PowerFin-AE financial anomaly screening."""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_iems5726")

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from db import get_overview_stats, init_db, list_verified_cases, resolve_db_path
from model_service import (
    MODEL_LABELS,
    get_company_detail,
    get_rankings_view,
    get_runtime,
    render_boxplot_png,
    render_heatmap_png,
    render_history_png,
    simulate_ocf_perturbation,
)
from perturbation_experiments import experiment_charts, run_batch_experiment

BACKEND_DIR = Path(__file__).resolve().parent
APPLICATION_DIR = BACKEND_DIR.parent
TEMPLATES_DIR = APPLICATION_DIR / "templates"
STATIC_DIR = APPLICATION_DIR / "static"


class SimulatePayload(BaseModel):
    stock_code: str
    quarter: str
    ocf_shock_rev_pct: float = -20.0
    rev_shock_pct: float = 0.0


class BatchExperimentPayload(BaseModel):
    method: Literal["random", "grouped"] = "random"
    repeats: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=4294967295)
    shock_pct: float = Field(default=20, ge=0, le=80, allow_inf_nan=False)
    group_model: Literal["pca", "ae_500"] = "ae_500"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(db_path=resolve_db_path())
    get_runtime()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="PowerFin-AE",
        description="A股发电企业季度财报异常复核与受控扰动演示系统 (FastAPI + Jinja2)",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def _base_context(request: Request, active_nav: str) -> dict:
        rt = get_runtime()
        return {
            "request": request,
            "active_nav": active_nav,
            "runtime_status": rt.status(),
            "model_labels": MODEL_LABELS,
            "quarters_desc": ["2025_ALL", *rt.quarters_desc],
            "companies": rt.companies,
        }

    @app.get("/", response_class=HTMLResponse)
    def home(
        request: Request,
        quarter: str = Query(default="2025_ALL"),
        model: str = Query(default="ae_500"),
    ):
        ranking_data = get_rankings_view(quarter=quarter, model=model)
        verified_cases = list_verified_cases()
        heatmap_year = 2025 if ranking_data["quarter"].startswith("2025") else int(ranking_data["quarter"][:4])
        ctx = {
            **_base_context(request, "rankings"),
            "overview": get_overview_stats(),
            "ranking_data": ranking_data,
            "verified_cases": verified_cases,
            "selected_quarter": ranking_data["quarter"],
            "selected_model": ranking_data["model"],
            "heatmap_year": heatmap_year,
        }
        return templates.TemplateResponse(request=request, name="index.html", context=ctx)

    @app.get("/company/{stock_code}", response_class=HTMLResponse)
    def company_page(
        request: Request,
        stock_code: str,
        quarter: str = Query(default="2025Q1"),
        model: str = Query(default="ae_500"),
    ):
        detail = get_company_detail(stock_code=stock_code, quarter=quarter, model=model)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"未找到证券代码 {stock_code}")
        ctx = {
            **_base_context(request, "rankings"),
            "detail": detail,
            "selected_quarter": detail["selected_quarter"],
            "selected_model": detail["model"],
            "company_quarters": [r["report_quarter"] for r in detail["history_rows"]],
        }
        return templates.TemplateResponse(request=request, name="company.html", context=ctx)

    @app.get("/simulate", response_class=HTMLResponse)
    def simulate_page(
        request: Request,
        code: str = Query(default="600011"),
        quarter: str = Query(default="2025Q2"),
        ocf_shock_rev_pct: float = Query(default=-20.0),
        rev_shock_pct: float = Query(default=0.0),
    ):
        rt = get_runtime()
        valid_codes = {c[0] for c in rt.companies}
        valid_quarters = {"2025Q1", "2025Q2", "2025Q3", "2025Q4"}
        clean_code = code.strip().zfill(6) if code.strip() else "600011"
        if clean_code not in valid_codes:
            clean_code = "600011"
        clean_quarter = quarter.strip().upper()
        if clean_quarter not in valid_quarters:
            clean_quarter = "2025Q4"

        error_msg = None
        result = None
        try:
            result = simulate_ocf_perturbation(
                stock_code=clean_code,
                quarter=clean_quarter,
                ocf_shock_rev_pct=ocf_shock_rev_pct,
                rev_shock_pct=rev_shock_pct,
            )
        except ValueError as exc:
            error_msg = str(exc)

        ctx = {
            **_base_context(request, "simulate"),
            "quarters_2025": ["2025Q1", "2025Q2", "2025Q3", "2025Q4"],
            "form_code": clean_code,
            "form_quarter": clean_quarter,
            "form_ocf_shock": ocf_shock_rev_pct,
            "form_rev_shock": rev_shock_pct,
            "result": result,
            "error_msg": error_msg,
            "companies_all": rt.companies,
        }
        return templates.TemplateResponse(request=request, name="simulate.html", context=ctx)

    @app.post("/simulate", response_class=HTMLResponse)
    def simulate_submit(
        request: Request,
        stock_code: str = Form(...),
        quarter: str = Form(...),
        ocf_shock_rev_pct: float = Form(default=-20.0),
        rev_shock_pct: float = Form(default=0.0),
    ):
        rt = get_runtime()
        error_msg = None
        result = None
        try:
            result = simulate_ocf_perturbation(
                stock_code=stock_code,
                quarter=quarter,
                ocf_shock_rev_pct=ocf_shock_rev_pct,
                rev_shock_pct=rev_shock_pct,
            )
        except ValueError as exc:
            error_msg = str(exc)

        ctx = {
            **_base_context(request, "simulate"),
            "quarters_2025": ["2025Q1", "2025Q2", "2025Q3", "2025Q4"],
            "form_code": stock_code.strip().zfill(6),
            "form_quarter": quarter,
            "form_ocf_shock": ocf_shock_rev_pct,
            "form_rev_shock": rev_shock_pct,
            "result": result,
            "error_msg": error_msg,
            "companies_all": rt.companies,
        }
        return templates.TemplateResponse(request=request, name="simulate.html", context=ctx)

    def batch_page(request: Request, settings: dict, result=None, error_msg=None):
        return templates.TemplateResponse(request=request, name="experiments.html", context={
            **_base_context(request, "experiments"), "settings": settings, "result": result,
            "error_msg": error_msg, "charts": experiment_charts(result) if result else None,
        })

    @app.get("/experiments", response_class=HTMLResponse)
    def experiments_page(request: Request, method: Literal["random", "grouped"] = "random"):
        return batch_page(request, BatchExperimentPayload(method=method).model_dump())

    @app.post("/experiments", response_class=HTMLResponse)
    def experiments_submit(
        request: Request, method: Literal["random", "grouped"] = Form("random"),
        repeats: int = Form(20, ge=1, le=100), seed: int = Form(42, ge=0, le=4294967295),
        shock_pct: float = Form(20, ge=0, le=80), group_model: Literal["pca", "ae_500"] = Form("ae_500"),
    ):
        settings = dict(method=method, repeats=repeats, seed=seed, shock_pct=shock_pct, group_model=group_model)
        try:
            result = run_batch_experiment(**settings)
        except ValueError as exc:
            return batch_page(request, settings, error_msg=str(exc))
        return batch_page(request, settings, result=result)

    @app.post("/api/experiments")
    def api_experiments(payload: BatchExperimentPayload):
        try:
            return JSONResponse(run_batch_experiment(**payload.model_dump()))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/charts/history/{stock_code}.png")
    def chart_history(stock_code: str, quarter: str = Query(default="")):
        try:
            png = render_history_png(stock_code.strip().zfill(6), quarter.strip().upper())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=png, media_type="image/png")

    @app.get("/charts/boxplot/{quarter}.png")
    def chart_boxplot(quarter: str, code: str = Query(default="")):
        try:
            png = render_boxplot_png(quarter.strip().upper(), code.strip().zfill(6) if code else "")
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=png, media_type="image/png")

    @app.get("/charts/heatmap.png")
    def chart_heatmap(model: str = Query(default="ae_500"), year: int = Query(default=2025)):
        png = render_heatmap_png(model=model, year=year)
        return Response(content=png, media_type="image/png")

    @app.get("/api/health")
    def api_health():
        init_db(db_path=resolve_db_path())
        rt = get_runtime()
        return JSONResponse(
            {
                "ok": True,
                "kpis": get_overview_stats(),
                "model": rt.status(),
            }
        )

    @app.get("/api/rankings")
    def api_rankings(quarter: str = Query(default="2025_ALL"), model: str = Query(default="ae_500")):
        return JSONResponse(get_rankings_view(quarter=quarter, model=model))

    @app.get("/api/companies/{stock_code}")
    def api_company(stock_code: str, quarter: str = Query(default="2025Q1"), model: str = Query(default="ae_500")):
        detail = get_company_detail(stock_code=stock_code, quarter=quarter, model=model)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Company {stock_code} not found")
        return JSONResponse(detail)

    @app.post("/api/simulate")
    def api_simulate(payload: SimulatePayload):
        try:
            res = simulate_ocf_perturbation(
                stock_code=payload.stock_code,
                quarter=payload.quarter,
                ocf_shock_rev_pct=payload.ocf_shock_rev_pct,
                rev_shock_pct=payload.rev_shock_pct,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(res)

    return app


app = create_app()


def _pick_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    """Return preferred_port if free, otherwise scan upward for an open TCP port."""
    for candidate in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def _open_browser_when_ready(host: str, port: int, url: str, timeout_sec: float = 15.0) -> None:
    """Wait until the local server accepts TCP connections, then open the default browser."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.15)


def main() -> int:
    import uvicorn

    env_port = os.environ.get("PORT")
    default_port = int(env_port) if env_port else 8080
    parser = argparse.ArgumentParser(description="Run PowerFin-AE FastAPI + Jinja2 web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default {default_port}).")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on startup.",
    )
    args = parser.parse_args()

    if env_port:
        port = args.port
    else:
        port = _pick_available_port(args.host, args.port)
        if port != args.port:
            print(f"[Notice] Port {args.port} is busy; automatically switching to free port {port}.")

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{display_host}:{port}"
    auto_open = not args.no_browser and not env_port and not os.environ.get("CI")
    if auto_open:
        print(f"PowerFin-AE running at: {url} (opening browser automatically...)")
        threading.Thread(
            target=_open_browser_when_ready,
            args=(display_host, port, url),
            daemon=True,
        ).start()
    else:
        print(f"PowerFin-AE running at: {url}")
    uvicorn.run(app, host=args.host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
