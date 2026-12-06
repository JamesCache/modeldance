"""FastAPI dashboard server."""
from __future__ import annotations
import json, math
from dataclasses import asdict
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from .simulate import run_simulation

STATIC = Path(__file__).parent / "static"


def _clean(o):
    if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def create_app(n_tasks: int = 12000, seed: int = 42) -> FastAPI:
    app = FastAPI(title="Inference Economics")
    state: dict = {}

    def load(n, s):
        state.clear()
        state.update(run_simulation(n, s))

    load(n_tasks, seed)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text()

    @app.get("/api/summary")
    def summary():
        return JSONResponse(_clean({k: v for k, v in state.items() if k != "ledger"}))

    @app.get("/api/ledger")
    def ledger(policy: str | None = None, task_type: str | None = None,
               offset: int = 0, limit: int = Query(50, le=500)):
        rows = [r for r in state["ledger"].rows
                if (not policy or r.policy == policy) and (not task_type or r.task_type == task_type)]
        return {"total": len(rows), "offset": offset, "rows": [asdict(r) for r in rows[offset:offset + limit]]}

    @app.post("/api/simulate")
    def simulate(tasks: int = Query(12000, ge=100, le=100000), seed: int = 42):
        load(tasks, seed)
        return {"ok": True, "n_tasks": tasks, "seed": seed}

    return app
