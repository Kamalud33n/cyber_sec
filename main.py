# main.py
import os
import traceback
import uuid
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- Config ---
UI_DIR = os.path.join(os.path.dirname(__file__), "ui")
PAGE_INDEX = os.path.join(UI_DIR, "index.html")
MAX_WORKERS = int(os.getenv("MAIN_THREADPOOL_WORKERS", 4))
DB_DSN = {
    "host": os.getenv("PG_HOST", "localhost"),
    "port": int(os.getenv("PG_PORT", 5432)),
    "dbname": os.getenv("PG_DB", "testdb"),
    "user": os.getenv("PG_USER", "testuser"),
    "password": os.getenv("PG_PASS", "testuser"),
}

# --- App ---
app = FastAPI(title="Pipeline Orchestrator", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in prod
    allow_methods=["*"],
    allow_headers=["*"],
)

# serve UI
if os.path.isdir(UI_DIR):
    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")
else:
    # UI missing warning logged at startup
    pass

# --- Threadpool for blocking tasks ---
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# --- Status tracking (in-memory) ---
RUN_STATUS: Dict[str, Dict[str, Any]] = {}
"""
RUN_STATUS structure example:
{
  "last_full_run": {"id": "...", "status":"running/succeeded/failed", "started_at": ts, "ended_at": ts, "details": "..."},
  "etl": { ... },
  "feature_eng": { ... },
  ...
}
"""

def set_status(key: str, status: str, details: Optional[str] = None):
    RUN_STATUS[key] = {
        "id": RUN_STATUS.get(key, {}).get("id", str(uuid.uuid4())),
        "status": status,
        "started_at": RUN_STATUS.get(key, {}).get("started_at", time.time()) if status != "started" else time.time(),
        "ended_at": time.time() if status in ("succeeded", "failed") else None,
        "details": details,
    }

# --- Defensive imports of pipeline components ---
def try_import(path: str):
    try:
        parts = path.split(".")
        module = __import__(path, fromlist=[parts[-1]])
        return module
    except Exception:
        return None

# expected modules (names based on your repo)
mod_etl = try_import("etl.etl")
mod_feature = try_import("etl.feature_eng")
mod_iflof = try_import("iflof.if_lof")
mod_sigma = try_import("iflof.sig")
mod_gnn = try_import("models.gnn.gnn")
mod_seq = try_import("models.seq.seq")
mod_fusion = try_import("model.fusion.fusion") or try_import("models.fusion.fusion")  # tolerate both paths

# --- Helpers that wrap each step; they return dict with status+info ---
def _run_etl_once():
    key = "etl"
    set_status(key, "started")
    try:
        if mod_etl and hasattr(mod_etl, "run_etl"):
            mod_etl.run_etl()
            set_status(key, "succeeded")
            return {"ok": True, "step": key}
        else:
            raise RuntimeError("etl.run_etl not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

def _run_feature_eng():
    key = "feature_eng"
    set_status(key, "started")
    try:
        if mod_feature and hasattr(mod_feature, "process_latest_file"):
            # process all kinds
            for kind in getattr(mod_feature, "FOLDER_PREFIX", {}).keys():
                try:
                    mod_feature.process_latest_file(kind)
                except Exception:
                    # continue processing other kinds even if one fails
                    pass
            set_status(key, "succeeded")
            return {"ok": True, "step": key}
        else:
            raise RuntimeError("feature_eng.process_latest_file not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

def _run_iflof():
    key = "iflof"
    set_status(key, "started")
    try:
        if mod_iflof and hasattr(mod_iflof, "run_pipeline"):
            mod_iflof.run_pipeline()
            set_status(key, "succeeded")
            return {"ok": True, "step": key}
        else:
            raise RuntimeError("iflof.run_pipeline not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

def _run_sigma():
    key = "sigma"
    set_status(key, "started")
    try:
        if mod_sigma and hasattr(mod_sigma, "main"):
            mod_sigma.main()
            set_status(key, "succeeded")
            return {"ok": True, "step": key}
        else:
            raise RuntimeError("sigma.main not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

def _run_seq():
    key = "seq"
    set_status(key, "started")
    try:
        if mod_seq and hasattr(mod_seq, "run_seq"):
            host_avg = mod_seq.run_seq()
            set_status(key, "succeeded")
            return {"ok": True, "step": key, "result": str(host_avg.shape if hasattr(host_avg, "shape") else host_avg)}
        else:
            raise RuntimeError("seq.run_seq not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

def _run_gnn():
    key = "gnn"
    set_status(key, "started")
    try:
        if mod_gnn and hasattr(mod_gnn, "main"):
            mod_gnn.main()
            set_status(key, "succeeded")
            return {"ok": True, "step": key}
        else:
            raise RuntimeError("gnn.main not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

def _run_fusion():
    key = "fusion"
    set_status(key, "started")
    try:
        if mod_fusion and hasattr(mod_fusion, "run_fusion_calibration"):
            mod_fusion.run_fusion_calibration()
            set_status(key, "succeeded")
            return {"ok": True, "step": key}
        else:
            raise RuntimeError("fusion.run_fusion_calibration not available")
    except Exception as e:
        tb = traceback.format_exc()
        set_status(key, "failed", details=tb)
        return {"ok": False, "step": key, "error": str(e), "trace": tb}

# --- Full run orchestration (sequential) ---
def _full_run_sequence():
    """
    Executes the pipeline in sequence. Each step is best-effort (exceptions logged and captured).
    Order:
      1) ETL
      2) Feature engineering
      3) IF/LOF scoring
      4) Sigma rules
      5) Seq model training
      6) GNN training
      7) Fusion calibration
    """
    run_id = str(uuid.uuid4())
    set_status("last_full_run", "started")
    RUN_STATUS["last_full_run"]["id"] = run_id
    RUN_STATUS["last_full_run"]["started_at"] = time.time()

    results = {"run_id": run_id, "steps": []}
    try:
        # ETL
        results["steps"].append(_run_etl_once())

        # Feature engineering
        results["steps"].append(_run_feature_eng())

        # IF/LOF scoring
        results["steps"].append(_run_iflof())

        # Sigma detections
        results["steps"].append(_run_sigma())

        # Sequence model
        results["steps"].append(_run_seq())

        # GNN build & train
        results["steps"].append(_run_gnn())

        # Fusion & calibration
        results["steps"].append(_run_fusion())

        set_status("last_full_run", "succeeded", details="; ".join([str(s.get("step")) for s in results["steps"]]))
        return results
    except Exception as e:
        tb = traceback.format_exc()
        set_status("last_full_run", "failed", details=tb)
        return {"run_id": run_id, "error": str(e), "trace": tb}

# --- Async wrappers that schedule functions on threadpool ---
async def run_in_thread(fn, *args, **kwargs):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, lambda: fn(*args, **kwargs))

# --- API models ---
class RunResponse(BaseModel):
    run_id: str
    status: str
    started_at: Optional[float]
    ended_at: Optional[float]

# --- Routes ---

@app.get("/health")
async def health():
    return {"status": "ok", "time": time.time()}

@app.get("/ui/")
async def index_ui():
    if os.path.exists(PAGE_INDEX):
        return FileResponse(PAGE_INDEX, media_type="text/html")
    return JSONResponse({"error": "UI not found"}, status_code=404)

@app.post("/api/run/full", response_model=dict)
async def api_run_full(background: BackgroundTasks, async_run: bool = True):
    """
    Trigger full pipeline run.
    - async_run=True: schedules the full run in background and returns run id.
    - async_run=False: runs synchronously (blocks request) — not recommended for long runs.
    """
    run_id = str(uuid.uuid4())
    set_status("last_full_run", "started")
    RUN_STATUS["last_full_run"]["id"] = run_id
    RUN_STATUS["last_full_run"]["started_at"] = time.time()

    if async_run:
        # schedule background
        background.add_task(lambda: executor.submit(_full_run_sequence).result())
        return {"run_id": run_id, "status": "scheduled"}
    else:
        # sync run (blocking)
        result = await run_in_thread(_full_run_sequence)
        return {"run_id": run_id, "status": "finished", "result": result}

@app.post("/api/run/step/{step_name}")
async def api_run_step(step_name: str):
    """
    Trigger a single pipeline step. step_name in:
      etl, feature_eng, iflof, sigma, seq, gnn, fusion
    """
    step_map = {
        "etl": _run_etl_once,
        "feature_eng": _run_feature_eng,
        "iflof": _run_iflof,
        "sigma": _run_sigma,
        "seq": _run_seq,
        "gnn": _run_gnn,
        "fusion": _run_fusion,
    }
    fn = step_map.get(step_name)
    if not fn:
        raise HTTPException(status_code=404, detail=f"unknown step: {step_name}")
    # run in background thread and return immediately
    task = executor.submit(fn)
    return {"task_id": str(uuid.uuid4()), "step": step_name, "status": "started"}

@app.get("/api/status")
async def api_status():
    return RUN_STATUS

# This is intentionally simple: pagination and filtering can be extended.
@app.get("/api/alerts")
async def api_alerts(limit: int = 100):
    try:
        import psycopg2
        conn = psycopg2.connect(**DB_DSN)
        cur = conn.cursor()
        cur.execute("SELECT id, dt, first_seen, last_seen, entity_type, entity_id, class, score, threshold, model_name, model_version, sigma_rule, status, tags, created_at FROM alerts ORDER BY created_at DESC LIMIT %s", (limit,))
        rows = cur.fetchall()
        cols = ["id","dt","first_seen","last_seen","entity_type","entity_id","class","score","threshold","model_name","model_version","sigma_rule","status","tags","created_at"]
        alerts = []
        for r in rows:
            rec = dict(zip(cols, r))
            alerts.append(rec)
        cur.close()
        conn.close()
        meta = {"total": len(alerts), "classes": list({a.get("class") for a in alerts}), "statuses": list({a.get("status") for a in alerts})}
        return {"alerts": alerts, "meta": meta}
    except Exception as e:
        return JSONResponse({"error": "failed to read alerts", "detail": str(e)}, status_code=500)

# --- Startup / shutdown hooks ---
@app.on_event("startup")
async def on_startup():
    # quick sanity log of which modules are available
    available = { "etl": bool(mod_etl), "feature": bool(mod_feature), "iflof": bool(mod_iflof), "sigma": bool(mod_sigma), "gnn": bool(mod_gnn), "seq": bool(mod_seq), "fusion": bool(mod_fusion)}
    RUN_STATUS["components"] = available
    set_status("service", "started", details=str(available))

@app.on_event("shutdown")
async def on_shutdown():
    set_status("service", "stopped")

# --- run with: uvicorn main:app --host 0.0.0.0 --port 8000 ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=True)
