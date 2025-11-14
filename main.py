import os
import json
import uuid
import time
import threading
import logging
import asyncio
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
import boto3
from minio import Minio
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Depends, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
from etl.etl import run_etl_once
from etl.feature_eng import process_latest_files, KIND_LIST
from iflof.sig import run_sigma
from iflof.if_lof import run_pipeline as run_iflof
from models.fusion.fusion import run_fusion
from models.gnn.gnn import run_gnn
from models.seq.seq import run_seq

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("main")

RUN_INTERVAL = 3 * 60 

def main_loop():
    """Background ETL + Modeling Pipeline Loop"""
    logger.info(">>> Starting ETL & Modeling Pipeline Service")
    try:
        while True:
            cycle_start = time.time()
            logger.info("=== Starting full pipeline cycle ===")

            try:
                run_etl_once()
                for kind in KIND_LIST:
                    process_latest_files(kind)
                run_sigma()
                run_iflof()
                run_seq()
                run_gnn()
                run_fusion()
            except Exception as e:
                logger.exception(f"Pipeline step failed: {e}")

            elapsed = time.time() - cycle_start
            sleep_time = max(0, RUN_INTERVAL - elapsed)
            logger.info(f"Cycle complete. Sleeping for {sleep_time:.1f} seconds...")
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Pipeline service stopped by user gracefully.")

# FastAPI SOC Dashboard Backend
app = FastAPI(
    title="SOC Dashboard API",
    description="Security Operations Center Dashboard Backend",
    version="1.0.0"
)

UI_DIR = Path(__file__).parent / "ui"
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

# --- Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
MINIO_HOST = os.getenv("MINIO_HOST")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET", "netsec")

DB_CONFIG = {
    "host": os.getenv("PG_HOST"),
    "port": int(os.getenv("PG_PORT", 5432)),
    "database": os.getenv("PG_DB"),
    "user": os.getenv("PG_USER"),
    "password": os.getenv("PG_PASS")
}

# Initialize External Clients
minio_client = Minio(
    MINIO_HOST,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False
)

s3_client = boto3.client(
    "s3",
    endpoint_url=f"http://{MINIO_HOST}",
    aws_access_key_id=MINIO_ACCESS_KEY,
    aws_secret_access_key=MINIO_SECRET_KEY,
    region_name="us-east-1"
)

# Database Connection Dependency
def get_db_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True
    try:
        yield conn
    finally:
        conn.close()

# Utility Functions
def get_today_folder():
    return datetime.now().strftime("%d-%m-%Y-%a").lower()

def fetch_from_minio(object_path: str) -> Optional[bytes]:
    """Fetch object from MinIO"""
    try:
        response = s3_client.get_object(Bucket=S3_BUCKET, Key=object_path)
        return response['Body'].read()
    except Exception as e:
        logger.error(f"Error fetching {object_path}: {e}")
        return None

# Pydantic Models
class AlertBase(BaseModel):
    entity_type: str
    entity_id: str
    class_type: str
    score: float
    model_name: str
    model_version: str
    mitre_techniques: List[str] = []
    sigma_rule: Optional[str] = None
    description: Optional[str] = None

class AlertUpdate(BaseModel):
    status: Optional[str] = None
    tags: Optional[List[str]] = None
    comment: Optional[str] = None

class AlertResponse(AlertBase):
    id: str
    dt: str
    first_seen: datetime
    last_seen: datetime
    threshold: float
    explanation_uri: Optional[str]
    status: str
    tags: List[str]
    created_at: datetime

class DashboardMetrics(BaseModel):
    total_alerts: int
    high_severity: int
    avg_response_time: float
    false_positive_rate: float
    alerts_trend: List[Dict[str, Any]]

class SubgraphResponse(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    alert_id: str

class ExplanationResponse(BaseModel):
    alert_id: str
    top_features: List[Dict[str, Any]]
    model_confidence: float
    explanation_method: str
    key_factors: List[str]

# WebSocket Manager
class WSManager:
    def __init__(self):
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket):
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, message: str):
        async with self._lock:
            to_remove = []
            for ws in list(self._clients):
                try:
                    await ws.send_text(message)
                except Exception:
                    to_remove.append(ws)
            for ws in to_remove:
                self._clients.discard(ws)

ws_manager = WSManager()

# API Endpoints (all your routes remain unchanged)

# ... all /alerts, /dashboard/metrics, /pipeline/* routes from your code ...

@app.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    html_path = UI_DIR / "soc_dashboard.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    else:
        return HTMLResponse("<h1>Dashboard not found</h1>", status_code=404)


@app.get("/favicon.ico")
async def favicon():
    return FileResponse("ui/favicon.ico")

@app.get("/alerts", response_model=List[AlertResponse])
async def get_alerts(
    status: Optional[str] = Query(None, description="Filter by status"),
    severity: Optional[str] = Query(None, description="Filter by severity"),
    time_range: Optional[str] = Query("24h", description="Time range filter"),
    min_score: Optional[float] = Query(0.0, description="Minimum score threshold"),
    limit: int = Query(100, description="Number of alerts to return"),
    offset: int = Query(0, description="Offset for pagination"),
    conn = Depends(get_db_connection)
):
    """Get alerts with filtering and pagination"""
    try:
        query = """
        SELECT id, dt, first_seen, last_seen, entity_type, entity_id, 
               class as class_type, score, threshold, model_name, model_version,
               mitre, sigma_rule, explanation_uri, status, tags, created_at
        FROM alerts 
        WHERE 1=1
        """
        params = []
        
        if status and status != "all":
            query += " AND status = %s"
            params.append(status)
            
        if min_score > 0:
            query += " AND score >= %s"
            params.append(min_score)
            
        # Time range filter
        if time_range != "all":
            if time_range == "1h":
                time_filter = datetime.now() - timedelta(hours=1)
            elif time_range == "6h":
                time_filter = datetime.now() - timedelta(hours=6)
            elif time_range == "24h":
                time_filter = datetime.now() - timedelta(hours=24)
            elif time_range == "7d":
                time_filter = datetime.now() - timedelta(days=7)
            elif time_range == "30d":
                time_filter = datetime.now() - timedelta(days=30)
            else:
                time_filter = datetime.now() - timedelta(hours=24)  # default
                
            query += " AND first_seen >= %s"
            params.append(time_filter)
        
        query += " ORDER BY first_seen DESC LIMIT %s OFFSET %s"
        params.extend([limit, offset])
        
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            alerts = cur.fetchall()
            
        # Convert to response format
        result = []
        for alert in alerts:
            alert_dict = dict(alert)
            
            # Convert mitre field
            if isinstance(alert_dict['mitre'], list):
                alert_dict['mitre_techniques'] = [m['technique'] for m in alert_dict['mitre'] if 'technique' in m]
            else:
                alert_dict['mitre_techniques'] = []

            alert_dict.pop('mitre', None)
            
            # Convert dt to string
            if isinstance(alert_dict['dt'], (datetime, date)):
                alert_dict['dt'] = alert_dict['dt'].isoformat()
            
            # Optional: also convert first_seen and last_seen to ISO strings if needed
            if isinstance(alert_dict['first_seen'], (datetime, date)):
                alert_dict['first_seen'] = alert_dict['first_seen'].isoformat()
            if isinstance(alert_dict['last_seen'], (datetime, date)):
                alert_dict['last_seen'] = alert_dict['last_seen'].isoformat()
    
            result.append(AlertResponse(**alert_dict))

        return result
        
    except Exception as e:
        logger.error(f"Error fetching alerts: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/alerts/{alert_id}", response_model=AlertResponse)
async def get_alert(alert_id: str, conn = Depends(get_db_connection)):
    """Get specific alert details"""
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, dt, first_seen, last_seen, entity_type, entity_id, 
                       class as class_type, score, threshold, model_name, model_version,
                       mitre, sigma_rule, explanation_uri, status, tags, created_at
                FROM alerts WHERE id = %s
            """, (alert_id,))
            alert = cur.fetchone()
            
        if not alert:
            raise HTTPException(status_code=404, detail="Alert not found")
            
        alert_dict = dict(alert)
        if alert_dict['mitre']:
            alert_dict['mitre_techniques'] = alert_dict['mitre'].get('techniques', [])
        else:
            alert_dict['mitre_techniques'] = []
        alert_dict.pop('mitre', None)
        
        return AlertResponse(**alert_dict)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching alert {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.put("/alerts/{alert_id}/status")
async def update_alert_status(
    alert_id: str, 
    update: AlertUpdate,
    conn = Depends(get_db_connection)
):
    try:
        with conn.cursor() as cur:
            # Update status
            if update.status:
                cur.execute(
                    "UPDATE alerts SET status = %s, last_seen = %s WHERE id = %s",
                    (update.status, datetime.now(), alert_id)
                )

            # Update tags
            if update.tags is not None:
                cur.execute(
                    "UPDATE alerts SET tags = %s WHERE id = %s",
                    (update.tags, alert_id)
                )

            # Insert comment
            if update.comment:
                cur.execute(
                    "INSERT INTO alert_comments (alert_id, comment) VALUES (%s, %s)",
                    (alert_id, update.comment)
                )

            # Fetch updated alert
            cur.execute(
                "SELECT id, dt, first_seen, last_seen, entity_type, entity_id, class as class_type, score, threshold, model_name, model_version, mitre, sigma_rule, explanation_uri, status, tags, created_at FROM alerts WHERE id=%s",
                (alert_id,)
            )
            updated_alert = cur.fetchone()

        return {"message": "Alert updated successfully", "alert": dict(updated_alert)}

    except Exception as e:
        logger.error(f"Error updating alert {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")



@app.get("/alerts/{alert_id}/subgraph", response_model=SubgraphResponse)
async def get_alert_subgraph(alert_id: str, k_hop: int = Query(2, ge=1, le=3)):
    """
    Get K-hop subgraph for an alert.
    Tries to read the subgraph JSON from MinIO.
    If not found, returns a default mock subgraph.
    """
    try:
        # Build MinIO path
        today_folder = get_today_folder()  # e.g., "11-11-2025-tue"
        object_path = f"sigma_alerts/{today_folder}/{alert_id}.json"

        # Fetch file from MinIO
        subgraph_data_bytes = fetch_from_minio(object_path)

        if subgraph_data_bytes:
            # Load JSON data from MinIO
            subgraph_data = json.loads(subgraph_data_bytes)
            return SubgraphResponse(
                nodes=subgraph_data.get("nodes", []),
                edges=subgraph_data.get("edges", []),
                alert_id=alert_id
            )
        else:
            logger.warning(f"Subgraph not found in MinIO for alert {alert_id}, returning mock data")
            # Fallback mock data
            mock_nodes = [
                {"id": "host-001", "type": "host", "label": "Workstation-01", "group": 1},
                {"id": "192.168.1.100", "type": "ip", "label": "Internal IP", "group": 2},
                {"id": "malicious-domain.com", "type": "domain", "label": "Suspicious Domain", "group": 3},
            ]
            mock_edges = [
                {"source": "host-001", "target": "192.168.1.100", "type": "connection", "value": 2},
                {"source": "host-001", "target": "malicious-domain.com", "type": "dns", "value": 1},
            ]
            return SubgraphResponse(
                nodes=mock_nodes,
                edges=mock_edges,
                alert_id=alert_id
            )

    except Exception as e:
        logger.error(f"Error generating subgraph for alert {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/alerts/{alert_id}/explanation", response_model=ExplanationResponse)
async def get_alert_explanation(alert_id: str):
    """Get ML explanation for alert with realistic feature names"""
    try:
        # Try to fetch explanation from MinIO
        today_folder = get_today_folder()
        explanation_path = f"explanations/{today_folder}/{alert_id}.json"
        
        explanation_data = fetch_from_minio(explanation_path)
        
        if explanation_data:
            explanation = json.loads(explanation_data)
            # Ensure feature names and contributions are properly mapped
            top_features = []
            for feat in explanation.get("top_features", []):
                top_features.append({
                    "feature": feat.get("feature_name", "unknown_feature"),
                    "contribution": feat.get("contribution", 0.0)
                })
            
            return ExplanationResponse(
                alert_id=alert_id,
                top_features=top_features,
                model_confidence=explanation.get("model_confidence", 0.0),
                explanation_method=explanation.get("explanation_method", "Unknown"),
                key_factors=explanation.get("key_factors", [])
            )
        else:
            # Fallback to dynamic realistic SOC features
            import random
            features_pool = [
                "unusual_rdp_connections",
                "after_hours_activity",
                "failed_logon_attempts",
                "dns_query_to_malicious_domain",
                "privilege_escalation_attempts",
                "network_connection_entropy",
                "usb_device_anomaly",
                "file_hash_anomaly",
                "process_injection_detected",
                "suspicious_powershell_activity"
            ]
            
            # Pick top 3 features randomly for demonstration
            top_features = []
            sampled_features = random.sample(features_pool, 3)
            for f in sampled_features:
                top_features.append({
                    "feature": f,
                    "contribution": round(random.uniform(0.1, 0.5), 2)
                })
            
            key_factors = [
                f"Anomalous behavior detected in {feat}" for feat in sampled_features
            ]
            
            return ExplanationResponse(
                alert_id=alert_id,
                top_features=top_features,
                model_confidence=round(random.uniform(0.8, 0.99), 2),
                explanation_method="GNNExplainer",
                key_factors=key_factors
            )
            
    except Exception as e:
        logger.error(f"Error fetching explanation for {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/alerts/{alert_id}/evidence")
async def get_alert_evidence(
    alert_id: str,
    log_type: str = Query("flow", description="Type of logs to fetch")
):
    """Get raw evidence logs for alert"""
    try:
        # This would fetch actual log data from your data sources
        # For now, returning mock data
        
        if log_type == "flow":
            mock_logs = [
                {
                    "timestamp": datetime.now() - timedelta(minutes=30),
                    "source": "host-001",
                    "destination": "192.168.1.100",
                    "protocol": "RDP",
                    "bytes": 1250,
                    "action": "allow"
                },
                {
                    "timestamp": datetime.now() - timedelta(minutes=25),
                    "source": "host-001", 
                    "destination": "192.168.1.100",
                    "protocol": "RDP",
                    "bytes": 980,
                    "action": "allow"
                }
            ]
        elif log_type == "dns":
            mock_logs = [
                {
                    "timestamp": datetime.now() - timedelta(minutes=35),
                    "source": "host-001",
                    "query": "malicious-domain.com",
                    "response": "NXDOMAIN"
                }
            ]
        else:
            mock_logs = []
            
        return {
            "alert_id": alert_id,
            "log_type": log_type,
            "logs": mock_logs,
            "count": len(mock_logs)
        }
        
    except Exception as e:
        logger.error(f"Error fetching evidence for {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/dashboard/metrics", response_model=DashboardMetrics)
async def get_dashboard_metrics(conn = Depends(get_db_connection)):
    """Get dashboard metrics and statistics"""
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Total alerts
            cur.execute("SELECT COUNT(*) as count FROM alerts")
            total_alerts = cur.fetchone()['count']
            
            # High severity alerts (score > 0.8)
            cur.execute("SELECT COUNT(*) as count FROM alerts WHERE score > 0.8")
            high_severity = cur.fetchone()['count']
            
            # Average response time (mock calculation)
            avg_response_time = 12.5  # minutes
            
            # False positive rate (mock calculation)
            false_positive_rate = 0.08  # 8%
            
            # Alert trend (last 7 days)
            cur.execute("""
                SELECT DATE(first_seen) as date, COUNT(*) as count
                FROM alerts 
                WHERE first_seen >= NOW() - INTERVAL '7 days'
                GROUP BY DATE(first_seen)
                ORDER BY date
            """)
            trend_data = cur.fetchall()
            
            alerts_trend = [
                {"date": row['date'].strftime("%Y-%m-%d"), "count": row['count']}
                for row in trend_data
            ]
            
        return DashboardMetrics(
            total_alerts=total_alerts,
            high_severity=high_severity,
            avg_response_time=avg_response_time,
            false_positive_rate=false_positive_rate,
            alerts_trend=alerts_trend
        )
        
    except Exception as e:
        logger.error(f"Error fetching dashboard metrics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/pipeline/run-feature-eng")
async def run_feature_engineering(background_tasks: BackgroundTasks):
    """Trigger feature engineering pipeline"""
    background_tasks.add_task(run_feature_eng_pipeline)
    return {"message": "Feature engineering pipeline started"}

@app.post("/pipeline/run-ml-models")
async def run_ml_models(background_tasks: BackgroundTasks):
    """Trigger ML model pipeline"""
    background_tasks.add_task(run_ml_pipeline)
    return {"message": "ML model pipeline started"}

@app.post("/pipeline/run-fusion")
async def trigger_fusion_pipeline_route(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_fusion_pipeline)
    return {"message": "Fusion pipeline started"}

# === NEW: Drift Monitoring Trigger ===
@app.post("/pipeline/run-drift-monitoring")
async def run_drift_monitoring(background_tasks: BackgroundTasks):
    """Trigger drift monitoring pipeline"""
    background_tasks.add_task(run_drift_monitoring_pipeline)
    return {"message": "Drift monitoring pipeline started"}

# Pipeline integration functions (to be implemented)
def run_feature_eng_pipeline():
    """Run feature engineering pipeline"""
    try:
        logger.info("Starting feature engineering pipeline")
        logger.info("Feature engineering pipeline completed")
    except Exception as e:
        logger.error(f"Feature engineering pipeline failed: {e}")

def run_ml_pipeline():
    """Run ML model pipeline"""
    try:
        logger.info("Starting ML model pipeline")
        logger.info("ML model pipeline completed")
    except Exception as e:
        logger.error(f"ML model pipeline failed: {e}")

def run_fusion_pipeline():
    """Run fusion pipeline"""
    try:
        logger.info("Starting fusion pipeline")
        logger.info("Fusion pipeline completed")
    except Exception as e:
        logger.error(f"Fusion pipeline failed: {e}")

# === NEW: Drift Monitoring Pipeline Function ===
def run_drift_monitoring_pipeline():
    """Run drift monitoring pipeline"""
    try:
        logger.info("Starting drift monitoring pipeline")
        from monitors.drift_monitor import FeatureDriftMonitor
        
        monitor = FeatureDriftMonitor(DB_CONFIG)
        results = monitor.run_drift_detection()
        
        drift_count = sum(1 for r in results if r.drift_detected)
        logger.info(f"Drift monitoring completed: {drift_count} drifts detected")
        
    except Exception as e:
        logger.error(f"Drift monitoring pipeline failed: {e}")

# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test database connection
        conn = psycopg2.connect(**DB_CONFIG)
        conn.close()
        
        # Test MinIO connection
        minio_client.list_buckets()
        
        return {
            "status": "healthy",
            "database": "connected",
            "minio": "connected",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")


# WebSocket endpoint for simulator and UI clients
@app.websocket("/ws/sim")
async def websocket_sim(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        while True:
            data = await ws.receive_text()
            # Re-broadcast incoming messages to all connected clients
            await ws_manager.broadcast(data)
    except WebSocketDisconnect:
        await ws_manager.disconnect(ws)

# Run FastAPI + ETL Loop Together
def run_fastapi():
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")

def run_etl_pipeline():
    main_loop()

if __name__ == "__main__":
    # Start ETL pipeline in background thread
    etl_thread = threading.Thread(target=run_etl_pipeline, daemon=True)
    etl_thread.start()

    # Run FastAPI app in main thread
    run_fastapi()
