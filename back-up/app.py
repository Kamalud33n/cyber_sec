# main.py - Refactored SOC Dashboard Backend
import os
import sys
import logging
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

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Load environment
load_dotenv()

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("soc_dashboard")

# Initialize FastAPI
app = FastAPI(
    title="SOC Dashboard API",
    description="Security Operations Center Dashboard Backend",
    version="1.0.0"
)

# UI directory
UI_DIR = Path(__file__).parent / "ui"
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

# CORS middleware (restrict origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MinIO / S3 configuration
MINIO_HOST = os.getenv("MINIO_HOST")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET", "netsec")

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

# Database configuration
DB_CONFIG = {
    "host": os.getenv("PG_HOST"),
    "port": int(os.getenv("PG_PORT", 5432)),
    "database": os.getenv("PG_DB"),
    "user": os.getenv("PG_USER"),
    "password": os.getenv("PG_PASS")
}

# Add GNN script folder to Python path
GNN_PATH = Path("/home/glaston/Downloads/finlaz (2)/finlaz/models/gnn")
sys.path.append(str(GNN_PATH.resolve()))
import gnn  # gnn.py with run_gnn_for_alert(alert_id)

# ----------------- Pydantic Models -----------------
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

class FeatureExplanation(BaseModel):
    feature: str
    weight: float

class ExplanationResponse(BaseModel):
    alert_id: str
    top_features: List[FeatureExplanation]
    model_confidence: float
    explanation_method: str
    key_factors: List[str]

# ----------------- Database Dependency -----------------
def get_db_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True
    try:
        yield conn
    finally:
        conn.close()

# ----------------- Utility Functions -----------------
def get_today_folder() -> str:
    return datetime.now().strftime("%d-%m-%Y-%a").lower()

def fetch_from_minio(object_path: str) -> Optional[bytes]:
    try:
        response = s3_client.get_object(Bucket=S3_BUCKET, Key=object_path)
        return response['Body'].read()
    except Exception as e:
        logger.error(f"Error fetching {object_path}: {e}")
        return None

def standardize_mitre(mitre_field: Any) -> List[str]:
    """Convert mitre DB field to list of techniques"""
    if not mitre_field:
        return []
    if isinstance(mitre_field, list):
        return [m.get("technique") for m in mitre_field if "technique" in m]
    if isinstance(mitre_field, dict) and "techniques" in mitre_field:
        return mitre_field["techniques"]
    return []

# ----------------- Enhanced Explanation Cache -----------------
explanation_cache = {}

def get_cached_explanation(alert_id: str) -> Optional[dict]:
    """Get cached explanation with TTL of 5 minutes"""
    if alert_id in explanation_cache:
        cached_time, explanation = explanation_cache[alert_id]
        if (datetime.now() - cached_time).total_seconds() < 300:  # 5 minutes TTL
            return explanation
        else:
            del explanation_cache[alert_id]
    return None

def cache_explanation(alert_id: str, explanation: dict):
    """Cache explanation with timestamp"""
    explanation_cache[alert_id] = (datetime.now(), explanation)

# ----------------- API Endpoints -----------------
@app.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    html_path = UI_DIR / "soc_dashboard.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>Dashboard not found</h1>", status_code=404)

@app.get("/favicon.ico")
async def favicon():
    return FileResponse(UI_DIR / "favicon.ico")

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
        alert_dict['mitre_techniques'] = standardize_mitre(alert_dict.get('mitre'))
        alert_dict.pop('mitre', None)
        for dt_field in ["dt", "first_seen", "last_seen"]:
            if isinstance(alert_dict.get(dt_field), (datetime, date)):
                alert_dict[dt_field] = alert_dict[dt_field].isoformat()
        return AlertResponse(**alert_dict)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching alert {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.put("/alerts/{alert_id}/status")
async def update_alert_status(alert_id: str, update: AlertUpdate, conn = Depends(get_db_connection)):
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if update.status:
                cur.execute("UPDATE alerts SET status=%s, last_seen=%s WHERE id=%s",
                            (update.status, datetime.now(), alert_id))
            if update.tags is not None:
                cur.execute("UPDATE alerts SET tags=%s WHERE id=%s", (update.tags, alert_id))
            if update.comment:
                cur.execute("INSERT INTO alert_comments (alert_id, comment) VALUES (%s, %s)",
                            (alert_id, update.comment))
            cur.execute("SELECT * FROM alerts WHERE id=%s", (alert_id,))
            updated_alert = cur.fetchone()
        return {"message": "Alert updated successfully", "alert": updated_alert}
    except Exception as e:
        logger.error(f"Error updating alert {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/alerts/{alert_id}/subgraph", response_model=SubgraphResponse)
async def get_alert_subgraph(alert_id: str, k_hop: int = Query(2, ge=1, le=3)):
    try:
        mock_nodes = [
            {"id": "host-001", "type": "host", "label": "Workstation-01", "group": 1},
            {"id": "192.168.1.100", "type": "ip", "label": "Internal IP", "group": 2},
            {"id": "malicious-domain.com", "type": "domain", "label": "Suspicious Domain", "group": 3},
        ]
        mock_edges = [
            {"source": "host-001", "target": "192.168.1.100", "type": "connection", "value": 2},
            {"source": "host-001", "target": "malicious-domain.com", "type": "dns", "value": 1},
        ]
        return SubgraphResponse(nodes=mock_nodes, edges=mock_edges, alert_id=alert_id)
    except Exception as e:
        logger.error(f"Error generating subgraph for {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/alerts/{alert_id}/explanation", response_model=ExplanationResponse)
async def get_alert_explanation(alert_id: str):
    """Get enhanced explanation with human-readable features and weights"""
    try:
        # Check cache first
        cached_explanation = get_cached_explanation(alert_id)
        if cached_explanation:
            logger.info(f"Returning cached explanation for alert {alert_id}")
            return ExplanationResponse(**cached_explanation)
        
        # Fetch from GNN
        explanation_json = gnn.run_gnn_for_alert(alert_id)
        
        # Cache the result
        cache_explanation(alert_id, explanation_json)
        
        return ExplanationResponse(**explanation_json)
        
    except Exception as e:
        logger.error(f"Error fetching explanation for {alert_id}: {e}")
        # Return fallback explanation
        fallback_explanation = {
            "alert_id": alert_id,
            "top_features": [
                {"feature": "unusual_rdp_connections", "weight": 45.0},
                {"feature": "after_hours_activity", "weight": 32.0},
                {"feature": "failed_logons", "weight": 15.0}
            ],
            "model_confidence": 0.75,
            "explanation_method": "Fallback Pattern Detection",
            "key_factors": ["unusual_rdp_connections", "after_hours_activity", "failed_logons"]
        }
        return ExplanationResponse(**fallback_explanation)

@app.get("/alerts/{alert_id}/evidence")
async def get_alert_evidence(alert_id: str, log_type: str = Query("flow")):
    """Fetch raw evidence logs (mock)"""
    try:
        now = datetime.now()
        if log_type == "flow":
            logs = [
                {"timestamp": (now - timedelta(minutes=30)).isoformat(), "source": "host-001",
                 "destination": "192.168.1.100", "protocol": "RDP", "bytes": 1250, "action": "allow"},
                {"timestamp": (now - timedelta(minutes=25)).isoformat(), "source": "host-001",
                 "destination": "192.168.1.100", "protocol": "RDP", "bytes": 980, "action": "allow"},
            ]
        elif log_type == "dns":
            logs = [{"timestamp": (now - timedelta(minutes=35)).isoformat(), "source": "host-001",
                     "query": "malicious-domain.com", "response": "NXDOMAIN"}]
        else:
            logs = []
        return {"alert_id": alert_id, "log_type": log_type, "logs": logs, "count": len(logs)}
    except Exception as e:
        logger.error(f"Error fetching evidence for {alert_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/dashboard/metrics", response_model=DashboardMetrics)
async def get_dashboard_metrics(conn = Depends(get_db_connection)):
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT COUNT(*) as count FROM alerts")
            total_alerts = cur.fetchone()['count']

            cur.execute("SELECT COUNT(*) as count FROM alerts WHERE score > 0.8")
            high_severity = cur.fetchone()['count']

            # Calculate real metrics
            cur.execute("""
                SELECT AVG(EXTRACT(EPOCH FROM (last_seen - first_seen))) as avg_response 
                FROM alerts WHERE status IN ('closed', 'resolved')
            """)
            avg_response_result = cur.fetchone()
            avg_response_time = float(avg_response_result['avg_response']) if avg_response_result['avg_response'] else 12.5

            cur.execute("""
                SELECT COUNT(*) as false_positives 
                FROM alerts WHERE status = 'false_positive'
            """)
            false_positives = cur.fetchone()['false_positives']
            false_positive_rate = false_positives / total_alerts if total_alerts > 0 else 0.08

            cur.execute("""
                SELECT DATE(first_seen) as date, COUNT(*) as count
                FROM alerts
                WHERE first_seen >= NOW() - INTERVAL '7 days'
                GROUP BY DATE(first_seen)
                ORDER BY date
            """)
            alerts_trend = [{"date": row['date'].strftime("%Y-%m-%d"), "count": row['count']}
                            for row in cur.fetchall()]

        return DashboardMetrics(
            total_alerts=total_alerts,
            high_severity=high_severity,
            avg_response_time=round(avg_response_time, 2),
            false_positive_rate=round(false_positive_rate, 3),
            alerts_trend=alerts_trend
        )
    except Exception as e:
        logger.error(f"Error fetching dashboard metrics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# ----------------- Enhanced Pipeline Endpoints -----------------
@app.post("/pipeline/run-feature-eng")
async def run_feature_engineering(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_feature_eng_pipeline)
    return {"message": "Feature engineering pipeline started"}

@app.post("/pipeline/run-ml-models")
async def run_ml_models(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_ml_pipeline)
    return {"message": "ML model pipeline started"}

@app.post("/pipeline/run-fusion")
async def run_fusion(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_fusion_pipeline)
    return {"message": "Fusion pipeline started"}

@app.post("/pipeline/run-all")
async def run_all_pipelines(background_tasks: BackgroundTasks):
    """Run all pipelines sequentially"""
    background_tasks.add_task(run_complete_pipeline)
    return {"message": "Complete pipeline started"}

def run_complete_pipeline():
    """Run all pipelines in sequence"""
    try:
        logger.info("Starting complete pipeline execution...")
        run_feature_eng_pipeline()
        run_ml_pipeline()
        run_fusion_pipeline()
        logger.info("Complete pipeline execution finished")
    except Exception as e:
        logger.error(f"Complete pipeline failed: {e}")

# ----------------- Pipeline Functions -----------------
def run_feature_eng_pipeline():
    try:
        from feature_eng import main as feature_eng_main
        feature_eng_main()
        logger.info("Feature engineering pipeline completed")
    except Exception as e:
        logger.error(f"Feature engineering pipeline failed: {e}")

def run_ml_pipeline():
    try:
        from if_lof import run_pipeline as run_if_lof
        from gnn import run_gnn
        from seq_model import run_seq
        run_if_lof()
        run_gnn()
        run_seq()
        logger.info("ML model pipeline completed")
    except Exception as e:
        logger.error(f"ML model pipeline failed: {e}")

def run_fusion_pipeline():
    try:
        from sig import run_sigma
        from fusion_calibrator import run_fusion
        run_sigma()
        run_fusion()
        logger.info("Fusion pipeline completed")
    except Exception as e:
        logger.error(f"Fusion pipeline failed: {e}")

# ----------------- Enhanced Health Check -----------------
@app.get("/health")
async def health_check():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        conn.close()
        minio_client.list_buckets()
        return {
            "status": "healthy",
            "database": "connected",
            "minio": "connected",
            "cache_size": len(explanation_cache),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")

@app.get("/cache/clear")
async def clear_cache():
    """Clear explanation cache"""
    explanation_cache.clear()
    return {"message": "Explanation cache cleared"}

@app.get("/cache/stats")
async def cache_stats():
    """Get cache statistics"""
    return {
        "cache_size": len(explanation_cache),
        "cached_alerts": list(explanation_cache.keys()),
        "timestamp": datetime.now().isoformat()
    }

# ----------------- Main -----------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")