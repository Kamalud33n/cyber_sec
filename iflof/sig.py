#sig

import os
import json
import tempfile
import logging
from pathlib import Path
from datetime import datetime, date
import uuid
import pandas as pd
import yaml
from minio import Minio
import psycopg2
from psycopg2 import extras
from dotenv import load_dotenv

# ---------------- Environment ----------------
load_dotenv()
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_BUCKET = os.getenv("RAW_BUCKET", "netsec")
DEST_BUCKET = os.getenv("DEST_BUCKET", "netsec")
LOG_TYPES = ["flow", "dns", "http", "tls", "suricata"]
today_folder = datetime.today().strftime("%d-%m-%Y-%a").lower()

# ---------------- Sigma rule folders ----------------
RULE_FOLDERS = [
    "/home/glaston/Downloads/finlaz (2)/finlaz/sigma/rules",
    "/home/glaston/Downloads/finlaz (2)/finlaz/sigma/rules-emerging-threats"
]

# ---------------- MinIO ----------------
minio_client = Minio(
    os.getenv("MINIO_HOST", "localhost:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
    secure=False
)
if not minio_client.bucket_exists(DEST_BUCKET):
    minio_client.make_bucket(DEST_BUCKET)
    logger.info(f"[+] Created bucket {DEST_BUCKET}")

# ---------------- PostgreSQL Connection ----------------
def get_pg_conn():
    return psycopg2.connect(
        dbname=os.getenv("PG_DB", "testdb"),
        user=os.getenv("PG_USER", "testuser"),
        password=os.getenv("PG_PASS", "testuser"),
        host=os.getenv("PG_HOST", "localhost"),
        port=int(os.getenv("PG_PORT", 5432))
    )

def init_alerts_table():
    try:
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id UUID PRIMARY KEY,
                    dt DATE NOT NULL,
                    first_seen TIMESTAMPTZ NOT NULL,
                    last_seen TIMESTAMPTZ NOT NULL,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    class TEXT NOT NULL,
                    score DOUBLE PRECISION NOT NULL,
                    threshold DOUBLE PRECISION NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    mitre JSONB,
                    sigma_rule TEXT,
                    explanation_uri TEXT,
                    status TEXT NOT NULL DEFAULT 'new',
                    tags TEXT[] DEFAULT '{}',
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                """)
        logger.info("[+] PostgreSQL table 'alerts' verified/created successfully.")
    except Exception as e:
        logger.error(f"[!] Failed to initialize alerts table: {e}")

init_alerts_table()

# ---------------- Helpers ----------------
def get_latest_parquet(bucket, prefix):
    objs = list(minio_client.list_objects(bucket, prefix=prefix, recursive=True))
    parquet_objs = [o for o in objs if o.object_name.endswith(".parquet")]
    if not parquet_objs:
        logging.warning(f"[!] No Parquet files found for prefix {prefix}")
        return None
    latest_obj = max(parquet_objs, key=lambda x: x.last_modified)
    return latest_obj.object_name

def load_parquet_from_minio(bucket, obj_path):
    tmp_path = Path(tempfile.gettempdir()) / Path(obj_path).name
    minio_client.fget_object(bucket, obj_path, str(tmp_path))
    df = pd.read_parquet(tmp_path)
    logging.info(f"[+] Loaded {len(df)} rows from s3://{bucket}/{obj_path}")
    return df

def save_json_to_minio(data, bucket, obj_path):
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as tmp:
        json.dump(data, tmp, indent=2, default=str)
    minio_client.fput_object(bucket, obj_path, tmp.name)
    logging.info(f"[+] Saved Sigma results to s3://{bucket}/{obj_path}")

def parse_sigma_rules(folders, log_type_filter=None):
    rules = []
    for folder in folders:
        rule_path = Path(folder)
        if not rule_path.exists():
            logging.warning(f"[!] Rule folder does not exist: {folder}")
            continue
        for ext in ("*.yml", "*.yaml"):
            for file in rule_path.rglob(ext):
                try:
                    with open(file, "r") as f:
                        rule = yaml.safe_load(f)
                        if rule and (not log_type_filter or log_type_filter in str(rule.get("tags", [])).lower() or log_type_filter in str(rule.get("title", "")).lower()):
                            rules.append(rule)
                except Exception as e:
                    logging.warning(f"[!] Failed to load rule {file}: {e}")
    logging.info(f"[+] Loaded {len(rules)} Sigma rules (filter: {log_type_filter})")
    return rules

def apply_rule(df, rule):
    detection = rule.get("detection", {}).get("selection", {})
    if not detection:
        return []

    matched_rows = []
    if isinstance(detection, list):
        for sel in detection:
            if isinstance(sel, dict):
                mask = pd.Series(True, index=df.index)
                for col, val in sel.items():
                    if col in df.columns:
                        mask &= df[col].isin(val) if isinstance(val, list) else df[col] == val
                matched_rows.extend(df[mask].to_dict(orient="records"))
    elif isinstance(detection, dict):
        mask = pd.Series(True, index=df.index)
        for col, val in detection.items():
            if col in df.columns:
                mask &= df[col].isin(val) if isinstance(val, list) else df[col] == val
        matched_rows.extend(df[mask].to_dict(orient="records"))
    return matched_rows

def map_entity(row):
    if 'id.orig_h' in row:
        return 'host', row['id.orig_h']
    if 'qname' in row:
        return 'domain', row['qname']
    if 'uri_path' in row:
        return 'process', row['uri_path']
    if 'sni' in row:
        return 'domain', row['sni']
    return 'unknown', 'unknown'

def run_sigma_on_df(df, log_type=None, model_name="sigma_model", model_version="v1"):
    rules = parse_sigma_rules(RULE_FOLDERS, log_type_filter=log_type)
    all_matches = []
    for rule in rules:
        matched_entities = apply_rule(df, rule)
        for entity_row in matched_entities:
            entity_type, entity_id = map_entity(entity_row)
            alert = {
                "id": str(uuid.uuid4()),
                "dt": date.today(),
                "first_seen": datetime.utcnow(),
                "last_seen": datetime.utcnow(),
                "entity_type": entity_type,
                "entity_id": entity_id,
                "class": "rule_match",
                "score": 1.0,
                "threshold": 1.0,
                "model_name": model_name,
                "model_version": model_version,
                "mitre": rule.get("tags", []),
                "sigma_rule": rule.get("title", ""),
                "explanation_uri": "",
                "status": "new",
                "tags": rule.get("tags", [])
            }
            all_matches.append(alert)
    return all_matches

def insert_alerts_to_postgres(matches):
    if not matches:
        return
    try:
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                extras.execute_values(
                    cur,
                    """
                    INSERT INTO alerts (
                        id, dt, first_seen, last_seen, entity_type, entity_id, class,
                        score, threshold, model_name, model_version, mitre, sigma_rule,
                        explanation_uri, status, tags
                    )
                    VALUES %s
                    """,
                    [
                        (
                            alert["id"], alert["dt"], alert["first_seen"], alert["last_seen"],
                            alert["entity_type"], alert["entity_id"], alert["class"],
                            alert["score"], alert["threshold"], alert["model_name"], alert["model_version"],
                            json.dumps(alert["mitre"]), alert["sigma_rule"], alert["explanation_uri"],
                            alert["status"], alert["tags"]
                        ) for alert in matches
                    ],
                )
        logger.info(f"[+] Inserted {len(matches)} alerts into Postgres")
    except Exception as e:
        logger.error(f"[!] Failed to insert alerts: {e}")

# ---------------- Core Function ----------------
def run_sigma():
    try:
        for kind in LOG_TYPES:
            prefix = f"feature-eng/{kind}-logs/{today_folder}/"
            latest_file = get_latest_parquet(RAW_BUCKET, prefix)
            if not latest_file:
                continue

            logger.info(f"[+] Processing latest {kind} file: {latest_file}")
            df = load_parquet_from_minio(RAW_BUCKET, latest_file)
            if df.empty:
                logger.warning(f"[!] No data in file {latest_file}")
                continue

            sigma_matches = run_sigma_on_df(df, log_type=kind)
            if sigma_matches:
                obj_name = f"sigma_alerts/{today_folder}/{Path(latest_file).stem}.json"
                save_json_to_minio(sigma_matches, DEST_BUCKET, obj_name)
                insert_alerts_to_postgres(sigma_matches)
                logger.info(f"[+] Sigma detection complete for {latest_file}: {len(sigma_matches)} alerts")
            else:
                logger.info(f"[+] Sigma detection complete for {latest_file}: 0 alerts matched")
    except Exception as e:
        logger.error(f"[!] Sigma run failed: {e}")

if __name__ == "__main__":
    run_sigma()
