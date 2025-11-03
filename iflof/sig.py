#iflof/sig.py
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
from dotenv import load_dotenv

# ---------------- Environment ----------------
load_dotenv()
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)

RAW_BUCKET = os.getenv("RAW_BUCKET", "feature-sets")   # where Parquet files live
DEST_BUCKET = os.getenv("DEST_BUCKET", "netsec")       # netsec bucket
LOG_TYPES = ["flow", "dns", "http", "tls", "suricata"]  # all supported log types

# Rule folders to load (reduce large rulesets)
RULE_FOLDERS = [
    "sigma/rules",                      # core rules
    "sigma/rules-emerging-threats"      # optional
    # add more folders if needed
]

# MinIO client
minio_client = Minio(
    os.getenv("MINIO_HOST", "localhost:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
    secure=False
)
if not minio_client.bucket_exists(DEST_BUCKET):
    minio_client.make_bucket(DEST_BUCKET)
    logging.info(f"[+] Created bucket {DEST_BUCKET}")

# Postgres client
DB_CONN = psycopg2.connect(
    dbname=os.getenv("PG_DB", "testdb"),
    user=os.getenv("PG_USER", "testuser"),
    password=os.getenv("PG_PASS", "testuser"),
    host=os.getenv("PG_HOST", "localhost"),
    port=int(os.getenv("PG_PORT", 5432))
)
DB_CONN.autocommit = True
DB_CUR = DB_CONN.cursor()

# Ensure alerts table exists
DB_CUR.execute("""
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
logging.info("[+] Verified/created table: alerts")

# ---------------- Helper Functions ----------------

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
    """
    Load Sigma rules from multiple folders.
    Optional log_type_filter: only include rules matching log type in title/tags
    """
    rules = []
    for folder in folders:
        rule_path = Path(folder)
        for file in rule_path.rglob("*.yml"):
            try:
                with open(file, "r") as f:
                    rule = yaml.safe_load(f)
                    if rule and (not log_type_filter or log_type_filter in str(rule.get("tags", [])).lower() or log_type_filter in str(rule.get("title", "")).lower()):
                        rules.append(rule)
            except Exception as e:
                logging.warning(f"[!] Failed to load rule {file}: {e}")
        for file in rule_path.rglob("*.yaml"):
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
    """
    Apply a Sigma rule to a DataFrame.
    Supports both dict and list of dicts in 'selection'.
    """
    detection = rule.get("detection", {}).get("selection", {})
    if not detection:
        return []

    matched_rows = []

    # If selection is a list of dicts (OR logic)
    if isinstance(detection, list):
        for sel in detection:
            if isinstance(sel, dict):
                mask = pd.Series(True, index=df.index)
                for col, val in sel.items():
                    if col in df.columns:
                        if isinstance(val, list):
                            mask &= df[col].isin(val)
                        else:
                            mask &= df[col] == val
                matched_rows.extend(df[mask].to_dict(orient="records"))

    # If selection is a single dict
    elif isinstance(detection, dict):
        mask = pd.Series(True, index=df.index)
        for col, val in detection.items():
            if col in df.columns:
                if isinstance(val, list):
                    mask &= df[col].isin(val)
                else:
                    mask &= df[col] == val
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
    for alert in matches:
        DB_CUR.execute("""
            INSERT INTO alerts (
                id, dt, first_seen, last_seen, entity_type, entity_id, class,
                score, threshold, model_name, model_version, mitre, sigma_rule,
                explanation_uri, status, tags
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            alert["id"], alert["dt"], alert["first_seen"], alert["last_seen"],
            alert["entity_type"], alert["entity_id"], alert["class"],
            alert["score"], alert["threshold"], alert["model_name"], alert["model_version"],
            json.dumps(alert["mitre"]), alert["sigma_rule"], alert["explanation_uri"],
            alert["status"], alert["tags"]
        ))
    logging.info(f"[+] Inserted {len(matches)} alerts into Postgres")

# ---------------- Main Runner ----------------
def main():
    for kind in LOG_TYPES:
        prefix = f"{kind}-logs/"
        latest_file = get_latest_parquet(RAW_BUCKET, prefix)
        if not latest_file:
            continue

        logging.info(f"[+] Processing latest {kind} file: {latest_file}")
        df = load_parquet_from_minio(RAW_BUCKET, latest_file)
        if df.empty:
            logging.warning(f"[!] No data in file {latest_file}")
            continue

        sigma_matches = run_sigma_on_df(df, log_type=kind)
        if sigma_matches:
            obj_name = f"sigma_alerts/{Path(latest_file).stem}.json"
            save_json_to_minio(sigma_matches, DEST_BUCKET, obj_name)
            insert_alerts_to_postgres(sigma_matches)
            logging.info(f"[+] Sigma detection complete for {latest_file}: {len(sigma_matches)} alerts")
        else:
            logging.info(f"[+] Sigma detection complete for {latest_file}: 0 alerts matched")

# ---------------- CLI ----------------
if __name__ == "__main__":
    main()
    DB_CUR.close()
    DB_CONN.close()
