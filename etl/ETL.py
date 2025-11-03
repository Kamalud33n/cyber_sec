#etl/etl.py
import os
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psycopg2
from minio import Minio
import schedule

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

# ---------------- Config ----------------
LOG_PATHS = {
    "flow": "/usr/local/zeek/logs/current/conn.log",
    "dns": "/usr/local/zeek/logs/current/dns.log",
    "http": "/usr/local/zeek/logs/current/http.log",
    "tls": "/usr/local/zeek/logs/current/ssl.log"
}

BUCKET_NAME = "netsec"  # existing bucket
FOLDER_PREFIX = {
    "flow": "etl/flow-logs/",
    "dns": "etl/dns-logs/",
    "http": "etl/http-logs/",
    "tls": "etl/tls-logs/"
}

SCHEMA_VERSION = "1.0"
OFFSET_FILE = "/tmp/log_offsets.json"

# ---------------- MinIO Client ----------------
minio_client = Minio(
    os.getenv("MINIO_HOST", "localhost:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
    secure=False
)

if not minio_client.bucket_exists(BUCKET_NAME):
    logging.error(f"Bucket {BUCKET_NAME} does not exist! Please create it first.")
else:
    logging.info(f"Using existing bucket {BUCKET_NAME} for ETL uploads")

# ---------------- Postgres Connection ----------------
PG_CONN = psycopg2.connect(
    dbname=os.getenv("PG_DB", "testdb"),
    user=os.getenv("PG_USER", "testuser"),
    password=os.getenv("PG_PASS", "testuser"),
    host=os.getenv("PG_HOST", "localhost"),
    port=int(os.getenv("PG_PORT", 5432))
)
PG_CONN.autocommit = True
CURSOR = PG_CONN.cursor()

# ---------------- Ensure table exists with full schema ----------------
CURSOR.execute("""
CREATE TABLE IF NOT EXISTS partitions (
    id BIGSERIAL PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('dns','http','flow','tls')),
    dt DATE NOT NULL,
    hour INT CHECK (hour BETWEEN 0 AND 23),
    s3_prefix TEXT NOT NULL DEFAULT '',
    row_count BIGINT DEFAULT 0,
    dq_pass BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(source, dt, hour)
);
""")

# ---------------- Offset Helpers ----------------
def load_offsets():
    if os.path.exists(OFFSET_FILE):
        with open(OFFSET_FILE, "r") as f:
            return json.load(f)
    return {}

def save_offsets(offsets):
    with open(OFFSET_FILE, "w") as f:
        json.dump(offsets, f)

# ---------------- Data Helpers ----------------
def safe_to_datetime(df, col="ts"):
    if df.empty or col not in df.columns:
        return df
    df[col] = pd.to_numeric(df[col].replace('-', pd.NA), errors='coerce')
    df[col] = pd.to_datetime(df[col], unit='s', utc=True, errors='coerce')
    return df

def dq_checks(df):
    """Return True if data quality checks pass."""
    if df.empty:
        return False
    return len(df) > 0 and df.duplicated().sum() == 0 and df.isnull().mean().max() < 0.1

# ---------------- Zeek Log Parser ----------------
def parse_zeek_tabbed(log_path, columns=None, start_line=0):
    if not os.path.exists(log_path):
        return pd.DataFrame(), 0

    data = []
    headers = []
    line_number = 0

    with open(log_path, 'r') as f:
        for line in f:
            line_number += 1
            if line_number <= start_line:
                continue
            if line.startswith('#fields'):
                headers = line.strip().split('\t')[1:]
                continue
            if line.startswith('#') or not line.strip():
                continue
            if headers:
                values = line.strip().split('\t')
                if len(values) == len(headers):
                    data.append(dict(zip(headers, values)))

    df = pd.DataFrame(data)
    if df.empty:
        return df, line_number

    # Replace placeholders
    df.replace({'-': pd.NA, '(empty)': pd.NA}, inplace=True)

    # Ensure requested columns exist
    if columns:
        for c in columns:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[columns]

    # Convert numeric fields safely
    num_cols = [c for c in df.columns if c in [
        "ts","status","src_port","dest_port","orig_bytes","resp_bytes",
        "orig_pkts","resp_pkts","ttl","response_body_len","request_body_len"
    ]]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    df = safe_to_datetime(df, "ts")

    # Ensure object columns are strings
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).fillna("")

    return df, line_number

# ---------------- Parquet Writer ----------------
def write_partitioned_parquet(df, source):
    if df.empty:
        return None, 0
    dt_str = datetime.utcnow().strftime("%Y-%m-%d")
    hour_str = datetime.utcnow().strftime("%H")
    partition_dir = f"/tmp/{source}/dt={dt_str}/hour={hour_str}"
    Path(partition_dir).mkdir(parents=True, exist_ok=True)
    parquet_path = f"{partition_dir}/{source}_{int(time.time())}.parquet"
    table = pa.Table.from_pandas(df)
    pq.write_table(table, parquet_path)
    logging.info(f"Written Parquet for {source} at {parquet_path}")
    return parquet_path, len(df)

# ---------------- ETL Job ----------------
def run_etl():
    logging.info("Starting incremental ETL batch")
    offsets = load_offsets()

    for source, path in LOG_PATHS.items():
        start_line = offsets.get(source, 0)
        try:
            df, last_line = parse_zeek_tabbed(path, start_line=start_line)

            if df.empty:
                logging.info(f"No new rows for {source}")
                offsets[source] = last_line
                continue

            parquet_path, row_count = write_partitioned_parquet(df, source)
            dq_pass = bool(dq_checks(df))  # Ensure Python bool for Postgres
            s3_prefix = f"{FOLDER_PREFIX.get(source, '')}{Path(parquet_path).name}" if parquet_path else ""

            # Insert into Postgres
            CURSOR.execute("""
                INSERT INTO partitions (source, dt, hour, s3_prefix, row_count, dq_pass)
                VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT (source, dt, hour) DO NOTHING
            """, (source, datetime.utcnow().date(), int(datetime.utcnow().strftime("%H")), s3_prefix, row_count, dq_pass))

            # Upload parquet to MinIO under netsec/etl
            if parquet_path:
                minio_client.fput_object(BUCKET_NAME, s3_prefix, parquet_path)
                logging.info(f"Uploaded {source} Parquet to {BUCKET_NAME} under {s3_prefix}")

            offsets[source] = last_line

        except Exception as e:
            logging.error(f"Error processing {source}: {e}")

    save_offsets(offsets)
    logging.info("Incremental ETL batch completed")

# ---------------- Scheduler ----------------
schedule.every(3).minutes.do(run_etl)
logging.info("Incremental ETL scheduled every 3 minutes.")

try:
    while True:
        schedule.run_pending()
        time.sleep(1)
except KeyboardInterrupt:
    logging.info("ETL service stopped by user")
    CURSOR.close()
    PG_CONN.close()
