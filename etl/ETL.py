#!/usr/bin/env python3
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
from dotenv import load_dotenv

# ---------------- Setup ----------------
load_dotenv()
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

LOG_PATHS = {
    "flow": "/usr/local/zeek/logs/current/conn.log",
    "dns": "/usr/local/zeek/logs/current/dns.log",
    "http": "/usr/local/zeek/logs/current/http.log",
    "tls": "/usr/local/zeek/logs/current/ssl.log"
}

BUCKET_NAME = "netsec"
FOLDER_PREFIX = {
    "flow": "etl/flow-logs/",
    "dns": "etl/dns-logs/",
    "http": "etl/http-logs/",
    "tls": "etl/tls-logs/"
}

OFFSET_FILE = "/tmp/log_offsets.json"

# ---------------- MinIO ----------------
minio_client = Minio(
    os.getenv("MINIO_HOST"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=False
)

if not minio_client.bucket_exists(BUCKET_NAME):
    logging.error(f"Bucket {BUCKET_NAME} does not exist! Please create it first.")
else:
    logging.info(f"Using bucket: {BUCKET_NAME}")

# ---------------- PostgreSQL ----------------
def get_pg_conn():
    return psycopg2.connect(
        dbname=os.getenv("PG_DB"),
        user=os.getenv("PG_USER"),
        password=os.getenv("PG_PASS"),
        host=os.getenv("PG_HOST"),
        port=int(os.getenv("PG_PORT"))
    )

def ensure_partitions_table():
    with get_pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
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
        conn.commit()

# ---------------- Helper Functions ----------------
def load_offsets():
    if os.path.exists(OFFSET_FILE):
        with open(OFFSET_FILE, "r") as f:
            return json.load(f)
    return {}

def save_offsets(offsets):
    with open(OFFSET_FILE, "w") as f:
        json.dump(offsets, f)

def safe_to_datetime(df, col="ts"):
    if df.empty or col not in df.columns:
        return df
    df[col] = pd.to_numeric(df[col].replace('-', pd.NA), errors='coerce')
    df[col] = pd.to_datetime(df[col], unit='s', utc=True, errors='coerce')
    return df

def dq_checks(df):
    if df.empty:
        return False
    return len(df) > 0 and df.duplicated().sum() == 0 and df.isnull().mean().max() < 0.1

def parse_zeek_tabbed_tail(log_path, start_line=0, last_ts=None):
    """
    Memory-efficient parser: reads line-by-line from start_line.
    Filters rows with ts <= last_ts if provided.
    """
    if not os.path.exists(log_path):
        return pd.DataFrame(), 0

    headers = []
    data = []
    current_line = 0

    with open(log_path, 'r') as f:
        for line in f:
            current_line += 1
            if current_line <= start_line:
                continue
            if line.startswith('#fields'):
                headers = line.strip().split('\t')[1:]
                continue
            if line.startswith('#') or not line.strip():
                continue
            if headers:
                values = line.strip().split('\t')
                if len(values) != len(headers):
                    continue
                row = dict(zip(headers, values))
                # Filter by last_ts if provided
                ts_val = row.get('ts')
                if ts_val and ts_val not in ('-', '(empty)'):
                    ts_val = float(ts_val)
                    if last_ts and ts_val <= last_ts:
                        continue
                    row['ts'] = ts_val
                data.append(row)

    df = pd.DataFrame(data)
    df.replace({'-': pd.NA, '(empty)': pd.NA}, inplace=True)
    df = safe_to_datetime(df, 'ts')
    return df, current_line


def write_partitioned_parquet(df, source):
    if df.empty:
        return None, 0, ""
    now = datetime.utcnow()
    day_folder = now.strftime("%d-%m-%Y-%a").lower()
    hour_str = now.strftime("%H")
    partition_dir = f"/tmp/{source}/{day_folder}/hour={hour_str}"
    Path(partition_dir).mkdir(parents=True, exist_ok=True)

    parquet_path = f"{partition_dir}/{source}_{int(time.time())}.parquet"
    table = pa.Table.from_pandas(df)
    pq.write_table(table, parquet_path)
    logging.info(f"Written Parquet for {source} at {parquet_path}")

    s3_folder = f"{FOLDER_PREFIX[source]}{day_folder}/"
    return parquet_path, len(df), s3_folder

def get_file_info(path):
    stat = os.stat(path)
    return stat.st_ino, stat.st_size

# ---------------- Core ETL Logic ----------------
# ---------------- Core ETL Logic ----------------
def run_etl_once():
    logging.info(" Starting ETL one-shot batch")
    ensure_partitions_table()

    with get_pg_conn() as conn:
        with conn.cursor() as cur:
            # Initialize offsets table if not exists
            cur.execute("""
                CREATE TABLE IF NOT EXISTS offsets (
                    source TEXT PRIMARY KEY,
                    last_line BIGINT DEFAULT 0,
                    inode BIGINT,
                    size BIGINT
                )
            """)
            conn.commit()

            # Ensure last_ts column exists (for incremental ingestion)
            cur.execute("""
                ALTER TABLE offsets ADD COLUMN IF NOT EXISTS last_ts DOUBLE PRECISION
            """)
            conn.commit()

            # Load offsets from Postgres
            cur.execute("SELECT source, last_line, last_ts, inode, size FROM offsets")
            offsets = {row[0]: {"last_line": row[1], "last_ts": row[2], "inode": row[3], "size": row[4]} for row in cur.fetchall()}

            for source, path in LOG_PATHS.items():
                if not os.path.exists(path):
                    logging.warning(f"{source} log file not found: {path}")
                    continue

                current_inode, current_size = get_file_info(path)
                offset_info = offsets.get(source, {"last_line": 0, "last_ts": None, "inode": None, "size": 0})
                start_line = offset_info["last_line"]
                last_ts = offset_info.get("last_ts")

                # Handle rotation/truncation
                if offset_info["inode"] != current_inode or offset_info["size"] > current_size:
                    logging.info(f"{source} log rotated/truncated. Resetting offset.")
                    start_line = 0
                    last_ts = None

                try:
                    df, last_line = parse_zeek_tabbed_tail(path, start_line=start_line, last_ts=last_ts)
                    if df.empty:
                        logging.info(f"No new rows for {source}")
                        last_line = start_line
                        continue

                    parquet_path, row_count, s3_folder = write_partitioned_parquet(df, source)
                    dq_pass = bool(dq_checks(df))
                    s3_prefix = f"{s3_folder}{Path(parquet_path).name}" if parquet_path else ""

                    logging.info(f"{source}: ingested {row_count} rows | DQ pass: {dq_pass} | Parquet: {parquet_path} ({os.path.getsize(parquet_path)//1024} KB)")

                    # Insert partition metadata
                    cur.execute("""
                        INSERT INTO partitions (source, dt, hour, s3_prefix, row_count, dq_pass)
                        VALUES (%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (source, dt, hour) DO NOTHING
                    """, (
                        source, datetime.utcnow().date(),
                        int(datetime.utcnow().strftime("%H")),
                        s3_prefix, row_count, dq_pass
                    ))

                    # Upload Parquet to MinIO
                    if parquet_path:
                        minio_client.fput_object(BUCKET_NAME, s3_prefix, parquet_path)
                        logging.info(f"Uploaded {source} Parquet to MinIO: {s3_prefix}")

                    # Update offsets in Postgres
                    # Update offsets in Postgres
                    if 'ts' in df.columns and not df['ts'].isna().all():
                        # Convert datetime64[ns, UTC] to float seconds (UNIX timestamp)
                        max_ts = df['ts'].astype('int64').max() / 1e9
                    else:
                        max_ts = last_ts

                    cur.execute("""
                        INSERT INTO offsets (source, last_line, last_ts, inode, size)
                        VALUES (%s,%s,%s,%s,%s)
                        ON CONFLICT (source) DO UPDATE
                        SET last_line = EXCLUDED.last_line,
                            last_ts = EXCLUDED.last_ts,
                            inode = EXCLUDED.inode,
                            size = EXCLUDED.size
                    """, (source, last_line, max_ts, current_inode, current_size))

                except Exception as e:
                    logging.exception(f"Error processing {source}: {e}")

        conn.commit()

    logging.info(" ETL one-shot batch completed successfully.")


# ---------------- CLI Run (optional) ----------------
if __name__ == "__main__":
    run_etl_once()
