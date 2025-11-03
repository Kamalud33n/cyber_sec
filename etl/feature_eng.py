#etl/feature_eng.py
import os
import argparse
import hashlib
import math
import logging
from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit
import tempfile
import json

import pandas as pd
import tldextract
from minio import Minio
from dotenv import load_dotenv
import psycopg2

# --------- Load environment variables ---------
load_dotenv()

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)

# --------- Buckets ---------
RAW_BUCKET = os.getenv("RAW_BUCKET", "feature-sets")   # Source raw logs
DEST_BUCKET = os.getenv("DEST_BUCKET", "netsec")       # Destination bucket

# Log type folder paths inside destination bucket
FOLDER_PREFIX = {
    "dns": "feature-eng/dns-logs/",
    "flow": "feature-eng/flow-logs/",
    "http": "feature-eng/http-logs/",
    "tls": "feature-eng/tls-logs/",
    "suricata": "feature-eng/suricata-logs/"
}

# --------- MinIO client ---------
minio_client = Minio(
    os.getenv("MINIO_HOST", "localhost:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
    secure=False
)

# Ensure destination bucket exists
if not minio_client.bucket_exists(DEST_BUCKET):
    minio_client.make_bucket(DEST_BUCKET)
    logging.info(f"[+] Created bucket {DEST_BUCKET}")

# --------- Postgres connection ---------
DB_CONN = psycopg2.connect(
    dbname=os.getenv("PG_DB", "testdb"),
    user=os.getenv("PG_USER", "testuser"),
    password=os.getenv("PG_PASS", "testuser"),
    host=os.getenv("PG_HOST", "localhost"),
    port=int(os.getenv("PG_PORT", 5432))
)
DB_CONN.autocommit = True
DB_CUR = DB_CONN.cursor()

# Ensure feature_sets table exists
DB_CUR.execute("""
CREATE TABLE IF NOT EXISTS feature_sets (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    schema_json JSONB NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(name, version)
);  
""")
logging.info("[+] Verified/created table: feature_sets")

# --------- Helper functions ---------
def write_parquet_to_minio(df: pd.DataFrame, bucket: str, obj_path: str):
    if df.empty:
        logging.warning(f"[!] Empty DataFrame, skipping upload {obj_path}")
        return
    with tempfile.NamedTemporaryFile(delete=False, suffix=".parquet") as tmp:
        df.to_parquet(tmp.name, engine="pyarrow", index=False)
        minio_client.fput_object(bucket, obj_path, tmp.name)
    logging.info(f"[+] Uploaded to s3://{bucket}/{obj_path}")

def fingerprint(row):
    ts_val = 0
    if pd.notnull(row.get("ts")):
        ts_val = int(pd.Timestamp(row["ts"]).timestamp())
    s = f"{row.get('id.orig_h','')}|{row.get('id.resp_h','')}|{row.get('id.orig_p','')}|{row.get('id.resp_p','')}|{ts_val}"
    return hashlib.sha1(s.encode()).hexdigest()

def shannon_entropy(s: str):
    if not s:
        return 0.0
    cnt = Counter(s)
    total = sum(cnt.values())
    return -sum((v / total) * math.log2(v / total) for v in cnt.values())

# --------- Feature engineering functions ---------
def flow_features(df):
    df['ts'] = pd.to_datetime(df.get('ts'), errors='coerce', utc=True)
    for col in ['orig_bytes','resp_bytes','orig_pkts','resp_pkts','duration']:
        df[col] = pd.to_numeric(df.get(col, 0), errors='coerce').fillna(0)
    df['bytes'] = df['orig_bytes'] + df['resp_bytes']
    df['pkts'] = df['orig_pkts'] + df['resp_pkts']
    df['bpp'] = df['bytes'] / df['pkts'].clip(lower=1)
    df['bps'] = df['bytes'] / df['duration'].clip(lower=0.001)
    bins = [-1, 1, 10, 60, 300, float("inf")]
    labels = ['<1s','1-10s','10-60s','1-5m','>5m']
    df['duration_bucket'] = pd.cut(df['duration'], bins=bins, labels=labels)
    df['_fp'] = df.apply(fingerprint, axis=1)
    return df

def dns_features(df):
    df['ts'] = pd.to_datetime(df.get('ts'), errors='coerce', utc=True)
    df['qname'] = df['qname'] if 'qname' in df.columns else pd.Series(['']*len(df))
    df['qname'] = df['qname'].astype(str)
    df['qname_len'] = df['qname'].str.len()
    df['qname_entropy'] = df['qname'].apply(shannon_entropy)
    df['tld'] = df['qname'].apply(lambda x: tldextract.extract(x).suffix if x else '')
    df['is_nxdomain'] = df['rcode'].str.upper() == 'NXDOMAIN' if 'rcode' in df.columns else False
    return df

def http_features(df):
    df['ts'] = pd.to_datetime(df.get('ts'), errors='coerce', utc=True)
    df['method'] = df['method'] if 'method' in df.columns else pd.Series(['']*len(df))
    df['method'] = df['method'].astype(str).str.upper()
    df['uri'] = df['uri'] if 'uri' in df.columns else pd.Series(['']*len(df))
    splits = df['uri'].astype(str).apply(urlsplit)
    df['uri_path'] = splits.apply(lambda x: x.path or '/')
    df['querystring'] = splits.apply(lambda x: x.query or '')
    df['status'] = df['status'] if 'status' in df.columns else pd.Series([0]*len(df))
    df['status'] = pd.to_numeric(df['status'], errors='coerce').fillna(0).astype(int)
    return df

def tls_features(df):
    df['ts'] = pd.to_datetime(df.get('ts'), errors='coerce', utc=True)
    for c in ['sni','ja3','ja3s','alpn','cert_subject','cert_issuer','cert_not_before','cert_not_after']:
        df[c] = df[c] if c in df.columns else None
    df['cert_not_before'] = pd.to_datetime(df.get('cert_not_before'), errors='coerce', utc=True)
    df['cert_not_after'] = pd.to_datetime(df.get('cert_not_after'), errors='coerce', utc=True)
    return df

def suricata_features(df):
    df['ts'] = pd.to_datetime(df.get('ts'), errors='coerce', utc=True)
    df['_fp'] = df.apply(fingerprint, axis=1)
    return df

FEATURE_MAP = {
    "flow": flow_features,
    "dns": dns_features,
    "http": http_features,
    "tls": tls_features,
    "suricata": suricata_features
}

# --------- Process latest file ---------
def process_latest_file(kind):
    prefix = f"{kind}-logs/"
    objs = list(minio_client.list_objects(RAW_BUCKET, prefix=prefix, recursive=True))
    if not objs:
        logging.warning(f"No objects found for {prefix}")
        return
    latest_obj = max(objs, key=lambda x: x.last_modified)
    logging.info(f"[+] Processing latest file: {latest_obj.object_name}")

    tmp_path = Path(tempfile.gettempdir()) / Path(latest_obj.object_name).name
    minio_client.fget_object(RAW_BUCKET, latest_obj.object_name, str(tmp_path))

    df = pd.read_parquet(tmp_path)
    if df.empty:
        logging.warning(f"[!] DataFrame is empty: {latest_obj.object_name}")
        return

    df = FEATURE_MAP[kind](df)

    # Destination path
    dest_path = f"{FOLDER_PREFIX[kind]}{tmp_path.name}"
    write_parquet_to_minio(df, DEST_BUCKET, dest_path)

    # Insert metadata into Postgres
    schema_json = json.dumps({col: str(dtype) for col, dtype in df.dtypes.items()})
    DB_CUR.execute("""
        INSERT INTO feature_sets (name, version, schema_json)
        VALUES (%s, %s, %s)
        ON CONFLICT (name, version) DO NOTHING
    """, (kind, "v1", schema_json))

    logging.info(f"[+] {kind}_v1 processed {len(df)} rows for {latest_obj.object_name}")

# --------- CLI ---------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true", help="Process latest file per log type")
    args = parser.parse_args()

    if args.auto:
        for kind in FOLDER_PREFIX.keys():
            process_latest_file(kind)

    DB_CUR.close()
    DB_CONN.close()
