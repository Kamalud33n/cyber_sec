#feature_eng
import os
import argparse
import hashlib
import math
import logging
from pathlib import Path
from collections import Counter
from datetime import datetime
from urllib.parse import urlsplit
import tempfile
import json
import sys

import pandas as pd
import tldextract
from minio import Minio
from dotenv import load_dotenv
import psycopg2

load_dotenv()
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)

# ----- Config (env-overridable) -----
RAW_BUCKET = os.getenv("RAW_BUCKET", "netsec")
DEST_BUCKET = os.getenv("DEST_BUCKET", "netsec")
ETL_ROOT_PREFIX = os.getenv("ETL_ROOT_PREFIX", "etl")
FEATURE_ROOT = os.getenv("FEATURE_ROOT", "feature-eng")
PROCESSED_FILE = os.getenv("FEATURE_OFFSETS", "/tmp/feature_processed.json")
KIND_LIST = ["flow", "dns", "http", "tls", "suricata"]

# MinIO client
minio_client = Minio(
    os.getenv("MINIO_HOST"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=False
)

if not minio_client.bucket_exists(RAW_BUCKET):
    logging.error(f"RAW bucket '{RAW_BUCKET}' does not exist. Exiting.")
    sys.exit(1)

# Postgres connection
DB_CONN = psycopg2.connect(
    dbname=os.getenv("PG_DB"),
    user=os.getenv("PG_USER"),
    password=os.getenv("PG_PASS"),
    host=os.getenv("PG_HOST"),
    port=int(os.getenv("PG_PORT"))
)
DB_CONN.autocommit = True
DB_CUR = DB_CONN.cursor()

# Ensure feature_sets table exists
# Ensure feature_sets table exists with new schema
DB_CUR.execute("""
CREATE TABLE IF NOT EXISTS feature_sets (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,           -- e.g., "flow_v1"
    version TEXT NOT NULL,        -- semver format
    schema_json JSONB NOT NULL,   -- full feature schema
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(name, version)
);
""")
logging.info("[+] Verified/created table: feature_sets (new schema)")


# ---------- Helpers ----------
def load_processed():
    if os.path.exists(PROCESSED_FILE):
        with open(PROCESSED_FILE, "r") as f:
            return json.load(f)
    return {}

def save_processed(d):
    with open(PROCESSED_FILE, "w") as f:
        json.dump(d, f)

def write_parquet_to_minio(df: pd.DataFrame, bucket: str, obj_path: str):
    if df.empty:
        logging.warning(f"[!] Empty DataFrame, skipping upload {obj_path}")
        return False
    with tempfile.NamedTemporaryFile(delete=False, suffix=".parquet") as tmp:
        tmp_name = tmp.name
    try:
        df.to_parquet(tmp_name, engine="pyarrow", index=False)
        minio_client.fput_object(bucket, obj_path, tmp_name)
        logging.info(f"[+] Uploaded to s3://{bucket}/{obj_path}")
        return True
    finally:
        try:
            os.unlink(tmp_name)
        except Exception:
            pass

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

# ---------- Feature functions ----------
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
        if c not in df.columns:
            df[c] = None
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

# ---------- MinIO listing utilities with fallback ----------
def list_etl_objects_for_kind(kind):
    """
    List ETL objects under today's folder. If no objects exist,
    fallback to the latest available file in the bucket for that kind.
    """
    today_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()
    prefix = f"{ETL_ROOT_PREFIX}/{kind}-logs/{today_folder}/"
    logging.info(f"[+] Looking for ETL objects under prefix: {prefix}")
    objs = list(minio_client.list_objects(RAW_BUCKET, prefix=prefix, recursive=True))
    
    if not objs:
        logging.warning(f"No ETL objects found under {prefix}, looking for latest available file for kind '{kind}'...")
        # Fallback: find latest object in the bucket under kind folder
        all_prefix = f"{ETL_ROOT_PREFIX}/{kind}-logs/"
        all_objs = list(minio_client.list_objects(RAW_BUCKET, prefix=all_prefix, recursive=True))
        if not all_objs:
            logging.info(f"[!] No objects found at all for kind '{kind}' in bucket '{RAW_BUCKET}'")
            return []
        # Pick the latest modified object
        latest_obj = max(all_objs, key=lambda x: x.last_modified)
        logging.info(f"[+] Fallback: using latest object {latest_obj.object_name}")
        return [latest_obj]

    # If we have objects in today folder, sort by last_modified ascending
    return sorted(objs, key=lambda x: x.last_modified)

def select_new_objects(kind, processed_map):
    """
    Returns list of minio.Object to process, ordered by last_modified ascending.
    Skips objects already processed.
    """
    objs = list_etl_objects_for_kind(kind)
    if not objs:
        return []
    processed = set(processed_map.get(kind, []))
    new_objs = [o for o in objs if o.object_name not in processed]
    return new_objs

# ---------- Object processing ----------
def process_object(kind, obj):
    logging.info(f"[+] Processing {obj.object_name} ({obj.size} bytes)")

    tmp_local = Path(tempfile.gettempdir()) / Path(obj.object_name).name
    tmp_local.parent.mkdir(parents=True, exist_ok=True)
    minio_client.fget_object(RAW_BUCKET, obj.object_name, str(tmp_local))

    df = pd.read_parquet(str(tmp_local))
    if df.empty:
        logging.warning(f"[!] Empty DF from {obj.object_name}, skipping")
        try: tmp_local.unlink()
        except: pass
        return False, 0

    fn = FEATURE_MAP.get(kind)
    if not fn:
        logging.error(f"No feature function for kind '{kind}'")
        try: tmp_local.unlink()
        except: pass
        return False, 0

    df_out = fn(df)

    # Determine destination folder
    parts = obj.object_name.split('/')
    day_folder = None
    for p in parts:
        if '-' in p and len(p.split('-')) >= 3 and p.endswith(tuple(['mon','tue','wed','thu','fri','sat','sun'])):
            day_folder = p
            break
    if not day_folder:
        day_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()

    dest_key = f"{FEATURE_ROOT}/{kind}-logs/{day_folder}/{Path(obj.object_name).name}"
    uploaded = write_parquet_to_minio(df_out, DEST_BUCKET, dest_key)

    # Insert metadata
    # Insert or update metadata in new table
    try:
        schema_json = json.dumps({col: str(dtype) for col, dtype in df_out.dtypes.items()})
        DB_CUR.execute("""
            INSERT INTO feature_sets (name, version, schema_json)
            VALUES (%s, %s, %s)
            ON CONFLICT (name, version)
            DO UPDATE SET schema_json = EXCLUDED.schema_json,
                        created_at = NOW()
        """, (f"{kind}_v1", "v1", schema_json))
        logging.info(f"[+] Metadata stored for {kind}_v1")
    except Exception as e:
        logging.error(f"Failed to insert/update metadata for {kind}_v1: {e}")


    try: tmp_local.unlink()
    except: pass
    return uploaded, len(df_out)

def process_latest_files(kind, max_files=0):
    processed_map = load_processed()
    new_objs = select_new_objects(kind, processed_map)
    if not new_objs:
        logging.info(f"No new ETL objects found for kind '{kind}'.")
        return 0

    if max_files > 0:
        new_objs = new_objs[-max_files:]

    count = 0
    for obj in new_objs:
        ok, rows = process_object(kind, obj)
        if ok:
            processed_map.setdefault(kind, []).append(obj.object_name)
            save_processed(processed_map)
            count += 1
        else:
            logging.warning(f"Processing failed for {obj.object_name}, will retry next run.")
    logging.info(f"[+] Processed {count} new object(s) for kind '{kind}'.")
    return count

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser(description="Feature-engineering worker for ETL outputs.")
    parser.add_argument("--auto", action="store_true", help="Process all kinds (new ETL objects).")
    parser.add_argument("--kind", choices=KIND_LIST, help="Process single kind")
    parser.add_argument("--max", type=int, default=0, help="Max files per kind to process (0 = all)")
    args = parser.parse_args()

    if args.auto:
        for k in KIND_LIST:
            process_latest_files(k, max_files=args.max)
    elif args.kind:
        process_latest_files(args.kind, max_files=args.max)
    else:
        parser.print_help()

    DB_CUR.close()
    DB_CONN.close()

if __name__ == "__main__":
    main()
