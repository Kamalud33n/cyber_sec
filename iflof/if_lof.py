import os
import tempfile
import logging
import pickle
from pathlib import Path
from datetime import datetime
from collections import Counter
import math
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from minio import Minio
from dotenv import load_dotenv
import tldextract
import hashlib
import psycopg2
import psycopg2.extras as extras

# ---------------- Environment ----------------
load_dotenv()
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)

FEATURE_BUCKET = os.getenv("FEATURE_BUCKET", "netsec")
FEATURE_PREFIX = {
    "dns": "feature-eng/dns-logs/",
    "flow": "feature-eng/flow-logs/",
    "http": "feature-eng/http-logs/",
    "tls": "feature-eng/tls-logs/",
}
IFLOF_PREFIX = {
    "dns": "if&lof/dns/",
    "flow": "if&lof/flow/",
    "http": "if&lof/http/",
    "tls": "if&lof/tls/",
}

LOG_FEATURES = {
    "flow": ["bpp", "bps", "dir_ratio", "orig_degree", "resp_degree"],
    "dns": ["qname_len", "qname_entropy", "nxd_rate", "new_domain_ratio", "tld_rarity"],
    "http": ["path_entropy", "ua_rarity"],
    "tls": ["ja3_rarity", "ja3s_rarity", "sni_new_ratio", "issuer_novelty"],
}

# ---------------- PostgreSQL Helpers ----------------

def get_pg_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST"),
        port=os.getenv("PG_PORT"),
        dbname=os.getenv("PG_DB"),
        user=os.getenv("PG_USER"),
        password=os.getenv("PG_PASS"),
    )


def init_postgres_table():
    try:
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS entities (
                        id TEXT PRIMARY KEY,
                        type TEXT NOT NULL,
                        attributes JSONB NOT NULL,
                        updated_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    """
                )
        logging.info("[+] PostgreSQL table 'entities' verified/created successfully.")
    except Exception as e:
        logging.error(f"[!] Failed to initialize PostgreSQL table: {e}")


# Run at startup
init_postgres_table()

# ---------------- MinIO ----------------
minio_client = Minio(
    os.getenv("MINIO_HOST"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
)
if not minio_client.bucket_exists(FEATURE_BUCKET):
    minio_client.make_bucket(FEATURE_BUCKET)

# ---------------- Helpers ----------------

def download_latest_parquet(kind: str) -> pd.DataFrame:
    today_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()
    prefix = f"{FEATURE_PREFIX[kind]}{today_folder}/"
    objs = list(minio_client.list_objects(FEATURE_BUCKET, prefix=prefix, recursive=True))
    if not objs:
        logging.warning(f"[!] No Parquet files for {kind} in {prefix}")
        return pd.DataFrame()
    latest_obj = max(objs, key=lambda x: x.last_modified)
    tmp_file = Path(tempfile.gettempdir()) / Path(latest_obj.object_name).name
    minio_client.fget_object(FEATURE_BUCKET, latest_obj.object_name, str(tmp_file))
    df = pd.read_parquet(tmp_file)
    logging.info(f"[+] Downloaded {kind} parquet: {latest_obj.object_name}")
    return df


def upload_object(kind: str, filename: str, obj) -> None:
    today_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()
    tmp_file = Path(tempfile.gettempdir()) / filename
    with open(tmp_file, "wb") as f:
        pickle.dump(obj, f)
    dest_path = f"{IFLOF_PREFIX[kind]}{today_folder}/{filename}"
    minio_client.fput_object(FEATURE_BUCKET, dest_path, str(tmp_file))
    logging.info(f"[+] Uploaded {filename} → {dest_path}")


# ---------------- Feature Engineering ----------------

def fingerprint(row: pd.Series) -> str:
    ts_val = 0
    try:
        for ts_col in ("ts", "timestamp", "time"):
            if ts_col in row and pd.notnull(row.get(ts_col)):
                ts_val = int(pd.Timestamp(row.get(ts_col)).timestamp())
                break
    except Exception:
        ts_val = 0

    parts = [
        str(row.get("id.orig_h", "")),
        str(row.get("id.resp_h", "")),
        str(row.get("id.orig_p", "")),
        str(row.get("id.resp_p", "")),
        str(ts_val),
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    cnt = Counter(s)
    total = sum(cnt.values())
    return -sum((v / total) * math.log2(v / total) for v in cnt.values())


def preprocess_flow(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "duration"):
        df[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0)
    df["bytes"] = df["orig_bytes"] + df["resp_bytes"]
    df["pkts"] = df["orig_pkts"] + df["resp_pkts"]
    df["bpp"] = df["bytes"] / df["pkts"].clip(lower=1)
    df["bps"] = df["bytes"] / df["duration"].clip(lower=0.001)
    if "_fp" not in df:
        df["_fp"] = df.apply(fingerprint, axis=1)
    for f in ("dir_ratio", "orig_degree", "resp_degree"):
        if f not in df.columns:
            df[f] = 0
    return df


def preprocess_dns(df: pd.DataFrame) -> pd.DataFrame:
    df["qname"] = df.get("qname", pd.Series([""] * len(df))).astype(str)
    df["qname_len"] = df["qname"].str.len()
    df["qname_entropy"] = df["qname"].apply(shannon_entropy)
    df["tld"] = df["qname"].apply(lambda x: tldextract.extract(x).suffix if x else "")
    if "_fp" not in df:
        df["_fp"] = df.apply(fingerprint, axis=1)
    for f in ("nxd_rate", "new_domain_ratio", "tld_rarity"):
        if f not in df.columns:
            df[f] = 0
    return df


def preprocess_http(df: pd.DataFrame) -> pd.DataFrame:
    df["uri"] = df.get("uri", pd.Series([""] * len(df))).astype(str)
    df["method"] = df.get("method", pd.Series([""] * len(df))).astype(str).str.upper()
    df["status"] = pd.to_numeric(df.get("status", 0), errors="coerce").fillna(0).astype(int)
    if "_fp" not in df:
        df["_fp"] = df.apply(fingerprint, axis=1)
    for f in ("path_entropy", "ua_rarity"):
        if f not in df.columns:
            df[f] = 0
    return df


def preprocess_tls(df: pd.DataFrame) -> pd.DataFrame:
    for c in (
        "sni",
        "ja3",
        "ja3s",
        "alpn",
        "cert_subject",
        "cert_issuer",
        "cert_not_before",
        "cert_not_after",
    ):
        if c not in df.columns:
            df[c] = None
    if "_fp" not in df:
        df["_fp"] = df.apply(fingerprint, axis=1)
    for f in ("ja3_rarity", "ja3s_rarity", "sni_new_ratio", "issuer_novelty"):
        if f not in df.columns:
            df[f] = 0
    return df


PREPROCESS_MAP = {
    "flow": preprocess_flow,
    "dns": preprocess_dns,
    "http": preprocess_http,
    "tls": preprocess_tls,
}

# ---------------- IF/LOF scoring ----------------

def score_anomalies(df: pd.DataFrame, features, kind: str, contamination=0.01) -> pd.DataFrame:
    df = df.copy()

    def ensure_labels(_df: pd.DataFrame) -> pd.DataFrame:
        for col in ("if_score", "lof_score", "anomaly_label"):
            if col not in _df.columns:
                _df[col] = 0
        return _df

    if df.empty or len(df) < 10:
        logging.warning(f"[!] Not enough data to score {kind}")
        return ensure_labels(df)

    df_features = df[features].fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(df_features)

    if_model = IsolationForest(contamination=contamination, random_state=42)
    df["if_score"] = pd.Series(if_model.fit_predict(X)).map({1: 0, -1: 1})

    lof_model = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
    df["lof_score"] = pd.Series(lof_model.fit_predict(X)).map({1: 0, -1: 1})

    df["anomaly_label"] = ((df["if_score"] + df["lof_score"]) > 0).astype(int)

    upload_object(kind, f"{kind}_if_model.pkl", if_model)
    upload_object(kind, f"{kind}_lof_model.pkl", lof_model)
    upload_object(kind, f"{kind}_scaler.pkl", scaler)

    logging.info(f"[+] {kind} scoring complete. Total anomalies: {int(df['anomaly_label'].sum())}")
    return ensure_labels(df)


# ---------------- Persist anomalies to Postgres ----------------

def upsert_entities(df_scored: pd.DataFrame, kind: str):
    if df_scored is None or df_scored.empty:
        logging.info(f"[-] No rows for {kind}; skipping upsert")
        return 0

    if "anomaly_label" not in df_scored.columns:
        logging.warning(
            f"[!] 'anomaly_label' missing for {kind}; cols={list(df_scored.columns)}. Skipping upsert."
        )
        return 0

    def to_json_safe(v):
        """Convert non-serializable types (Timestamp, numpy, etc.) to safe formats."""
        import numpy as np
        if isinstance(v, (pd.Timestamp, datetime)):
            return v.isoformat()
        elif isinstance(v, (np.integer, np.int64)):
            return int(v)
        elif isinstance(v, (np.floating, np.float32, np.float64)):
            return float(v)
        elif isinstance(v, (np.bool_)):
            return bool(v)
        elif pd.isna(v):
            return None
        elif isinstance(v, (list, dict, str, int, float, bool)) or v is None:
            return v
        else:
            return str(v)

    keep_cols = [c for c in df_scored.columns if c not in {"if_score", "lof_score"}]
    rows = []

    for idx, r in df_scored[df_scored["anomaly_label"] == 1].iterrows():
        entity_id = str(r.get("_fp")) or hashlib.sha1((kind + str(idx)).encode()).hexdigest()
        attributes = {k: to_json_safe(r[k]) for k in keep_cols}
        rows.append((entity_id, kind, json.dumps(attributes)))

    if not rows:
        logging.info(f"[-] No anomalies for {kind}; nothing to upsert")
        return 0

    try:
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                extras.execute_values(
                    cur,
                    """
                    INSERT INTO entities (id, type, attributes)
                    VALUES %s
                    ON CONFLICT (id)
                    DO UPDATE SET attributes = EXCLUDED.attributes, updated_at = NOW();
                    """,
                    rows,
                )
        logging.info(f"[+] Upserted {len(rows)} anomaly entities for {kind} → postgres")
        return len(rows)
    except Exception as e:
        logging.error(f"[!] Failed to upsert entities for {kind}: {e}")
        return 0



# ---------------- Pipeline ----------------

def run_pipeline(log_types=("flow", "dns", "http", "tls"), save_scored=True):
    total_upserts = 0
    for kind in log_types:
        df = download_latest_parquet(kind)
        if df.empty:
            continue

        preprocess_fn = PREPROCESS_MAP.get(kind)
        if preprocess_fn:
            try:
                df = preprocess_fn(df)
            except Exception as e:
                logging.error(f"[!] Preprocessing failed for {kind}: {e}")
                continue

        features = LOG_FEATURES.get(kind, [])
        if not features:
            logging.warning(f"[!] No features defined for {kind}")
            continue

        df_scored = score_anomalies(df, features, kind)

        # Debug schema visibility per kind
        logging.debug(f"[{kind}] columns after scoring: {list(df_scored.columns)}")

        if save_scored and not df_scored.empty:
            tmp_file = Path(tempfile.gettempdir()) / f"{kind}_scored.parquet"
            df_scored.to_parquet(tmp_file, index=False)
            today_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()
            dest_path = f"{IFLOF_PREFIX[kind]}{today_folder}/{kind}_scored.parquet"
            minio_client.fput_object(FEATURE_BUCKET, dest_path, str(tmp_file))
            logging.info(f"[+] Uploaded scored DF for {kind} → {dest_path}")

        total_upserts += upsert_entities(df_scored, kind)

    logging.info(f"[+] Pipeline complete. Total entities upserted: {total_upserts}")
    return total_upserts


def run_lof():
    return run_pipeline()


if __name__ == "__main__":
    run_pipeline()