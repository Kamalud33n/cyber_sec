#iflof/if_lof.py
import os
import tempfile
import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from minio import Minio
from dotenv import load_dotenv

# ---------------- Load environment ----------------
load_dotenv()
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)

# 🔹 Use one bucket for both input and output
FEATURE_BUCKET = os.getenv("FEATURE_BUCKET", "netsec")

# 🔹 Where feature-engineered logs are stored (input)
FEATURE_PREFIX = {
    "dns": "feature-eng/dns-logs/",
    "flow": "feature-eng/flow-logs/",
    "http": "feature-eng/http-logs/",
    "tls": "feature-eng/tls-logs/"
}

# 🔹 Where to store anomaly scores + models (output)
IFLOF_PREFIX = {
    "dns": "if&lof/dns/",
    "flow": "if&lof/flow/",
    "http": "if&lof/http/",
    "tls": "if&lof/tls/"
}

# ---------------- MinIO client ----------------
minio_client = Minio(
    os.getenv("MINIO_HOST", "localhost:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
    secure=False
)

# Ensure bucket exists
if not minio_client.bucket_exists(FEATURE_BUCKET):
    minio_client.make_bucket(FEATURE_BUCKET)
    logging.info(f"[+] Created bucket {FEATURE_BUCKET}")

# ---------------- Feature selection per log type ----------------
LOG_FEATURES = {
    "flow": ["bpp", "bps", "dir_ratio", "orig_degree", "resp_degree"],
    "dns": ["qname_len", "qname_entropy", "nxd_rate", "new_domain_ratio", "tld_rarity"],
    "http": ["path_entropy", "ua_rarity"],
    "tls": ["ja3_rarity", "ja3s_rarity", "sni_new_ratio", "issuer_novelty"]
}

# ---------------- Helpers ----------------
def download_latest_parquet(kind: str) -> pd.DataFrame:
    prefix = FEATURE_PREFIX[kind]
    objs = list(minio_client.list_objects(FEATURE_BUCKET, prefix=prefix, recursive=True))
    if not objs:
        logging.warning(f"[!] No Parquet files found for {kind}")
        return pd.DataFrame()
    latest_obj = max(objs, key=lambda x: x.last_modified)
    tmp_file = Path(tempfile.gettempdir()) / Path(latest_obj.object_name).name
    minio_client.fget_object(FEATURE_BUCKET, latest_obj.object_name, str(tmp_file))
    logging.info(f"[+] Downloaded {kind} Parquet: {latest_obj.object_name}")
    df = pd.read_parquet(tmp_file)
    return df

def upload_object(kind: str, filename: str, obj) -> None:
    """Upload model/scaler objects as pickle files under netsec/if&lof/{kind}/"""
    tmp_file = Path(tempfile.gettempdir()) / filename
    with open(tmp_file, "wb") as f:
        pickle.dump(obj, f)
    dest_path = f"{IFLOF_PREFIX[kind]}{filename}"
    minio_client.fput_object(FEATURE_BUCKET, dest_path, str(tmp_file))
    logging.info(f"[+] Uploaded {filename} → {dest_path}")

# ---------------- IF / LOF Scoring ----------------
def score_anomalies(df: pd.DataFrame, features: list, kind: str, contamination=0.01) -> pd.DataFrame:
    if df.empty or len(df) < 10:
        logging.warning(f"[!] Not enough data to score {kind}")
        return df

    # Select features and fill missing
    df_features = df[features].fillna(0)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(df_features)

    # Train IsolationForest
    if_model = IsolationForest(contamination=contamination, random_state=42)
    if_labels = if_model.fit_predict(X)
    df["if_score"] = pd.Series(if_labels).map({1: 0, -1: 1})

    # Train LocalOutlierFactor
    lof_model = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
    lof_labels = lof_model.fit_predict(X)
    df["lof_score"] = pd.Series(lof_labels).map({1: 0, -1: 1})

    # Combined label
    df["anomaly_label"] = ((df["if_score"] + df["lof_score"]) > 0).astype(int)

    # Save models and scaler
    upload_object(kind, f"{kind}_if_model.pkl", if_model)
    upload_object(kind, f"{kind}_lof_model.pkl", lof_model)
    upload_object(kind, f"{kind}_scaler.pkl", scaler)

    logging.info(f"[+] {kind} anomaly scoring complete. Total anomalies: {df['anomaly_label'].sum()}")
    return df

# ---------------- Pipeline execution ----------------
def run_pipeline(log_types=["flow", "dns", "http", "tls"], save_scored=True):
    for kind in log_types:
        df = download_latest_parquet(kind)
        if df.empty:
            continue
        features = LOG_FEATURES.get(kind, [])
        df_scored = score_anomalies(df, features, kind)

        if save_scored and not df_scored.empty:
            tmp_file = Path(tempfile.gettempdir()) / f"{kind}_scored.parquet"
            df_scored.to_parquet(tmp_file, index=False)
            dest_path = f"{IFLOF_PREFIX[kind]}{kind}_scored.parquet"
            minio_client.fput_object(FEATURE_BUCKET, dest_path, str(tmp_file))
            logging.info(f"[+] Uploaded scored DataFrame for {kind} → {dest_path}")

if __name__ == "__main__":
    run_pipeline()
