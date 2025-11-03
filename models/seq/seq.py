#models/seq/seq.py
import os
import json
import tempfile
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten
from minio import Minio
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import Json

load_dotenv()
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)

# ---------------- MinIO config ----------------
MINIO_HOST = os.getenv("MINIO_HOST")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
SEQ_BUCKET = os.getenv("SEQ_BUCKET", "netsec")
SEQ_PREFIX = "models/seq/"

LOCAL_TMP = Path(tempfile.gettempdir()) / "seq_tmp"
LOCAL_TMP.mkdir(parents=True, exist_ok=True)

minio_client = Minio(
    MINIO_HOST,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False
)
if not minio_client.bucket_exists(SEQ_BUCKET):
    minio_client.make_bucket(SEQ_BUCKET)
    logging.info(f"[+] Created bucket {SEQ_BUCKET}")

# ---------------- Database config ----------------
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB = os.getenv("PG_DB", "testdb")
PG_USER = os.getenv("PG_USER", "testuser")
PG_PASS = os.getenv("PG_PASS", "testuser")

def get_pg_conn():
    return psycopg2.connect(
        host=PG_HOST, port=PG_PORT, dbname=PG_DB,
        user=PG_USER, password=PG_PASS
    )

def ensure_models_table():
    query = """
    CREATE TABLE IF NOT EXISTS models (
        id BIGSERIAL PRIMARY KEY,
        name TEXT NOT NULL,
        version TEXT NOT NULL,
        type TEXT NOT NULL,
        artifact_uri TEXT NOT NULL,
        config JSONB NOT NULL,
        metrics JSONB,
        status TEXT NOT NULL DEFAULT 'staging',
        created_at TIMESTAMPTZ DEFAULT NOW(),
        UNIQUE(name, version)
    );
    """
    with get_pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
        conn.commit()

def insert_model_record(name, version, type_, artifact_uri, config, metrics=None, status="staging"):
    query = """
    INSERT INTO models (name, version, type, artifact_uri, config, metrics, status)
    VALUES (%s,%s,%s,%s,%s,%s,%s)
    ON CONFLICT (name, version) DO NOTHING;
    """
    with get_pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (
                name, version, type_, artifact_uri, Json(config),
                Json(metrics) if metrics else None, status
            ))
        conn.commit()

# ---------------- Data helpers ----------------
def ensure_ts_datetime(df, ts_col="ts"):
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True).dt.tz_convert(None)
    return df.dropna(subset=[ts_col])

def get_numeric_columns(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = ["id.orig_h", "ts"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in exclude_cols]

def aggregate_per_host(df, interval="5Min", ts_col="ts"):
    df = ensure_ts_datetime(df, ts_col)
    agg_cols = get_numeric_columns(df)
    grouped = df.groupby(["id.orig_h", pd.Grouper(key=ts_col, freq=interval)])[agg_cols].sum()
    return grouped.reset_index()

def create_sequences(df, seq_len=12, feature_cols=None, ts_col="ts"):
    if feature_cols is None:
        feature_cols = get_numeric_columns(df)
    sequences, hosts = [], []
    for host, df_host in df.groupby("id.orig_h"):
        df_host = df_host.sort_values(ts_col)
        data = df_host[feature_cols].values
        if data.shape[0] < 1: continue
        max_idx = max(1, data.shape[0] - seq_len + 1)
        for i in range(max_idx):
            seq_data = data[i:i + seq_len]
            if seq_data.shape[0] < seq_len:
                pad = seq_len - seq_data.shape[0]
                seq_data = np.pad(seq_data, ((0, pad), (0, 0)), mode="constant")
            sequences.append(seq_data)
            hosts.append(host)
    if not sequences:
        return np.empty((0, seq_len, len(feature_cols))), []
    return np.array(sequences), hosts

# ---------------- Model helpers ----------------
def build_tcn_model(input_shape):
    model = Sequential([
        Conv1D(32, 3, activation="relu", padding="same", input_shape=input_shape),
        Conv1D(16, 3, activation="relu", padding="same"),
        Flatten(),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def train_tcn(X, epochs=5, batch_size=16):
    model = build_tcn_model((X.shape[1], X.shape[2]))
    y = X[:, -1, 0]
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
    return model

def upload_file(local_path, remote_name):
    minio_client.fput_object(SEQ_BUCKET, f"{SEQ_PREFIX}{remote_name}", str(local_path))
    logging.info(f"Uploaded -> s3://{SEQ_BUCKET}/{SEQ_PREFIX}{remote_name}")

# ---------------- Main ----------------
def run_seq():
    ensure_models_table()

    objects = list(minio_client.list_objects(SEQ_BUCKET, prefix="feature-eng/flow-logs/", recursive=True))
    if not objects:
        logging.warning("No feature files found in MinIO")
        return

    latest_obj = max(objects, key=lambda x: x.last_modified)
    tmp_file = LOCAL_TMP / Path(latest_obj.object_name).name
    minio_client.fget_object(SEQ_BUCKET, latest_obj.object_name, str(tmp_file))
    df = pd.read_parquet(tmp_file)

    df_agg = aggregate_per_host(df)
    feature_cols = get_numeric_columns(df_agg)
    df_agg[feature_cols] = MinMaxScaler().fit_transform(df_agg[feature_cols])
    X, hosts = create_sequences(df_agg, seq_len=12, feature_cols=feature_cols)
    if X.size == 0:
        logging.warning("No sequences created")
        return

    model = train_tcn(X)
    model_file = LOCAL_TMP / "seq_model.h5"
    model.save(str(model_file))
    upload_file(model_file, "seq_model.h5")

    y_pred = model.predict(X, verbose=0).flatten()
    host_avg = pd.DataFrame({"host_id": hosts, "seq_score": y_pred}).groupby("host_id", as_index=False).mean()

    # Insert model record into DB
    insert_model_record(
        name="seq_tcn",
        version="v1",
        type_="sequence",
        artifact_uri=f"s3://{SEQ_BUCKET}/{SEQ_PREFIX}seq_model.h5",
        config={"seq_len": X.shape[1], "n_features": X.shape[2]},
        metrics={"n_hosts": len(host_avg)},
        status="staging"
    )

    logging.info(f"Sequence model trained and uploaded. DB record inserted. Avg score: {host_avg['seq_score'].mean():.4f}")
    return host_avg

if __name__ == "__main__":
    df_hosts = run_seq()
    if df_hosts is not None:
        print(df_hosts)
