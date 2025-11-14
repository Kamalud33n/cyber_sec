# seq_model.py (dynamic seq model + PostgreSQL logging)
import os
import tempfile
import logging
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten
from minio import Minio
from dotenv import load_dotenv
from datetime import datetime, timedelta
import psycopg2
from psycopg2.extras import Json

# -------- Load environment variables --------
load_dotenv()

MINIO_HOST = os.getenv("MINIO_HOST")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
BUCKET_NAME = os.getenv("MODEL_BUCKET", "netsec")

PG_HOST = os.getenv("PG_HOST")
PG_PORT = int(os.getenv("PG_PORT"))
PG_DB   = os.getenv("PG_DB")
PG_USER = os.getenv("PG_USER")
PG_PASS = os.getenv("PG_PASS")

LOCAL_STORY_DIR = Path("story_output")
LOCAL_STORY_DIR.mkdir(exist_ok=True)

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)

# -------- MinIO client --------
minio_client = Minio(
    MINIO_HOST,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False
)

if not minio_client.bucket_exists(BUCKET_NAME):
    minio_client.make_bucket(BUCKET_NAME)
    logging.info(f"Created bucket {BUCKET_NAME}")

# -------- PostgreSQL helpers --------
def get_pg_conn():
    return psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASS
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

# -------- Helper functions --------
def ensure_ts_datetime(df, ts_col='ts'):
    if ts_col not in df.columns:
        raise KeyError(f"Timestamp column '{ts_col}' not found in dataframe")
    df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce', utc=True).dt.tz_convert(None)
    return df.dropna(subset=[ts_col])

def get_numeric_columns(df, exclude_cols=['id.orig_h', 'ts']):
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    return [c for c in numeric_cols if c not in exclude_cols]

def aggregate_per_host(df, interval="5Min", ts_col='ts'):
    df = ensure_ts_datetime(df, ts_col=ts_col)
    agg_cols_present = get_numeric_columns(df)
    if not agg_cols_present:
        logging.warning("No numeric columns found; skipping aggregation.")
        return pd.DataFrame()
    grouped = df.groupby(['id.orig_h', pd.Grouper(key=ts_col, freq=interval)])[agg_cols_present].sum()
    df_agg = grouped.reset_index()
    logging.info(f"Aggregated columns: {agg_cols_present}")
    return df_agg

def create_sequences(df, seq_len=12, feature_cols=None, ts_col='ts'):
    if feature_cols is None:
        feature_cols = get_numeric_columns(df)
    if len(feature_cols) == 0 or df.empty:
        return np.empty((0,)), []
    sequences = []
    hosts = []
    for host, df_host in df.groupby('id.orig_h'):
        df_host = df_host.sort_values(ts_col)
        data = df_host[feature_cols].values
        if len(data) < 2:
            continue
        max_idx = max(1, len(data) - seq_len + 1)
        for i in range(max_idx):
            end_idx = i + seq_len
            seq_data = data[i:end_idx]
            if seq_data.shape[0] < seq_len:
                seq_data = np.pad(seq_data, ((0, seq_len - seq_data.shape[0]), (0, 0)), mode='constant')
            sequences.append(seq_data)
            hosts.append(host)
    if not sequences:
        return np.empty((0,)), []
    return np.array(sequences), hosts

def build_tcn_model(input_shape):
    model = Sequential()
    model.add(Conv1D(32, kernel_size=3, activation='relu', input_shape=input_shape))
    model.add(Conv1D(16, kernel_size=3, activation='relu'))
    model.add(Flatten())
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='mse')
    return model

def train_tcn(X, epochs=5, batch_size=16):
    input_shape = (X.shape[1], X.shape[2])
    model = build_tcn_model(input_shape)
    y = X[:, -1, 0]
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
    return model

def save_story(df_agg):
    story_path = LOCAL_STORY_DIR / "timeline_story.json"
    output = {}
    for host in df_agg['id.orig_h'].unique():
        df_host = df_agg[df_agg['id.orig_h'] == host].sort_values('ts')
        output[host] = df_host.to_dict(orient='records')
    with open(story_path, 'w') as f:
        json.dump(output, f, default=str, indent=2)
    logging.info(f"Story JSON saved locally: {story_path}")

def upload_file(local_path, remote_path):
    minio_client.fput_object(BUCKET_NAME, remote_path, str(local_path))
    logging.info(f"Uploaded s3://{BUCKET_NAME}/{remote_path}")

def save_sequences_parquet(X, hosts, df_agg, seq_name="sequences.parquet"):
    records = []
    seq_len = X.shape[1]
    feature_cols = df_agg.columns.drop(['id.orig_h', 'ts'])
    for host in np.unique(hosts):
        host_idxs = [i for i, h in enumerate(hosts) if h == host]
        df_host = df_agg[df_agg['id.orig_h'] == host].sort_values('ts')
        for i, h_idx in enumerate(host_idxs):
            ts_start = df_host['ts'].iloc[i]
            ts_end = df_host['ts'].iloc[min(i + seq_len - 1, len(df_host)-1)]
            records.append({
                "host": host,
                "ts_start": ts_start,
                "ts_end": ts_end,
                "sequence": X[h_idx].tolist()
            })
    if not records:
        return None
    df_seq = pd.DataFrame(records)
    local_path = LOCAL_STORY_DIR / seq_name
    df_seq.to_parquet(local_path, index=False)
    logging.info(f"Sequence Parquet saved locally: {local_path}")
    return local_path

def save_metrics_parquet_calibrated(X, hosts, df_agg, model, seq_len=12, metric_name="metrics.parquet"):
    records = []
    y_true = X[:, -1, 0]
    y_pred = model.predict(X, verbose=0).flatten()
    for i, host in enumerate(hosts):
        df_host = df_agg[df_agg['id.orig_h'] == host].sort_values('ts')
        ts_end = df_host['ts'].iloc[min(i + seq_len - 1, len(df_host)-1)]
        mse = float((y_true[i] - y_pred[i])**2)
        prob = float(y_pred[i])
        label = 1 if prob > 0.5 else 0
        records.append({
            "host_id": host,
            "timestamp": ts_end.isoformat(),
            "raw_seq_score": mse,
            "calibrated_seq_prob": prob,
            "label": label
        })
    df_metrics = pd.DataFrame(records)
    local_path = LOCAL_STORY_DIR / metric_name
    df_metrics.to_parquet(local_path, index=False)
    logging.info(f"Metrics Parquet saved locally: {local_path}")
    return local_path

# -------- Log type mapping --------
FOLDER_PREFIX = {
    "flow": "flow-logs/",
    "dns": "dns-logs/",
    "http": "http-logs/",
    "tls": "tls-logs/",
    "suricata": "suricata-logs/"
}

def get_date_folders():
    today = datetime.now()
    yesterday = today - timedelta(days=1)
    return [today.strftime("%d-%m-%Y-%a").lower(), yesterday.strftime("%d-%m-%Y-%a").lower()]

# -------- Main pipeline function --------
def run_seq():
    ensure_models_table()
    date_folders = get_date_folders()

    for kind, prefix in FOLDER_PREFIX.items():
        for date_folder in date_folders:
            try:
                source_prefix = f"feature-eng/{prefix}{date_folder}"
                objects = list(minio_client.list_objects(BUCKET_NAME, prefix=source_prefix, recursive=True))
                if not objects:
                    logging.warning(f"No objects found for {source_prefix}, trying next date...")
                    continue

                latest_obj = max(objects, key=lambda x: x.last_modified)
                tmp_file = Path(tempfile.gettempdir()) / Path(latest_obj.object_name).name
                minio_client.fget_object(BUCKET_NAME, latest_obj.object_name, str(tmp_file))
                logging.info(f"Loaded latest feature file: {latest_obj.object_name}")

                df = pd.read_parquet(tmp_file)
                if 'id.orig_h' not in df.columns:
                    logging.warning(f"Skipping {kind} logs: 'id.orig_h' column missing")
                    continue

                # Aggregate
                df_agg = aggregate_per_host(df, interval="5Min", ts_col='ts')
                if df_agg.empty:
                    logging.warning(f"No aggregated data for {kind} logs, skipping.")
                    continue

                save_story(df_agg)

                feature_cols = get_numeric_columns(df_agg)
                if not feature_cols:
                    logging.warning(f"No numeric features available for {kind}, skipping.")
                    continue

                scaler = MinMaxScaler()
                df_agg[feature_cols] = scaler.fit_transform(df_agg[feature_cols])

                # Sequences
                X, hosts = create_sequences(df_agg, seq_len=12, feature_cols=feature_cols, ts_col='ts')
                if X.size == 0:
                    logging.warning(f"No sequences generated for {kind}, skipping model training")
                    continue

                dest_prefix = f"models/seq/{date_folder}/"

                # Save sequences parquet
                seq_parquet_path = save_sequences_parquet(X, hosts, df_agg, seq_name=f"{kind}_sequences.parquet")
                if seq_parquet_path:
                    upload_file(seq_parquet_path, remote_path=f"{dest_prefix}{kind}_sequences.parquet")

                # Train TCN
                model = train_tcn(X)
                model_path = LOCAL_STORY_DIR / f"{kind}_tcn_model.h5"
                model.save(str(model_path), save_format='h5')
                upload_file(model_path, remote_path=f"{dest_prefix}{kind}_tcn_model.h5")

                # Compute calibrated metrics parquet
                metrics_path = save_metrics_parquet_calibrated(X, hosts, df_agg, model, seq_len=12, metric_name=f"{kind}_calibration.parquet")
                if metrics_path:
                    upload_file(metrics_path, remote_path=f"{dest_prefix}{kind}_calibration.parquet")

                # Insert model record into PostgreSQL
                insert_model_record(
                    name=f"{kind}_seq_tcn",
                    version="v1",
                    type_="sequence",
                    artifact_uri=f"s3://{BUCKET_NAME}/{dest_prefix}{kind}_tcn_model.h5",
                    config={"seq_len": X.shape[1], "n_features": X.shape[2]},
                    metrics={"n_hosts": len(hosts)},
                    status="staging"
                )

                logging.info(f" Finished processing {kind} logs for folder {date_folder}")
                break
            except Exception as e:
                logging.exception(f"Error processing {kind} logs in folder {date_folder}: {e}")
                continue

# -------- Manual Execution --------
if __name__ == "__main__":
    run_seq()