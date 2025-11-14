import os
import io
import json
import pickle
import boto3
import psycopg2
import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from uuid import uuid4
from psycopg2.extras import Json
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve

# Load environment variables
load_dotenv()

MINIO_HOST = os.getenv("MINIO_HOST")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET", "netsec")

DB_HOST = os.getenv("PG_HOST")
DB_NAME = os.getenv("PG_DB")
DB_USER = os.getenv("PG_USER")
DB_PASSWORD = os.getenv("PG_PASS")
DB_PORT = int(os.getenv("PG_PORT"))
print(f"[INFO] Connecting to MinIO at http://{MINIO_HOST}")
s3 = boto3.client(
    "s3",
    endpoint_url=f"http://{MINIO_HOST}",
    aws_access_key_id=MINIO_ACCESS_KEY,
    aws_secret_access_key=MINIO_SECRET_KEY,
    region_name="us-east-1"
)
print("[OK] MinIO connection successful")

# PostgreSQL Setup
def get_pg_conn():
    return psycopg2.connect(
        host=DB_HOST,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        port=DB_PORT
    )

def init_alerts_table():
    schema = """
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
    """
    conn = get_pg_conn()
    cur = conn.cursor()
    cur.execute(schema)
    conn.commit()
    cur.close()
    conn.close()
    print("[OK] Alerts table initialized.")


# PostgreSQL models table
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


# Fusion + Calibration
class FusionCalibrator:
    def __init__(self, method="logistic", calibration="sigmoid",
                 s3_bucket="netsec", s3_prefix="fusion/"):
        self.method = method
        self.calibration = calibration
        self.model = None
        self.weights = None
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix

    def fit(self, gnn_scores, seq_scores, labels=None, weights=(0.5, 0.5)):
        X = np.vstack([gnn_scores, seq_scores]).T

        if self.method == "weighted":
            self.weights = weights
            return self._weighted_fusion(X)

        elif self.method == "logistic":
            if labels is None:
                raise ValueError("Labels required for logistic fusion.")

            base_model = LogisticRegression(max_iter=200)
            if self.calibration in ["sigmoid", "isotonic"]:
                self.model = CalibratedClassifierCV(base_model,
                                                    method=self.calibration,
                                                    cv=3)
            else:
                self.model = base_model

            self.model.fit(X, labels)
            return self.model.predict_proba(X)[:, 1]
        else:
            raise ValueError(f"Unknown fusion method: {self.method}")

    def _weighted_fusion(self, X):
        w_gnn, w_seq = self.weights
        fused = w_gnn * X[:, 0] + w_seq * X[:, 1]
        return (fused - fused.min()) / (fused.max() - fused.min() + 1e-9)

    def predict(self, gnn_scores, seq_scores):
        X = np.vstack([gnn_scores, seq_scores]).T
        if self.method == "weighted":
            return self._weighted_fusion(X)
        return self.model.predict_proba(X)[:, 1]

    def find_threshold(self, scores, labels,
                       target_pr=0.75, max_fp_per_day=5, events_per_day=100000):
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        best_thr, best_prec = 0.5, 0.0

        for thr, prec in zip(thresholds, precision[:-1]):
            neg_count = np.sum(labels == 0)
            fp_rate = (1 - prec) * neg_count / len(labels)
            est_fp_day = fp_rate * events_per_day

            if prec >= target_pr and est_fp_day <= max_fp_per_day:
                best_thr, best_prec = thr, prec
                break

        return best_thr, best_prec

    def save_artifacts(self, threshold, metadata, model_name="fusion_v2"):
        ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        date_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()
        s3_key_model = f"{self.s3_prefix}{date_folder}/{model_name}_{ts}.pkl"
        s3_key_meta = f"{self.s3_prefix}{date_folder}/{model_name}_{ts}.json"

        model_blob = pickle.dumps(self.model)
        s3.put_object(Bucket=self.s3_bucket, Key=s3_key_model, Body=model_blob)
        s3.put_object(Bucket=self.s3_bucket, Key=s3_key_meta,
                      Body=json.dumps(metadata).encode("utf-8"))

        print(f"[OK] Saved model → s3://{self.s3_bucket}/{s3_key_model}")
        print(f"[OK] Metadata → s3://{self.s3_bucket}/{s3_key_meta}")

        # Insert into PostgreSQL models table
        ensure_models_table()
        insert_model_record(
            name=model_name,
            version=ts,
            type_="fusion",
            artifact_uri=f"s3://{self.s3_bucket}/{s3_key_model}",
            config={"fusion_method": self.method, "calibration": self.calibration},
            metrics=metadata.get("metrics", {}),
            status="staging"
        )

        return s3_key_model, s3_key_meta


# Runner
def run_fusion():
    init_alerts_table()

    # Load GNN scores
    gnn_obj = s3.get_object(Bucket=S3_BUCKET, Key="models/gnn/04-11-2025-tue/host_scores.parquet")
    gnn_df = pd.read_parquet(io.BytesIO(gnn_obj['Body'].read()))
    print(f"[INFO] Loaded GNN scores → s3://{S3_BUCKET}/models/gnn/04-11-2025-tue/host_scores.parquet")
    print("GNN columns:", gnn_df.columns.tolist())

    # Load SEQ scores
    seq_obj = s3.get_object(Bucket=S3_BUCKET, Key="models/seq/04-11-2025-tue/flow_sequences.parquet")
    seq_df = pd.read_parquet(io.BytesIO(seq_obj['Body'].read()))
    print(f"[INFO] Loaded SEQ scores → s3://{S3_BUCKET}/models/seq/04-11-2025-tue/flow_sequences.parquet")
    print("SEQ columns:", seq_df.columns.tolist())

    # ---------------------------
    # Fix SEQ columns for merge
    # ---------------------------
    if 'host' in seq_df.columns:
        seq_df = seq_df.rename(columns={'host': 'host_id'})
    if 'label' not in seq_df.columns:
        seq_df['label'] = 0
    if 'sequence' in seq_df.columns:
        seq_df['calibrated_seq_prob'] = seq_df['sequence'].apply(lambda x: float(x) if isinstance(x, (int, float)) else 0.5)

    required_cols = ['host_id', 'label', 'calibrated_seq_prob']
    missing_cols = [c for c in required_cols if c not in seq_df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns for merge: {missing_cols}")

    # Merge GNN + SEQ
    df = pd.merge(gnn_df, seq_df, on=['host_id', 'label'], suffixes=('_gnn', '_seq'))

    # Prepare scores
    df["gnn_score"] = df[["calibrated_sage_prob", "calibrated_gat_prob"]].max(axis=1)
    df["seq_score"] = df["calibrated_seq_prob"]
    labels = df["label"].values

    method = "logistic" if len(np.unique(labels)) > 1 else "weighted"
    if method == "weighted":
        print("[WARN] Only one class in labels, using weighted fusion instead of logistic fusion.")

    fuser = FusionCalibrator(method=method, calibration="sigmoid",
                             s3_bucket=S3_BUCKET, s3_prefix="fusion/")
    fused_scores = fuser.fit(df["gnn_score"].values,
                             df["seq_score"].values,
                             labels if method == "logistic" else None)

    if method == "logistic":
        thr, prec = fuser.find_threshold(fused_scores, labels,
                                         target_pr=0.75,
                                         max_fp_per_day=5,
                                         events_per_day=100000)
    else:
        thr, prec = 0.5, None

    df["fused_score"] = fused_scores
    df["fused_alert"] = (fused_scores > thr).astype(int)

    # Save fused scores to MinIO
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    date_folder = datetime.utcnow().strftime("%d-%m-%Y-%a").lower()
    fusion_key = f"fusion/{date_folder}/fused_scores_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}.parquet"
    s3.put_object(Bucket=S3_BUCKET, Key=fusion_key, Body=buf.getvalue())
    print(f"[OK] Fused scores → s3://{S3_BUCKET}/{fusion_key}")

    # Save model and metadata (also inserts into models table)
    metadata = {
        "trained_on": datetime.utcnow().isoformat(),
        "fusion_method": fuser.method,
        "calibration": fuser.calibration,
        "threshold": thr,
        "metrics": {"precision": prec}
    }
    model_path, meta_path = fuser.save_artifacts(thr, metadata, model_name="fusion_v2")

    # Insert alerts into PostgreSQL
    conn = get_pg_conn()
    cur = conn.cursor()
    model_name = "fusion_v2"
    model_version = datetime.utcnow().strftime("%Y%m%d%H%M%S")

    for _, row in df[df["fused_alert"] == 1].iterrows():
        cur.execute("""
            INSERT INTO alerts (
                id, dt, first_seen, last_seen,
                entity_type, entity_id, class, score, threshold,
                model_name, model_version, mitre, sigma_rule, explanation_uri, status, tags
            )
            VALUES (%s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s)
        """, (
            str(uuid4()),
            datetime.utcnow().date(),
            datetime.utcnow(),
            datetime.utcnow(),
            "host",
            row["host_id"],
            "anomaly",
            float(row["fused_score"]),
            float(thr),
            model_name,
            model_version,
            json.dumps([{"tactic": "TA0007", "technique": "T1046"}]),
            None,
            f"s3://{S3_BUCKET}/{fusion_key}",
            "new",
            ["fusion"]
        ))

    conn.commit()
    cur.close()
    conn.close()
    print(f"[OK] Inserted {df['fused_alert'].sum()} alerts into PostgreSQL.")

    print(f"[DONE] Fusion completed. Threshold={thr:.3f}, Precision={prec}")


if __name__ == "__main__":
    run_fusion()
