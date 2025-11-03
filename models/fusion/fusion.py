#model/fusion/fusion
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
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve

# ---------------------------
# Load environment variables
# ---------------------------
load_dotenv()

MINIO_HOST = os.getenv("MINIO_HOST")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET", "netsec")

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "netsec")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_PORT = os.getenv("DB_PORT", "5432")

print(f"[INFO] Connecting to MinIO at http://{MINIO_HOST}")
s3 = boto3.client(
    "s3",
    endpoint_url=f"http://{MINIO_HOST}",
    aws_access_key_id=MINIO_ACCESS_KEY,
    aws_secret_access_key=MINIO_SECRET_KEY,
    region_name="us-east-1"
)
print("[OK] MinIO connection successful")

# ---------------------------
# PostgreSQL Setup
# ---------------------------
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


# ---------------------------
# Fusion + Calibration
# ---------------------------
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
        s3_key_model = f"{self.s3_prefix}{model_name}_{ts}.pkl"
        s3_key_meta = f"{self.s3_prefix}{model_name}_{ts}.json"

        model_blob = pickle.dumps(self.model)
        s3.put_object(Bucket=self.s3_bucket, Key=s3_key_model, Body=model_blob)
        s3.put_object(Bucket=self.s3_bucket, Key=s3_key_meta,
                      Body=json.dumps(metadata).encode("utf-8"))

        print(f"[OK] Saved model → s3://{self.s3_bucket}/{s3_key_model}")
        print(f"[OK] Metadata → s3://{self.s3_bucket}/{s3_key_meta}")


# ---------------------------
# Runner
# ---------------------------
def run_fusion_calibration():
    init_alerts_table()

    gnn_obj = s3.get_object(Bucket=S3_BUCKET, Key="models/gnn/host_scores.parquet")
    gnn_df = pd.read_parquet(io.BytesIO(gnn_obj['Body'].read()))

    seq_obj = s3.get_object(Bucket=S3_BUCKET, Key="models/seq/flow_calibration.parquet")
    seq_df = pd.read_parquet(io.BytesIO(seq_obj['Body'].read()))

    df = pd.merge(gnn_df, seq_df, on=["host_id", "label"], suffixes=("_gnn", "_seq"))

    df["gnn_score"] = df[["calibrated_sage_prob", "calibrated_gat_prob"]].max(axis=1)
    df["seq_score"] = df["calibrated_seq_prob"]
    labels = df["label"].values

    if len(np.unique(labels)) < 2:
        print("[WARN] Only one class in labels, using weighted fusion instead of logistic fusion.")
        method = "weighted"
    else:
        method = "logistic"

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

    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    fusion_key = f"fusion/fused_scores_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}.parquet"
    s3.put_object(Bucket=S3_BUCKET, Key=fusion_key, Body=buf.getvalue())
    print(f"[OK] Fused scores → s3://{S3_BUCKET}/{fusion_key}")

    metadata = {
        "trained_on": datetime.utcnow().isoformat(),
        "fusion_method": fuser.method,
        "calibration": fuser.calibration,
        "threshold": thr,
        "metrics": {"precision": prec}
    }
    fuser.save_artifacts(thr, metadata, model_name="fusion_v2")

    # --------------------------------
    # Insert alerts into PostgreSQL
    # --------------------------------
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
    run_fusion_calibration()
