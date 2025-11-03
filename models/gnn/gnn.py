#models/gnn/gnn.py
import os
import json
import logging
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from minio import Minio
import joblib
import psycopg2

# ML imports
import torch
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, GATConv, HeteroConv, Linear
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
import torch.nn.functional as F

from dotenv import load_dotenv
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------- configuration ----------------
MINIO_HOST = os.getenv("MINIO_HOST", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
RAW_BUCKET = os.getenv("RAW_BUCKET", "netsec")
MODEL_BUCKET = os.getenv("MODEL_BUCKET", "netsec")
MODEL_PREFIX = "models/gnn/"

FOLDER_PREFIX = {
    "dns": "feature-eng/dns-logs/",
    "flow": "feature-eng/flow-logs/",
    "http": "feature-eng/http-logs/",
    "tls": "feature-eng/tls-logs/",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- MinIO client ----------------
minio_client = Minio(
    MINIO_HOST,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False
)
if not minio_client.bucket_exists(MODEL_BUCKET):
    minio_client.make_bucket(MODEL_BUCKET)
    logging.info(f"[+] Created bucket {MODEL_BUCKET}")

TMP = Path(tempfile.mkdtemp(prefix="phase2_gnn_"))
logging.info(f"Using temp dir {TMP}")

# ---------------- PostgreSQL ----------------
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "testdb")
DB_USER = os.getenv("DB_USER", "testuser")
DB_PASS = os.getenv("DB_PASS", "testuser")

def get_db_conn():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT,
        dbname=DB_NAME, user=DB_USER, password=DB_PASS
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
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
        conn.commit()

def insert_model_record(name:str, version:str, type_:str, artifact_uri:str, config:dict, metrics:dict=None, status:str='staging'):
    query = """
    INSERT INTO models (name, version, type, artifact_uri, config, metrics, status)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (name, version) DO NOTHING;
    """
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (
                name, version, type_, artifact_uri,
                json.dumps(config), json.dumps(metrics or {}), status
            ))
        conn.commit()

# ---------------- utils ----------------
def load_latest_parquet_from_bucket(bucket: str, prefix: str) -> pd.DataFrame:
    objs = list(minio_client.list_objects(bucket, prefix=prefix, recursive=True))
    if not objs:
        logging.warning(f"No objects under s3://{bucket}/{prefix}")
        return pd.DataFrame()
    latest = max(objs, key=lambda x: x.last_modified)
    tmpfile = TMP / Path(latest.object_name).name
    minio_client.fget_object(bucket, latest.object_name, str(tmpfile))
    df = pd.read_parquet(tmpfile)
    logging.info(f"Loaded {len(df)} rows from s3://{bucket}/{latest.object_name}")
    return df

def prepare_node_features(df: pd.DataFrame, id_col: str) -> Tuple[pd.DataFrame, Dict[str,int], pd.Series]:
    if df is None or df.empty: return pd.DataFrame(), {}, pd.Series(dtype='datetime64[ns]')
    if id_col not in df.columns: raise ValueError(f"id column {id_col} not found")
    ts = pd.to_datetime(df['ts'], errors='coerce', utc=True) if 'ts' in df.columns else pd.Series([pd.NaT]*len(df))
    df[id_col] = df[id_col].astype(str)
    numeric = df.select_dtypes(include=[np.number]).fillna(0)
    if numeric.shape[1]==0: numeric = pd.DataFrame({"__dummy__": np.ones(len(df))})
    grouped = numeric.groupby(df[id_col]).mean()
    ids = list(grouped.index.astype(str))
    id2idx = {nid:i for i,nid in enumerate(ids)}
    grouped.index = grouped.index.astype(str)
    return grouped, id2idx, ts

# ---------------- build hetero graph ----------------
def build_hetero_graph(flow_df, dns_df, http_df, tls_df):
    data = HeteroData()
    host_feat_df, host_map, _ = prepare_node_features(flow_df, 'id.orig_h') if flow_df is not None and 'id.orig_h' in flow_df.columns else (pd.DataFrame(), {}, pd.Series())
    ip_feat_df, ip_map, _ = prepare_node_features(flow_df, 'id.resp_h') if flow_df is not None and 'id.resp_h' in flow_df.columns else (pd.DataFrame(), {}, pd.Series())
    domain_ids = []
    if dns_df is not None and 'qname' in dns_df.columns: domain_ids.extend(dns_df['qname'].dropna().astype(str).unique().tolist())
    if http_df is not None and 'host' in http_df.columns: domain_ids.extend(http_df['host'].dropna().astype(str).unique().tolist())
    if tls_df is not None and 'sni' in tls_df.columns: domain_ids.extend(tls_df['sni'].dropna().astype(str).unique().tolist())
    domain_ids = list(dict.fromkeys([d for d in domain_ids if d]))
    if domain_ids:
        numeric_dns = dns_df.select_dtypes(include=[np.number]).fillna(0) if dns_df is not None else pd.DataFrame()
        if numeric_dns.shape[1]==0: domain_feat_df = pd.DataFrame(np.ones((len(domain_ids),1)), index=domain_ids, columns=["__dummy__"])
        else:
            numeric_dns['qname'] = dns_df['qname'].astype(str) if 'qname' in dns_df.columns else pd.Series()
            domain_feat_df = numeric_dns.groupby('qname').mean()
            domain_feat_df = domain_feat_df.reindex(domain_ids).fillna(0)
        domain_map = {d:i for i,d in enumerate(domain_ids)}
    else: domain_feat_df, domain_map = pd.DataFrame(), {}

    # Scale features & convert to tensors
    scalers = {}
    node_feat_dfs = {'host': host_feat_df, 'ip': ip_feat_df, 'domain': domain_feat_df}
    for nt, df_nt in node_feat_dfs.items():
        if df_nt is None or df_nt.empty: df_nt = pd.DataFrame(np.zeros((0,1)), columns=['__dummy__'])
        scaler = StandardScaler()
        try: arr = scaler.fit_transform(df_nt.values)
        except Exception: arr = np.zeros((len(df_nt),1))
        scalers[nt] = scaler
        data[nt].x = torch.from_numpy(np.asarray(arr, dtype=np.float32)).contiguous()

    def make_edge_index(src_series, dst_series, src_map, dst_map):
        if src_series is None or dst_series is None or src_map is None or dst_map is None: return None
        src_mapped = src_series.astype(str).map(src_map).dropna().astype(int).values
        dst_mapped = dst_series.astype(str).map(dst_map).dropna().astype(int).values
        if len(src_mapped)==0 or len(dst_mapped)==0: return None
        return np.vstack([np.asarray(src_mapped, dtype=np.int64), np.asarray(dst_mapped, dtype=np.int64)])

    # Edges: flow, dns, http, tls
    if 'id.orig_h' in flow_df.columns and 'id.resp_h' in flow_df.columns and host_map and ip_map:
        edge = make_edge_index(flow_df['id.orig_h'], flow_df['id.resp_h'], host_map, ip_map)
        if edge is not None:
            data['host','flow','ip'].edge_index = torch.from_numpy(edge).long().contiguous()
            data['ip','rev_flow','host'].edge_index = torch.from_numpy(edge[[1,0],:]).long().contiguous()
    if dns_df is not None and 'id.orig_h' in dns_df.columns and 'qname' in dns_df.columns and host_map and domain_map:
        edge = make_edge_index(dns_df['id.orig_h'], dns_df['qname'], host_map, domain_map)
        if edge is not None:
            data['host','dns','domain'].edge_index = torch.from_numpy(edge).long().contiguous()
            data['domain','rev_dns','host'].edge_index = torch.from_numpy(edge[[1,0],:]).long().contiguous()
    if http_df is not None and 'id.orig_h' in http_df.columns and 'host' in http_df.columns and host_map and domain_map:
        edge = make_edge_index(http_df['id.orig_h'], http_df['host'], host_map, domain_map)
        if edge is not None:
            data['host','http','domain'].edge_index = torch.from_numpy(edge).long().contiguous()
            data['domain','rev_http','host'].edge_index = torch.from_numpy(edge[[1,0],:]).long().contiguous()
    if tls_df is not None and 'id.orig_h' in tls_df.columns and 'sni' in tls_df.columns and host_map and domain_map:
        edge = make_edge_index(tls_df['id.orig_h'], tls_df['sni'], host_map, domain_map)
        if edge is not None:
            data['host','tls','domain'].edge_index = torch.from_numpy(edge).long().contiguous()
            data['domain','rev_tls','host'].edge_index = torch.from_numpy(edge[[1,0],:]).long().contiguous()

    return data, {'host': host_map, 'ip': ip_map, 'domain': domain_map}, scalers, host_feat_df, ip_feat_df, domain_feat_df

# ---------------- Models ----------------
class HeteroGraphSAGE(nn.Module):
    def __init__(self, hidden_dim, out_dim, node_in_dims: Dict[str,int], edge_types=None):
        super().__init__()
        if edge_types is None:
            edge_types=[('host','flow','ip'),('host','dns','domain'),('host','http','domain'),('host','tls','domain'),
                        ('ip','rev_flow','host'),('domain','rev_dns','host'),('domain','rev_http','host'),('domain','rev_tls','host')]
        convs1 = {et: SAGEConv((-1,-1), hidden_dim) for et in edge_types}
        convs2 = {et: SAGEConv((-1,-1), out_dim) for et in edge_types}
        self.conv1 = HeteroConv(convs1, aggr='mean')
        self.conv2 = HeteroConv(convs2, aggr='mean')
        self.input_mlps = nn.ModuleDict({nt: Linear(dim, dim) for nt, dim in node_in_dims.items() if dim>0})
        self.act = nn.ReLU()

    def forward(self, x_dict, edge_index_dict):
        x = {nt:self.input_mlps[nt](x_in) if nt in self.input_mlps else x_in for nt, x_in in x_dict.items()}
        x = self.conv1(x, edge_index_dict)
        x = {k:self.act(v) for k,v in x.items()}
        x = self.conv2(x, edge_index_dict)
        return x

class HeteroGAT(nn.Module):
    def __init__(self, hidden_dim, out_dim, heads=2, edge_types=None):
        super().__init__()
        if edge_types is None:
            edge_types=[('host','flow','ip'),('host','dns','domain'),('host','http','domain'),('host','tls','domain'),
                        ('ip','rev_flow','host'),('domain','rev_dns','host'),('domain','rev_http','host'),('domain','rev_tls','host')]
        convs1 = {et: GATConv((-1,-1), hidden_dim, heads=heads, concat=True, add_self_loops=False) for et in edge_types}
        convs2 = {et: GATConv((-1,-1), out_dim, heads=1, concat=False, add_self_loops=False) for et in edge_types}
        self.conv1 = HeteroConv(convs1, aggr='mean')
        self.conv2 = HeteroConv(convs2, aggr='mean')
        self.act = nn.ReLU()

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k:self.act(v) for k,v in x.items()}
        x = self.conv2(x, edge_index_dict)
        return x

def make_decoders(node_feature_dims:Dict[str,int], embedding_dim:int):
    decoders = nn.ModuleDict()
    for nt, dim in node_feature_dims.items(): decoders[nt] = nn.Linear(embedding_dim, dim if dim>0 else 1)
    return decoders

# ---------------- training & scoring ----------------
def train_encoder_with_decoders(encoder, decoders, data:HeteroData, epochs=20, lr=1e-3):
    encoder, decoders = encoder.to(DEVICE), decoders.to(DEVICE)
    opt = torch.optim.Adam(list(encoder.parameters())+list(decoders.parameters()), lr=lr)
    for ep in range(epochs):
        encoder.train(); decoders.train(); opt.zero_grad()
        x_dict = {k:v.to(DEVICE) for k,v in data.x_dict.items()}
        edge_index_dict = {k:v.to(DEVICE) for k,v in data.edge_index_dict.items()}
        out = encoder(x_dict, edge_index_dict)
        loss = torch.tensor(0.0, device=DEVICE)
        for nt, emb in out.items():
            if nt not in data.x_dict: continue
            target = data[nt].x.to(DEVICE)
            if emb.shape[0]==0 or target.shape[0]==0 or nt not in decoders: continue
            recon = decoders[nt](emb)
            if recon.shape[1] != target.shape[1]:
                tgt = target
                if tgt.shape[1] > recon.shape[1]: tgt = tgt[:,:recon.shape[1]]
                else: tgt = torch.cat([tgt, torch.zeros((tgt.shape[0], recon.shape[1]-tgt.shape[1]), device=DEVICE)], dim=1)
                target = tgt
            loss = loss + F.mse_loss(recon, target)
        loss.backward(); opt.step()
        if (ep+1) % max(1,epochs//5)==0 or ep==epochs-1:
            logging.info(f"Epoch {ep+1}/{epochs} loss={loss.item():.6f}")
    return encoder, decoders

def compute_reconstruction_scores(encoder, decoders, data:HeteroData) -> Dict[str,np.ndarray]:
    encoder.eval(); decoders.eval()
    with torch.no_grad():
        x_dict = {k:v.to(DEVICE) for k,v in data.x_dict.items()}
        edge_index_dict = {k:v.to(DEVICE) for k,v in data.edge_index_dict.items()}
        out = encoder(x_dict, edge_index_dict)
    scores = {}
    for nt, emb in out.items():
        if nt not in data.x_dict: continue
        target = data[nt].x.to(DEVICE)
        if emb.shape[0]==0 or target.shape[0]==0: scores[nt]=np.array([]); continue
        recon = decoders[nt](emb)
        scores[nt] = torch.mean((recon-target).pow(2), dim=1).detach().cpu().numpy()
    return scores

# ---------------- pseudo labels ----------------
def generate_pseudo_labels(flow_df, dns_df, tls_df, host_map):
    labels = {idx:0 for _,idx in host_map.items()}
    if dns_df is not None and 'id.orig_h' in dns_df.columns and 'is_nxdomain' in dns_df.columns:
        nx = dns_df.groupby('id.orig_h')['is_nxdomain'].mean()
        for host,val in nx.items():
            hid = host_map.get(str(host))
            if hid is None: continue
            if val>=0.8: labels[hid]=1
    if tls_df is not None and 'ja3' in tls_df.columns and 'id.orig_h' in tls_df.columns:
        ja3_counts = tls_df['ja3'].value_counts(normalize=True)
        rare_ja3 = set(ja3_counts[ja3_counts<0.01].index.tolist())
        rare_hosts = tls_df[tls_df['ja3'].isin(rare_ja3)]['id.orig_h'].astype(str).unique()
        for host in rare_hosts:
            hid = host_map.get(str(host))
            if hid is not None: labels[hid]=1
    if flow_df is not None and all(c in flow_df.columns for c in ['orig_bytes','resp_bytes','duration','id.orig_h']):
        flow_df = flow_df.copy()
        flow_df['bytes'] = pd.to_numeric(flow_df['orig_bytes'].fillna(0)) + pd.to_numeric(flow_df['resp_bytes'].fillna(0))
        flow_df['duration'] = pd.to_numeric(flow_df['duration'].fillna(1))
        flow_df['bps'] = flow_df['bytes']/flow_df['duration'].clip(lower=1)
        mean_bps = flow_df.groupby('id.orig_h')['bps'].mean()
        thr = np.percentile(mean_bps.fillna(0).values, 99)
        for host,val in mean_bps.items():
            hid = host_map.get(str(host))
            if hid is not None and val>=thr: labels[hid]=1
    return labels

# ---------------- calibrator ----------------
def fit_calibrator(scores: np.ndarray, labels: np.ndarray) -> Tuple[LogisticRegression, Dict]:
    X = np.asarray(scores).reshape(-1,1); y = np.asarray(labels).astype(int)
    if len(y)==0 or len(np.unique(y))<2: return None, {}
    clf = LogisticRegression(max_iter=1000)
    try:
        Xtr, Xval, ytr, yval = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
        clf.fit(Xtr,ytr)
        probs = clf.predict_proba(Xval)[:,1]
        pr = average_precision_score(yval,probs)
        roc = roc_auc_score(yval,probs)
        precisions, recalls, _ = precision_recall_curve(yval, probs)
        pr_auc = auc(recalls, precisions)
        metrics = {"pr_auc": pr, "roc_auc": roc, "cal_pr_auc": pr_auc}
        return clf, metrics
    except Exception:
        clf.fit(X,y)
        probs = clf.predict_proba(X)[:,1]
        metrics = {"pr_auc": None, "roc_auc": None, "cal_pr_auc": None}
        return clf, metrics

# ---------------- persist helpers ----------------
def save_pickle_and_upload(obj, s3_path: str):
    tmp = TMP / Path(s3_path.replace("/","_")); joblib.dump(obj,tmp)
    minio_client.fput_object(MODEL_BUCKET, MODEL_PREFIX + s3_path, str(tmp))
    logging.info(f"Uploaded {s3_path} to {MODEL_BUCKET}/{MODEL_PREFIX}")

def save_tensor_state_and_upload(state, s3_path: str):
    tmp = TMP / Path(s3_path.replace("/","_")); torch.save(state,str(tmp))
    minio_client.fput_object(MODEL_BUCKET, MODEL_PREFIX + s3_path, str(tmp))
    logging.info(f"Uploaded {s3_path} to {MODEL_BUCKET}/{MODEL_PREFIX}")

def save_df_and_upload(df: pd.DataFrame, s3_path: str):
    tmp = TMP / Path(s3_path.replace("/","_")); df.to_parquet(str(tmp), index=False)
    minio_client.fput_object(MODEL_BUCKET, MODEL_PREFIX + s3_path, str(tmp))
    logging.info(f"Uploaded {s3_path} to {MODEL_BUCKET}/{MODEL_PREFIX}")

# ---------------- main ----------------
def main():
    ensure_models_table()

    flow_df = load_latest_parquet_from_bucket(RAW_BUCKET, FOLDER_PREFIX['flow'])
    dns_df = load_latest_parquet_from_bucket(RAW_BUCKET, FOLDER_PREFIX['dns'])
    http_df = load_latest_parquet_from_bucket(RAW_BUCKET, FOLDER_PREFIX['http'])
    tls_df = load_latest_parquet_from_bucket(RAW_BUCKET, FOLDER_PREFIX['tls'])
    data, maps, scalers, host_feat_df, ip_feat_df, domain_feat_df = build_hetero_graph(flow_df, dns_df, http_df, tls_df)
    logging.info(f"HeteroData node types: {data.node_types}, edge types: {data.edge_types}")
    
    node_feature_dims = {nt:int(data[nt].x.shape[1]) if hasattr(data[nt],'x') and data[nt].x is not None else 0 for nt in data.node_types}
    embedding_dim=32; hidden_dim=64

    sage_enc = HeteroGraphSAGE(hidden_dim, embedding_dim, node_feature_dims)
    decoders = make_decoders(node_feature_dims, embedding_dim)
    logging.info("Pretraining Hetero GraphSAGE encoder...")
    sage_trained, sage_decoders = train_encoder_with_decoders(sage_enc, decoders, data, epochs=20)
    sage_scores = compute_reconstruction_scores(sage_trained, sage_decoders, data)

    gat_enc = HeteroGAT(hidden_dim, embedding_dim)
    decoders_gat = make_decoders(node_feature_dims, embedding_dim)
    logging.info("Pretraining Hetero GAT encoder...")
    gat_trained, gat_decoders = train_encoder_with_decoders(gat_enc, decoders_gat, data, epochs=20)
    gat_scores = compute_reconstruction_scores(gat_trained, gat_decoders, data)

    host_map = maps.get('host',{}); inv_host_map = {v:k for k,v in host_map.items()}
    pseudo_labels_map = generate_pseudo_labels(flow_df, dns_df, tls_df, host_map)
    n_hosts = data['host'].num_nodes
    y_labels = np.array([pseudo_labels_map.get(i,0) for i in range(n_hosts)], dtype=int)
    logging.info(f"Pseudo-labels: {int(y_labels.sum())}/{len(y_labels)} positives")

    raw_sage_host = sage_scores.get('host', np.zeros(n_hosts))
    raw_gat_host = gat_scores.get('host', np.zeros(n_hosts))

    calibrators = {}
    if y_labels.sum()>0 and len(np.unique(y_labels))>1:
        clf_sage, _ = fit_calibrator(raw_sage_host, y_labels)
        clf_gat, _ = fit_calibrator(raw_gat_host, y_labels)
        calibrators['sage']=clf_sage; calibrators['gat']=clf_gat
    else: clf_sage=clf_gat=None

    df_hosts = pd.DataFrame({
        "host_id":[inv_host_map.get(i,f"host_{i}") for i in range(n_hosts)],
        "raw_sage_score": raw_sage_host,
        "raw_gat_score": raw_gat_host,
        "label": y_labels
    })
    if clf_sage is not None: df_hosts["calibrated_sage_prob"]=clf_sage.predict_proba(df_hosts["raw_sage_score"].values.reshape(-1,1))[:,1]
    else: df_hosts["calibrated_sage_prob"]=np.nan
    if clf_gat is not None: df_hosts["calibrated_gat_prob"]=clf_gat.predict_proba(df_hosts["raw_gat_score"].values.reshape(-1,1))[:,1]
    else: df_hosts["calibrated_gat_prob"]=np.nan

    # Save artifacts
    save_tensor_state_and_upload(sage_trained.state_dict(), "graphsage_state.pth")
    save_tensor_state_and_upload(gat_trained.state_dict(), "gat_state.pth")
    save_pickle_and_upload(sage_decoders.state_dict(), "sage_decoders.pkl")
    save_pickle_and_upload(gat_decoders.state_dict(), "gat_decoders.pkl")
    for nt, scaler in scalers.items(): save_pickle_and_upload(scaler, f"{nt}_scaler.pkl")
    if clf_sage is not None: save_pickle_and_upload(clf_sage, "sage_calibrator.pkl")
    if clf_gat is not None: save_pickle_and_upload(clf_gat, "gat_calibrator.pkl")
    save_df_and_upload(df_hosts, "host_scores.parquet")

    # Insert model record into DB
    insert_model_record(
        name="gnn_graphsage",
        version="v1",
        type_="gnn",
        artifact_uri=f"s3://{MODEL_BUCKET}/{MODEL_PREFIX}",
        config={"hidden_dim": hidden_dim, "embedding_dim": embedding_dim, "node_features": node_feature_dims},
        metrics={"hosts_trained": n_hosts},
        status="staging"
    )

    logging.info("Phase2 complete: models, scores, calibrators uploaded to MinIO and DB")

if __name__=="__main__":
    main()
