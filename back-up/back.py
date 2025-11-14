#!/usr/bin/env python3
import os
import logging
import time
from datetime import datetime
from etl.etl import run_etl_once
from etl.feature_eng import process_latest_files, KIND_LIST
from iflof.sig import run_sigma
from iflof.if_lof import run_pipeline as run_iflof
from models.fusion.fusion import run_fusion
from models.gnn.gnn import run_gnn
from models.seq.seq import run_seq

# ---------------- Environment ----------------
# Suppress TensorFlow GPU INFO logs to reduce console clutter
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ---------------- Logging ----------------
logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s",
    level=logging.INFO
)

# ---------------- Config ----------------
RUN_INTERVAL = 3 * 60  # seconds, configurable

# ---------------- Main Loop ----------------
def main_loop():
    logging.info(">>> Starting ETL & Modeling Pipeline Service")
    try:
        while True:
            cycle_start = time.time()
            logging.info("=== Starting full pipeline cycle ===")

            # 1️⃣ ETL
            logging.info("=== ETL batch ===")
            try:
                run_etl_once()
            except Exception as e:
                logging.exception(f"ETL failed: {e}")

            # 2️⃣ Feature Engineering
            logging.info("=== Feature Engineering batch ===")
            try:
                for kind in KIND_LIST:
                    process_latest_files(kind)
            except Exception as e:
                logging.exception(f"Feature Eng failed: {e}")

            # 3️⃣ Sigma Detection
            logging.info("=== Running Sigma detection ===")
            try:
                run_sigma()
            except Exception as e:
                logging.exception(f"Sigma Runner failed: {e}")

            # 4️⃣ IF/LOF Anomaly Scoring
            logging.info("=== Running IF/LOF anomaly scoring ===")
            try:
                run_iflof()
            except Exception as e:
                logging.exception(f"IF/LOF pipeline failed: {e}")

            # 5️⃣ Sequence Modeling
            logging.info("=== Running Sequence modeling ===")
            try:
                run_seq()
                logging.info("Sequence modeling completed.")
            except Exception as e:
                logging.exception(f"Sequence modeling failed: {e}")

            # 6️⃣ GNN Modeling
            logging.info("=== Running GNN modeling ===")
            try:
                run_gnn()
                logging.info("GNN modeling completed.")
            except Exception as e:
                logging.exception(f"GNN modeling failed: {e}")

            # 7️⃣ Fusion/Calibration
            logging.info("=== Running Fusion/Calibration pipeline ===")
            try:
                run_fusion()
                logging.info("Fusion pipeline completed.")
            except Exception as e:
                logging.exception(f"Fusion pipeline failed: {e}")

            # 8️⃣ Sleep until next cycle
            elapsed = time.time() - cycle_start
            sleep_time = max(0, RUN_INTERVAL - elapsed)
            logging.info(f"Cycle complete. Sleeping for {sleep_time:.1f} seconds...")
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        logging.info("Pipeline service stopped by user gracefully.")


# ---------------- CLI Run ----------------
if __name__ == "__main__":
    main_loop()
