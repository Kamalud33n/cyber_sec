# monitors/drift_monitor.py
import numpy as np
import pandas as pd
import logging
from scipy import stats
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import psycopg2
import json
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class DriftResult:
    feature: str
    psi_score: float
    kl_score: float
    drift_detected: bool
    severity: str
    baseline_stats: Dict
    current_stats: Dict

class FeatureDriftMonitor:
    def __init__(self, db_config: Dict, psi_threshold: float = 0.2, kl_threshold: float = 0.1):
        self.db_config = db_config
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        
        # Define key features to monitor for each log type
        self.feature_config = {
            "flow": ["bytes", "pkts", "bpp", "bps", "duration"],
            "dns": ["qname_len", "qname_entropy", "is_nxdomain"],
            "http": ["status", "uri_path_len", "method_encoded"],
            "tls": ["ja3_entropy", "cert_validity_days"]
        }
        
    def get_db_connection(self):
        return psycopg2.connect(**self.db_config)
    
    def calculate_psi(self, expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
        """Calculate Population Stability Index between expected and actual distributions"""
        try:
            # Handle empty arrays
            if len(expected) == 0 or len(actual) == 0:
                return 0.0
                
            # Create buckets based on expected data
            min_val = min(np.min(expected), np.min(actual))
            max_val = max(np.max(expected), np.max(actual))
            
            if min_val == max_val:
                return 0.0
                
            breakpoints = np.linspace(min_val, max_val, buckets + 1)
            
            # Calculate expected distribution
            expected_hist, _ = np.histogram(expected, bins=breakpoints)
            expected_perc = expected_hist / len(expected)
            expected_perc = np.clip(expected_perc, 1e-10, 1.0)  # Avoid division by zero
            
            # Calculate actual distribution  
            actual_hist, _ = np.histogram(actual, bins=breakpoints)
            actual_perc = actual_hist / len(actual)
            actual_perc = np.clip(actual_perc, 1e-10, 1.0)
            
            # Calculate PSI
            psi = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
            return float(psi)
            
        except Exception as e:
            logger.error(f"Error calculating PSI: {e}")
            return 0.0
    
    def calculate_kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Calculate KL Divergence between two distributions"""
        try:
            if len(p) == 0 or len(q) == 0:
                return 0.0
                
            # Create normalized histograms
            p_hist, _ = np.histogram(p, bins=20, density=True)
            q_hist, _ = np.histogram(q, bins=20, density=True)
            
            # Add small epsilon to avoid zeros
            epsilon = 1e-10
            p_hist = np.clip(p_hist, epsilon, 1.0)
            q_hist = np.clip(q_hist, epsilon, 1.0)
            
            # Calculate KL divergence
            kl = stats.entropy(p_hist, q_hist)
            return float(kl)
            
        except Exception as e:
            logger.error(f"Error calculating KL divergence: {e}")
            return 0.0
    
    def get_baseline_data(self, feature: str, log_type: str, days: int = 30) -> np.ndarray:
        """Get baseline data from historical feature sets"""
        try:
            conn = self.get_db_connection()
            query = """
            SELECT attributes->>%s as feature_value
            FROM feature_sets fs
            JOIN partitions p ON fs.source_object = p.s3_prefix
            WHERE p.source = %s 
            AND p.created_at >= NOW() - INTERVAL '%s days'
            AND attributes->>%s IS NOT NULL
            LIMIT 10000
            """
            
            with conn.cursor() as cur:
                cur.execute(query, (feature, log_type, days, feature))
                results = cur.fetchall()
                
            values = [float(row[0]) for row in results if row[0] is not None]
            return np.array(values)
            
        except Exception as e:
            logger.error(f"Error getting baseline data for {feature}: {e}")
            return np.array([])
    
    def get_current_data(self, feature: str, log_type: str, hours: int = 24) -> np.ndarray:
        """Get current data from recent feature sets"""
        try:
            conn = self.get_db_connection()
            query = """
            SELECT attributes->>%s as feature_value
            FROM feature_sets fs
            JOIN partitions p ON fs.source_object = p.s3_prefix
            WHERE p.source = %s 
            AND p.created_at >= NOW() - INTERVAL '%s hours'
            AND attributes->>%s IS NOT NULL
            LIMIT 5000
            """
            
            with conn.cursor() as cur:
                cur.execute(query, (feature, log_type, hours, feature))
                results = cur.fetchall()
                
            values = [float(row[0]) for row in results if row[0] is not None]
            return np.array(values)
            
        except Exception as e:
            logger.error(f"Error getting current data for {feature}: {e}")
            return np.array([])
    
    def check_feature_drift(self, feature: str, log_type: str) -> DriftResult:
        """Check drift for a single feature"""
        baseline_data = self.get_baseline_data(feature, log_type)
        current_data = self.get_current_data(feature, log_type)
        
        if len(baseline_data) < 100 or len(current_data) < 50:
            logger.warning(f"Insufficient data for drift detection: {feature}")
            return DriftResult(
                feature=feature,
                psi_score=0.0,
                kl_score=0.0,
                drift_detected=False,
                severity="low",
                baseline_stats={"count": len(baseline_data), "mean": 0, "std": 0},
                current_stats={"count": len(current_data), "mean": 0, "std": 0}
            )
        
        # Calculate drift metrics
        psi_score = self.calculate_psi(baseline_data, current_data)
        kl_score = self.calculate_kl_divergence(baseline_data, current_data)
        
        # Determine drift severity
        drift_detected = psi_score > self.psi_threshold or kl_score > self.kl_threshold
        
        if psi_score > 0.5 or kl_score > 0.3:
            severity = "high"
        elif psi_score > 0.25 or kl_score > 0.15:
            severity = "medium"
        else:
            severity = "low"
        
        return DriftResult(
            feature=feature,
            psi_score=psi_score,
            kl_score=kl_score,
            drift_detected=drift_detected,
            severity=severity,
            baseline_stats={
                "count": len(baseline_data),
                "mean": float(np.mean(baseline_data)),
                "std": float(np.std(baseline_data)),
                "min": float(np.min(baseline_data)),
                "max": float(np.max(baseline_data))
            },
            current_stats={
                "count": len(current_data),
                "mean": float(np.mean(current_data)),
                "std": float(np.std(current_data)),
                "min": float(np.min(current_data)),
                "max": float(np.max(current_data))
            }
        )
    
    def run_drift_detection(self) -> List[DriftResult]:
        """Run drift detection for all configured features"""
        all_results = []
        
        for log_type, features in self.feature_config.items():
            logger.info(f"Checking drift for {log_type} features: {features}")
            
            for feature in features:
                try:
                    result = self.check_feature_drift(feature, log_type)
                    all_results.append(result)
                    
                    if result.drift_detected:
                        logger.warning(
                            f"Drift detected in {log_type}.{feature}: "
                            f"PSI={result.psi_score:.3f}, KL={result.kl_score:.3f}, "
                            f"Severity={result.severity}"
                        )
                        
                except Exception as e:
                    logger.error(f"Error checking drift for {log_type}.{feature}: {e}")
        
        return all_results
    
    def create_drift_alert(self, drift_result: DriftResult, log_type: str):
        """Create a drift alert in the alerts table"""
        try:
            conn = self.get_db_connection()
            
            alert_id = str(np.random.uuid4())
            explanation = {
                "psi_score": drift_result.psi_score,
                "kl_score": drift_result.kl_score,
                "baseline_stats": drift_result.baseline_stats,
                "current_stats": drift_result.current_stats,
                "feature": drift_result.feature,
                "log_type": log_type
            }
            
            query = """
            INSERT INTO alerts (
                id, dt, first_seen, last_seen, entity_type, entity_id, class,
                score, threshold, model_name, model_version, mitre, sigma_rule,
                explanation_uri, status, tags
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            
            with conn.cursor() as cur:
                cur.execute(query, (
                    alert_id,
                    datetime.now().date(),
                    datetime.now(),
                    datetime.now(),
                    "feature",
                    f"{log_type}.{drift_result.feature}",
                    "drift_alert",
                    max(drift_result.psi_score, drift_result.kl_score),
                    0.2,  # threshold
                    "drift_monitor",
                    "v1",
                    json.dumps([{"tactic": "TA0040", "technique": "T1647"}]),  # Impact: Data Manipulation
                    None,
                    json.dumps(explanation),
                    "new",
                    ["drift", f"severity_{drift_result.severity}", log_type]
                ))
            
            conn.commit()
            logger.info(f"Created drift alert for {log_type}.{drift_result.feature}")
            
        except Exception as e:
            logger.error(f"Error creating drift alert: {e}")