# workers/tasks.py
import time
import json
import random
import os

import redis
from celery import Celery
from celery.exceptions import MaxRetriesExceededError

# import your celery app (adjust path if needed)
from workers.celery_app import celery_app

# Redis client
REDIS_HOST = os.environ.get("REDIS_HOST", "redis")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
REDIS_DB = int(os.environ.get("REDIS_DB", 0))
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True)

# Keys
TASK_STATUS_HASH = "etl:task_status"
TASK_RETRIES_HASH = "etl:task_retries"
PARTITIONS_QUEUE = "etl:partitions_queue"


def set_task_status(task_id, status, partition=None, info=None):
    payload = {"status": status, "partition": partition, "info": info, "ts": time.time()}
    try:
        r.hset(TASK_STATUS_HASH, task_id, json.dumps(payload))
    except Exception:
        # fail-safe: don't crash task on metrics/state write failure
        pass


def incr_task_retries(task_name):
    try:
        r.hincrby(TASK_RETRIES_HASH, task_name, 1)
    except Exception:
        pass


@celery_app.task(bind=True, max_retries=3, default_retry_delay=10)
def score_partition(self, partition_id, metadata=None):
    """
    Process (score) a partition. Replace the simulated work with real logic.
    """
    task_id = getattr(self.request, "id", None)
    task_name = self.name

    set_task_status(task_id, "started", partition=partition_id)

    try:
        # === Simulated work (replace with real scoring) ===
        time.sleep(random.uniform(0.2, 1.2))
        score = float(len(str(partition_id)) * random.random())
        # ==================================================

        # persist result where you need (DB / object store) — omitted here
        set_task_status(task_id, "success", partition=partition_id, info={"score": score})
        return {"partition": partition_id, "score": score}

    except Exception as exc:
        # increment retry counter for metrics
        incr_task_retries(task_name)

        # report retrying status with current retry count
        retries = getattr(self.request, "retries", 0)
        set_task_status(task_id, "retry", partition=partition_id,
                        info={"error": str(exc), "retries": retries})

        # retry with original exception; handle max-retries explicitly
        try:
            raise self.retry(exc=exc)
        except MaxRetriesExceededError:
            set_task_status(task_id, "failed", partition=partition_id, info={"error": str(exc)})
            # re-raise so Celery marks the task as failed
            raise


@celery_app.task(name="workers.discover_and_enqueue_new_partitions")
def discover_and_enqueue_new_partitions():
    """
    Pop up to `max_fetch` partition ids from the Redis list and enqueue scoring tasks.
    Adjust discovery logic to your source (MinIO listing, Kafka offsets, DB, etc.).
    """
    max_fetch = 10
    enqueued = 0

    for _ in range(max_fetch):
        try:
            partition_id = r.lpop(PARTITIONS_QUEUE)
        except Exception:
            partition_id = None

        if not partition_id:
            break

        # use apply_async if you want to control routing/eta/priority
        score_partition.delay(partition_id)
        enqueued += 1

    if enqueued == 0:
        # fallback / demo discovery (remove in prod)
        discovered = [f"auto-{int(time.time())}-{i}" for i in range(1)]
        for pid in discovered:
            score_partition.delay(pid)
            enqueued += 1

    return {"enqueued": enqueued}


@celery_app.task(bind=True)
def monitor_feature_drift(self):
    """Scheduled task to monitor feature drift"""
    try:
        from monitors.drift_monitor import FeatureDriftMonitor
        
        DB_CONFIG = {
            "host": os.getenv("PG_HOST"),
            "port": int(os.getenv("PG_PORT")),
            "database": os.getenv("PG_DB"),
            "user": os.getenv("PG_USER"),
            "password": os.getenv("PG_PASS")
        }
        
        monitor = FeatureDriftMonitor(DB_CONFIG)
        results = monitor.run_drift_detection()
        
        drift_count = sum(1 for r in results if r.drift_detected)
        print(f"Drift monitoring completed: {drift_count} drifts detected")
        
        return {"drift_detected": drift_count, "total_checked": len(results)}
        
    except Exception as e:
        print(f"Drift monitoring task failed: {e}")
        raise self.retry(exc=e)