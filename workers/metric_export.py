# wokers/celery_app.py
from celery import Celery
import os

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery(
    "etl",
    broker=os.environ.get("CELERY_BROKER_URL", REDIS_URL),
    backend=os.environ.get("CELERY_RESULT_BACKEND", REDIS_URL)
)

# autodiscover tasks in package
celery_app.autodiscover_tasks(['app.tasks'])

# schedule: run discover task every minute (adjustable)
celery_app.conf.beat_schedule = {
    'discover-new-partitions-every-minute': {
        'task': 'app.tasks.discover_and_enqueue_new_partitions',
        'schedule': 60.0,
        'args': ()
    },
}
celery_app.conf.timezone = 'UTC'