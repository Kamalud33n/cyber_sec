# workers/utils.py
import json
import time
from typing import Dict


def safe_json_loads(s: str, default=None):
    try:
        return json.loads(s)
    except Exception:
        return default


def ts_now():
    return int(time.time())