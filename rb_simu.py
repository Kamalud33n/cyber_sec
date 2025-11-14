#red_blue
from __future__ import annotations
import argparse, asyncio, json, random, os, time, uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import math

# ----------------------
# Config defaults
# ----------------------
WS_URL_DEFAULT = "ws://localhost:8000/ws/sim"
HTTP_INGEST_DEFAULT = "http://localhost:8000/ingest/logs"
OUT_DIR = "sim_output_dynamic"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------
# Util helpers
# ----------------------
def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

def make_event(kind: str, payload: Dict[str,Any]) -> Dict[str,Any]:
    return {
        "id": f"{kind}-{uuid.uuid4().hex[:10]}",
        "kind": kind,
        "ts": now_iso(),
        "payload": payload
    }

def rand_ip(v4=True) -> str:
    if v4:
        return ".".join(str(random.randint(1, 254)) for _ in range(4))
    # simple v6-ish pseudo
    return ":".join(f"{random.randint(0, 65535):x}" for _ in range(8))

def rand_port(low=1024, high=65535) -> int:
    return random.randint(low, high)

def hostname(prefix="host") -> str:
    return f"{prefix}-{random.randint(1,9999)}"

def hex_chunk(i: int) -> str:
    s = f"chunk{i:04d}"
    return s.encode("utf-8").hex()

def write_ndjson(path: str, records: List[Dict]):
    with open(path, "a") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

# ----------------------
# Attack generators (dynamic)
# ----------------------
async def generate_nmap_fast(rate_per_second: float) -> List[Dict]:
    # bursty: many ports in a short interval
    src = rand_ip()
    dst = rand_ip()
    n = max(30, int(rate_per_second * 2))  # number of ports this burst
    ports = random.sample(range(1, 65535), n)
    events = []
    for p in ports:
        payload = {"src": src, "dst": dst, "dst_port": p, "proto": "TCP", "bytes": random.randint(40,200)}
        events.append(make_event("nmap_scan", payload))
        # fine-grained sleep handled by orchestrator
    return events

async def generate_nmap_slow(total_ports: int = 80, duration_s: int = 600) -> List[Dict]:
    src = rand_ip()
    dst = rand_ip()
    # spread ports over duration -> orchestrator should pace these
    ports = random.sample(range(1, 65535), total_ports)
    events = []
    for p in ports:
        payload = {"src": src, "dst": dst, "dst_port": p, "proto": "TCP", "bytes": random.randint(40,200)}
        events.append(make_event("nmap_scan_slow", payload))
    return events

async def generate_smb_lateral() -> List[Dict]:
    src_host = hostname("host")
    dst_ip = rand_ip()
    filename = random.choice(["payload.exe","tool.tmp","secrets.db","installer.msi"])
    events = []
    steps = [
        ("SMB_CONNECT", {"src_host": src_host, "dst_ip": dst_ip}),
        ("FILE_WRITE", {"src_host": src_host, "dst_ip": dst_ip, "filename": filename, "size": random.randint(1024, 2_000_000)}),
        ("PROCESS_START", {"host": dst_ip, "proc_name": filename}),
        ("FILE_READ", {"host": dst_ip, "filename": "secrets.db"})
    ]
    for op, p in steps:
        events.append(make_event("smb_activity", {"op": op, **p}))
    return events

async def generate_dns_tunnel(chunks: int = 50, qps: int = 4) -> List[Dict]:
    src = rand_ip()
    domain = f"exfil-{random.randint(1,999)}.example.net"
    events = []
    for i in range(chunks):
        sub = hex_chunk(i + random.randint(0,9))
        qname = f"{sub}.{domain}"
        events.append(make_event("dns_query", {"src": src, "qname": qname, "rtype": "A"}))
    return events

async def generate_beaconing(count: int = 20, interval_s: int = 60) -> List[Dict]:
    host = hostname("beacon")
    domain = f"svc-{random.randint(1,999)}.example.net"
    events = []
    for i in range(count):
        events.append(make_event("beacon", {"host": host, "domain": domain, "interval_s": interval_s, "seq": i}))
    return events

# ----------------------
# Simulated detection (golden alerts) logic
# ----------------------
def detect_patterns(batch: List[Dict]) -> List[Dict]:
    """
    Lightweight in-simulator detection:
    - If many nmap_scan/nmap_scan_slow events with same src/dst in short batch -> port-scan
    - If smb_activity FILE_WRITE with exe + PROCESS_START soon after -> smb lateral alert
    - If many dns_query to same parent domain with long labels -> dns-tunnel
    - If repeated beacon events with consistent interval -> beacon alert
    Returns golden_alert events to be emitted.
    """
    alerts = []
    # aggregate simple stats
    by_pair = {}
    dns_domains = {}
    smb_writes = {}
    beacon_groups = {}

    for ev in batch:
        k = ev["kind"]
        p = ev["payload"]
        if k.startswith("nmap"):
            src = p.get("src")
            dst = p.get("dst")
            key = (src, dst)
            by_pair.setdefault(key, []).append(p.get("dst_port"))
        elif k == "dns_query":
            q = p.get("qname","")
            parent = ".".join(q.split(".")[-2:])
            dns_domains.setdefault(parent, []).append(q)
        elif k == "smb_activity":
            op = p.get("op","")
            if op == "FILE_WRITE" and p.get("filename","").endswith(".exe"):
                smb_writes[p.get("dst_ip")] = smb_writes.get(p.get("dst_ip"), 0) + 1
            if op == "PROCESS_START":
                # process start on dst host -> potential follow-up
                alerts.append(make_event("golden_alert", {"rule":"GS-SMB-LATERAL","desc":"SMB lateral detected","mitre":["T1021.002"]}))
        elif k == "beacon":
            domain = p.get("domain")
            h = p.get("host")
            beacon_groups.setdefault((h,domain), []).append(p.get("interval_s"))

    # port-scan checks
    for (src,dst), ports in by_pair.items():
        unique = len(set(ports))
        if unique >= 50:
            alerts.append(make_event("golden_alert", {"rule":"GS-NMAP-FAST","desc":"High-rate port scan","mitre":["T1046"], "src": src, "dst": dst, "count": unique}))
        elif unique >= 20:
            alerts.append(make_event("golden_alert", {"rule":"GS-NMAP-SLOW","desc":"Low-and-slow port scan","mitre":["T1046"], "src": src, "dst": dst, "count": unique}))

    # dns tunnel check: many long subdomains to same parent
    for parent, qs in dns_domains.items():
        long_labels = sum(1 for q in qs if any(len(part) > 30 for part in q.split(".")))
        if len(qs) >= 20 and long_labels >= 10:
            alerts.append(make_event("golden_alert", {"rule":"GS-DNS-TUNNEL","desc":"DNS tunneling suspected","mitre":["T1071.004"], "domain": parent, "queries": len(qs)}))

    # smb writes heavy
    for dstip, cnt in smb_writes.items():
        if cnt >= 1:
            alerts.append(make_event("golden_alert", {"rule":"GS-SMB-LATERAL","desc":"SMB executable write","mitre":["T1021.002"], "dst_ip": dstip, "writes": cnt}))

    # beacon periodicity: low variance implies beacon
    for (h,domain), intervals in beacon_groups.items():
        if len(intervals) >= 3:
            # variability metric
            avg = sum(intervals)/len(intervals)
            var = sum((x-avg)**2 for x in intervals)/len(intervals)
            if var < max(1.0, 0.05 * (avg**2)):  # heuristic
                alerts.append(make_event("golden_alert", {"rule":"GS-BEACON","desc":"Periodic beaconing","mitre":["T1071"], "host": h, "domain": domain, "count": len(intervals)}))

    return alerts

# ----------------------
# Delivery: WS / HTTP / FILE
# ----------------------
async def push_via_ws(records: List[Dict], ws_url: str, connect_timeout: float = 3.0) -> bool:
    try:
        import websockets
    except Exception:
        print("websockets not installed; skipping ws push")
        return False
    try:
        async with websockets.connect(ws_url, ping_interval=None) as ws:
            for r in records:
                await ws.send(json.dumps(r))
                await asyncio.sleep(0 if len(records) < 200 else 0.005)
        return True
    except Exception as e:
        # don't crash; return False to fallback
        print("ws push error:", e)
        return False

def push_via_http_sync(records: List[Dict], http_url: str, timeout: int = 10) -> bool:
    try:
        import requests
    except Exception:
        print("requests not installed; skipping http push")
        return False
    try:
        body = "\n".join(json.dumps(r) for r in records)
        resp = requests.post(http_url, data=body.encode("utf-8"), headers={"Content-Type":"application/x-ndjson"}, timeout=timeout)
        return 200 <= resp.status_code < 300
    except Exception as e:
        print("http push error:", e)
        return False

async def push_with_fallback(records: List[Dict], ws_url: str, http_url: str, fallback_dir: str):
    # try websocket (async)
    ok = await push_via_ws(records, ws_url)
    if ok:
        return True
    # http fallback (sync in thread)
    loop = asyncio.get_running_loop()
    ok = await loop.run_in_executor(None, push_via_http_sync, records, http_url)
    if ok:
        return True
    # file fallback
    groups: Dict[str,List[Dict]] = {}
    for r in records:
        groups.setdefault(r.get("kind","unknown"), []).append(r)
    for k, recs in groups.items():
        path = os.path.join(fallback_dir, f"{k}.ndjson")
        write_ndjson(path, recs)
    print("wrote fallback ndjson into", fallback_dir)
    return False

# ----------------------
# Orchestrator: dynamic streaming loop
# ----------------------
async def orchestrator(modes: List[str],
                       ws_url: str,
                       http_url: str,
                       run_duration: Optional[int],
                       event_rate: float):
    """
    run_duration: seconds or None for infinite
    event_rate: average events per second (affects pacing)
    """
    start_ts = time.time()
    batch_window = max(0.5, 1.0 / max(0.1, event_rate))  # roughly control burst pacing
    print(f"[sim] starting dynamic simulation modes={modes} rate≈{event_rate}/s dur={run_duration or '∞'}")
    iteration = 0

    # main loop
    while True:
        iteration += 1
        now = time.time()
        if run_duration and (now - start_ts) >= run_duration:
            print("[sim] reached duration; stopping")
            return

        # pick an attack type probabilistically (weighted)
        choice = random.choices(
            population=["nmap_fast", "nmap_slow", "smb_lateral", "dns_tunnel", "beacon"],
            weights=[1.5, 1.0, 1.0, 1.2, 0.8],
            k=1
        )[0]
        if modes and choice not in modes:
            # pick allowed one
            choice = random.choice(modes)

        # generate events for chosen attack
        events: List[Dict] = []
        if choice == "nmap_fast":
            events = await generate_nmap_fast(rate_per_second=event_rate)
        elif choice == "nmap_slow":
            events = await generate_nmap_slow(total_ports=random.randint(30,120), duration_s=random.randint(300,1800))
        elif choice == "smb_lateral":
            events = await generate_smb_lateral()
        elif choice == "dns_tunnel":
            events = await generate_dns_tunnel(chunks=random.randint(20,120))
        elif choice == "beacon":
            events = await generate_beaconing(count=random.randint(5,30), interval_s=random.choice([20,30,60,120]))

        # optionally interleave blue-team benign noise
        noise = []
        if random.random() < 0.6:
            # generate some benign flows
            for _ in range(random.randint(1,5)):
                noise.append(make_event("flow", {"src": rand_ip(), "dst": rand_ip(), "proto": random.choice(["TCP","UDP"]), "bytes": random.randint(40,5000)}))

        batch = events + noise
        random.shuffle(batch)

        # simulated detection
        alerts = detect_patterns(batch)

        to_send = batch + alerts

        # push
        await push_with_fallback(to_send, ws_url, http_url, OUT_DIR)

        # pacing: respect event_rate with jitter
        # send few events then sleep small interval (dynamic)
        # compute approx sleep to maintain event_rate
        total_events = max(1, len(to_send))
        desired_time = total_events / max(0.1, event_rate)
        jitter = random.uniform(0.1, 0.6)
        sleep_time = max(0.01, desired_time * jitter)
        # but don't sleep too long between iteration bursts
        await asyncio.sleep(min(sleep_time, 5.0))

# ----------------------
# CLI & entrypoint
# ----------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="all", help="comma separated modes or 'all' (nmap_fast,nmap_slow,smb_lateral,dns_tunnel,beacon)")
    p.add_argument("--duration", type=int, default=60, help="run duration in seconds (0 for infinite). default=60")
    p.add_argument("--rate", type=float, default=10.0, help="approx events per second overall (higher => more events)")
    p.add_argument("--ws", default=WS_URL_DEFAULT, help="websocket url")
    p.add_argument("--http", default=HTTP_INGEST_DEFAULT, help="http ingest url")
    return p.parse_args()

def main():
    args = parse_args()
    modes = []
    if args.mode and args.mode != "all":
        modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    else:
        modes = []  # empty means allow all

    run_duration = args.duration if args.duration > 0 else None
    try:
        asyncio.run(orchestrator(modes, args.ws, args.http, run_duration, event_rate=args.rate))
    except KeyboardInterrupt:
        print("interrupted by user; exiting")

if __name__ == "__main__":
    main()
