import json
import subprocess
import pickle
from collections import defaultdict

from detector import evaluate, train

# --- 1. PULL REAL LOGS FROM RASPBERRY PI 5 ---
print("Fetching last 3,000 logs from journalctl...")
cmd = ["journalctl", "-n", "3000", "--output=json", "--no-pager"]
raw_output = subprocess.check_output(cmd, text=True)

WINDOW_SECONDS = 300
windows = defaultdict(list)

for line in raw_output.splitlines():
    entry = json.loads(line)
    msg = entry.get("MESSAGE")
    ts_micro = entry.get("__REALTIME_TIMESTAMP")
    if not isinstance(msg, str) or not ts_micro:
        continue
    bucket = (int(ts_micro) // 1_000_000) // WINDOW_SECONDS
    windows[bucket].append(msg)

sorted_buckets = sorted(windows.keys())
print(f"Loaded {len(sorted_buckets)} time windows (5-min each).")

# --- 2. TRAIN AND SAVE ---
ordered = [windows[b] for b in sorted_buckets]
artifacts = train(ordered)
print(f"Discovered {len(artifacts['miner'].drain.clusters)} templates.")
print(f"A window with more than {artifacts['unseen_limit']} unseen lines is flagged.")

with open("pi_anomaly_model.pkl", "wb") as f:
    pickle.dump(artifacts, f)
print("Saved model to pi_anomaly_model.pkl")

# --- 3. SMOKE TEST: a recent window, then the same window with an SSH attack in it ---
# The recent window was part of training, so this is not an accuracy measurement.
attack_sample = [
    "Failed password for invalid user admin from 185.220.101.4 port 54321 ssh2",
    "Failed password for invalid user root from 185.220.101.4 port 54322 ssh2",
    "Failed password for invalid user test from 185.220.101.4 port 54323 ssh2",
    "Connection closed by authenticating user root 185.220.101.4 port 54324 [preauth]",
    "Failed password for invalid user ubuntu from 185.220.101.4 port 54325 ssh2",
]

for name, lines in [("Recent window", ordered[-1]),
                    ("With SSH attack", ordered[-1] + attack_sample)]:
    result = evaluate(artifacts, lines)
    print(f"{name}: {result['status']} (score: {result['score']:.4f}, "
          f"unseen: {result['unknown_count']}/{result['total_logs']})")
