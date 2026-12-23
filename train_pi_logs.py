import json
import subprocess
import pickle
from collections import defaultdict
import numpy as np
from drain3 import TemplateMiner
from sklearn.ensemble import IsolationForest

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

# --- 2. STAGE 1: LOG PARSING (Drain3) ---
template_miner = TemplateMiner()
parsed_windows = []

for bucket in sorted_buckets:
    event_ids = []
    for msg in windows[bucket]:
        result = template_miner.add_log_message(msg)
        event_ids.append(result["cluster_id"])
    parsed_windows.append(event_ids)

# Keep ONLY the Top 10 most common templates for our scoreboard
top_clusters = sorted(template_miner.drain.clusters, key=lambda c: c.size, reverse=True)[:10]
top_ids = [c.cluster_id for c in top_clusters]
print(f"Tracking Top 10 templates out of {len(template_miner.drain.clusters)} discovered.")

# --- 3. STAGE 2: SMART FEATURE ENGINEERING (14 Dense Columns) ---
def extract_features(event_ids, top_template_ids):
    total = len(event_ids)
    if total == 0:
        return [0] * (4 + len(top_template_ids))

    unknown_count = sum(1 for eid in event_ids if eid == 0)
    unknown_ratio = unknown_count / total
    unique_templates = len(set(event_ids))
    top_counts = [event_ids.count(tid) for tid in top_template_ids]

    return [total, unknown_count, unknown_ratio, unique_templates] + top_counts

X_train = np.array([extract_features(w, top_ids) for w in parsed_windows])

# --- 4. STAGE 3: TRAIN ISOLATION FOREST ---
model = IsolationForest(contamination=0.05, random_state=42)
model.fit(X_train)

# Save everything needed for our future FastAPI server
with open("pi_anomaly_model.pkl", "wb") as f:
    pickle.dump({
        "miner": template_miner,
        "model": model,
        "top_ids": top_ids
    }, f)
print("Saved upgraded model to pi_anomaly_model.pkl")

# --- 5. TEST: NORMAL WINDOW vs. SIMULATED SSH ATTACK ---
normal_sample = windows[sorted_buckets[-1]]  # Most recent normal window
attack_sample = [
    "Failed password for invalid user admin from 185.220.101.4 port 54321 ssh2",
    "Failed password for invalid user root from 185.220.101.4 port 54322 ssh2",
    "Failed password for invalid user test from 185.220.101.4 port 54323 ssh2",
    "Connection closed by authenticating user root 185.220.101.4 port 54324 [preauth]",
    "Failed password for invalid user ubuntu from 185.220.101.4 port 54325 ssh2",
]

def score_logs(log_lines):
    eids = []
    for msg in log_lines:
        cluster = template_miner.match(msg)
        eids.append(cluster.cluster_id if cluster else 0)
    feats = extract_features(eids, top_ids)
    unknown_ratio = feats[2]

    iforest_score = model.decision_function([feats])[0]
    final_score = iforest_score - (0.5 * unknown_ratio)
    label = "ANOMALY" if final_score < 0 else "NORMAL"
    return label, final_score, unknown_ratio


norm_label, norm_score, norm_unk = score_logs(normal_sample)
atk_label, atk_score, atk_unk = score_logs(attack_sample)

print(f"\nRecent Normal Window: {norm_label} (score: {norm_score:.4f}, unknown: {norm_unk:.0%})")
print(f"Simulated SSH Attack: {atk_label} (score: {atk_score:.4f}, unknown: {atk_unk:.0%})")
