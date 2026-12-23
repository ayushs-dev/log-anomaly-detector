import json
import pickle
import subprocess
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- 1. LOAD TRAINED MODEL INTO MEMORY ON STARTUP ---
with open("pi_anomaly_model.pkl", "rb") as f:
    artifacts = pickle.load(f)

miner = artifacts["miner"]
model = artifacts["model"]
top_ids = artifacts["top_ids"]

app = FastAPI(title="Pi 5 Zero-Regex Log Anomaly API")

# Allow your website (and local testing) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Later we will lock this down to ["https://ayushbuilds.dev"]
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. HELPER FUNCTIONS ---
def extract_features(event_ids):
    total = len(event_ids)
    if total == 0:
        return [0] * (4 + len(top_ids))
    unknown_count = sum(1 for eid in event_ids if eid == 0)
    unknown_ratio = unknown_count / total
    unique_templates = len(set(event_ids))
    top_counts = [event_ids.count(tid) for tid in top_ids]
    return [total, unknown_count, unknown_ratio, unique_templates] + top_counts

def evaluate_logs(log_lines: list[str]):
    if not log_lines:
        return {
            "status": "NORMAL",
            "score": 0.0,
            "unknown_ratio": 0.0,
            "total_logs": 0,
            "details": [],
        }

    event_ids = []
    line_details = []

    for msg in log_lines:
        cluster = miner.match(msg)
        if cluster:
            event_ids.append(cluster.cluster_id)
            line_details.append({
                "log": msg,
                "is_unknown": False,
                "template": cluster.get_template(),
            })
        else:
            event_ids.append(0)
            line_details.append({
                "log": msg,
                "is_unknown": True,
                "template": "UNSEEN_TEMPLATE",
            })

    feats = extract_features(event_ids)
    unknown_ratio = feats[2]
    iforest_score = float(model.decision_function([feats])[0])
    final_score = round(iforest_score - (0.5 * unknown_ratio), 4)

    return {
        "status": "ANOMALY" if final_score < 0 else "NORMAL",
        "score": final_score,
        "unknown_ratio": round(unknown_ratio, 4),
        "total_logs": len(log_lines),
        "details": line_details,
    }

# --- 3. API ENDPOINTS ---
class LogBatch(BaseModel):
    logs: list[str]

@app.get("/live-status")
def get_live_pi_status():
    """Reads the last 5 minutes of real logs from this Raspberry Pi 5 and scores them."""
    cmd = ["journalctl", "--since", "5 minutes ago", "--output=json", "--no-pager"]
    raw_output = subprocess.check_output(cmd, text=True)

    recent_logs = []
    for line in raw_output.splitlines():
        entry = json.loads(line)
        msg = entry.get("MESSAGE")
        if isinstance(msg, str):
            recent_logs.append(msg)

    result = evaluate_logs(recent_logs)
    result["host"] = "raspberry-pi-5"
    return result

@app.post("/analyze")
def analyze_custom_logs(batch: LogBatch):
    """Scores any custom batch of logs (powers the Chaos Playground on ayushbuilds.dev)."""
    return evaluate_logs(batch.logs)
