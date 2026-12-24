import json
import os
import pickle
import subprocess
from typing import Annotated

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints

from detector import evaluate

MAX_LINES = 500
MAX_LINE_LENGTH = 2000

# Load the trained model on startup. Only load a model file you created yourself.
with open(os.environ.get("MODEL_PATH", "pi_anomaly_model.pkl"), "rb") as f:
    artifacts = pickle.load(f)
if "unseen_limit" not in artifacts:
    raise RuntimeError("Model file is out of date. Run train_pi_logs.py again.")

app = FastAPI(title="Pi 5 Log Anomaly API")

# CORS only restricts browsers. It is not authentication.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ayushbuilds.dev",
        "https://www.ayushbuilds.dev",
        "http://localhost:8000",
        "http://127.0.0.1:5500",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class LogBatch(BaseModel):
    logs: list[Annotated[str, StringConstraints(max_length=MAX_LINE_LENGTH)]] = Field(
        max_length=MAX_LINES
    )


@app.get("/live-status")
def get_live_pi_status():
    """Scores the last 5 minutes of this machine's journal. Returns no log text."""
    cmd = ["journalctl", "--since", "5 minutes ago", "--output=json", "--no-pager"]
    raw_output = subprocess.check_output(cmd, text=True, timeout=15)

    recent_logs = []
    for line in raw_output.splitlines():
        msg = json.loads(line).get("MESSAGE")
        if isinstance(msg, str):
            recent_logs.append(msg)

    result = evaluate(artifacts, recent_logs)
    del result["details"]  # raw lines can hold usernames, IPs and commands
    result["host"] = "raspberry-pi-5"
    return result


@app.post("/analyze")
def analyze_custom_logs(batch: LogBatch):
    """Scores a batch of logs sent by the caller."""
    return evaluate(artifacts, batch.logs)
