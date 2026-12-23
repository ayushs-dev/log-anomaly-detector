"""Parsing, features and scoring shared by training and the API."""
import math

import numpy as np
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.ensemble import IsolationForest

UNSEEN_PENALTY = 0.5
MIN_UNSEEN_LIMIT = 3

# Applied in order, so the specific patterns come before the plain number one.
MASKS = [
    (r"(?<![\w:])(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}(?![\w:])", "MAC"),
    (r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\w)", "IP"),
    (r"(?<![\w:])(?:(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}"
     r"|(?:[0-9a-fA-F]{1,4}:)*:(?::[0-9a-fA-F]{1,4})+"
     r"|(?:[0-9a-fA-F]{1,4}:)+:(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?)(?![\w:])", "IP"),
    (r"(?<=\buser )[^\s,;:()]+", "USER"),
    (r"\b0x[0-9a-fA-F]+\b", "HEX"),
    (r"(?<![\w.])\d+(?![\w])", "NUM"),
]


def make_miner():
    config = TemplateMinerConfig()
    config.masking_instructions = [MaskingInstruction(p, name) for p, name in MASKS]
    return TemplateMiner(config=config)


def match_id(miner, message):
    """Return (event_id, cluster). ID 0 means the template was never seen."""
    # "fallback" avoids false "unseen" results from the tree search alone.
    cluster = miner.match(message, full_search_strategy="fallback")
    return (cluster.cluster_id, cluster) if cluster else (0, None)


def extract_features(event_ids, top_ids):
    total = len(event_ids)
    if total == 0:
        return [0] * (4 + len(top_ids))
    unknown = event_ids.count(0)
    return [total, unknown, unknown / total, len(set(event_ids))] + [
        event_ids.count(tid) for tid in top_ids
    ]


def _count_unseen(miner, window):
    return sum(1 for msg in window if match_id(miner, msg)[0] == 0)


def calibrate_unseen_limit(windows):
    """How many unseen lines a normal window has, measured on the newest 20%."""
    split = int(len(windows) * 0.8)
    miner = make_miner()
    for window in windows[:split]:
        for msg in window:
            miner.add_log_message(msg)
    counts = [_count_unseen(miner, w) for w in windows[split:]]
    return max(MIN_UNSEEN_LIMIT, math.ceil(np.quantile(counts, 0.95)))


def train(windows):
    """Train on a chronological list of windows, each a list of messages."""
    if len(windows) < 5:
        raise ValueError("Need at least 5 time windows of logs to train.")
    miner = make_miner()
    parsed = [[miner.add_log_message(m)["cluster_id"] for m in w] for w in windows]
    top = sorted(miner.drain.clusters, key=lambda c: c.size, reverse=True)[:10]
    top_ids = [c.cluster_id for c in top]
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(np.array([extract_features(ids, top_ids) for ids in parsed]))
    return {
        "miner": miner,
        "model": model,
        "top_ids": top_ids,
        "unseen_limit": calibrate_unseen_limit(windows),
    }


def evaluate(artifacts, log_lines):
    if not log_lines:
        return {"status": "NORMAL", "score": 0.0, "unknown_ratio": 0.0,
                "unknown_count": 0, "total_logs": 0, "reasons": [], "details": []}

    event_ids, details = [], []
    for msg in log_lines:
        event_id, cluster = match_id(artifacts["miner"], msg)
        event_ids.append(event_id)
        details.append({
            "log": msg,
            "is_unknown": cluster is None,
            "template": cluster.get_template() if cluster else "UNSEEN_TEMPLATE",
        })

    feats = extract_features(event_ids, artifacts["top_ids"])
    unknown_count, unknown_ratio = feats[1], feats[2]
    score = float(artifacts["model"].decision_function([feats])[0])
    score = round(score - UNSEEN_PENALTY * unknown_ratio, 4)

    reasons = []
    if score < 0:
        reasons.append("score_below_zero")
    # Catches a burst of new lines hidden inside an otherwise busy window.
    if unknown_count > artifacts["unseen_limit"]:
        reasons.append("too_many_unseen_lines")

    return {
        "status": "ANOMALY" if reasons else "NORMAL",
        "score": score,
        "unknown_ratio": round(unknown_ratio, 4),
        "unknown_count": unknown_count,
        "total_logs": len(log_lines),
        "reasons": reasons,
        "details": details,
    }
