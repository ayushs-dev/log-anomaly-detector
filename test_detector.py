import importlib
import pickle
import random

import pytest
from fastapi.testclient import TestClient

from detector import evaluate, make_miner, train

ATTACK = [
    "Failed password for invalid user admin from 185.220.101.4 port 54321 ssh2",
    "Failed password for invalid user root from 185.220.101.4 port 54322 ssh2",
    "Failed password for invalid user test from 185.220.101.4 port 54323 ssh2",
    "Connection closed by authenticating user root 185.220.101.4 port 54324 [preauth]",
    "Failed password for invalid user ubuntu from 185.220.101.4 port 54325 ssh2",
]


def normal_window(rng):
    lines = []
    for _ in range(rng.randint(40, 60)):
        lines.append(rng.choice([
            f"Started Session {rng.randint(1, 9999)} of user pi.",
            f"DHCPACK from 192.168.1.{rng.randint(1, 254)}",
            "Daily apt download activities finished",
            f"CPU temperature {rng.randint(40, 60)} C",
        ]))
    return lines


@pytest.fixture(scope="module")
def artifacts():
    rng = random.Random(1)
    return train([normal_window(rng) for _ in range(50)])


def test_masking_merges_lines_that_differ_only_in_values():
    miner = make_miner()
    a = miner.add_log_message("Accepted key for user alice from 10.0.0.1 port 22")
    b = miner.add_log_message("Accepted key for user bob from fe80::1 port 2222")
    assert a["cluster_id"] == b["cluster_id"]
    assert "alice" not in b["template_mined"]


def test_attack_inside_busy_window_is_flagged(artifacts):
    window = normal_window(random.Random(2))
    result = evaluate(artifacts, window + ATTACK)
    assert result["status"] == "ANOMALY"
    assert "too_many_unseen_lines" in result["reasons"]


def test_normal_window_has_no_unseen_lines(artifacts):
    result = evaluate(artifacts, normal_window(random.Random(3)))
    assert result["unknown_count"] == 0
    assert "too_many_unseen_lines" not in result["reasons"]


def test_api(artifacts, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(artifacts))
    monkeypatch.setenv("MODEL_PATH", str(path))
    api = importlib.import_module("api")
    journal = '{"MESSAGE": "secret command by user pi"}\n'
    monkeypatch.setattr(api.subprocess, "check_output", lambda *a, **k: journal)
    client = TestClient(api.app)

    live = client.get("/live-status")
    assert live.status_code == 200
    assert "details" not in live.json()
    assert "secret" not in live.text

    assert client.post("/analyze", json={"logs": ATTACK}).status_code == 200
    assert client.post("/analyze", json={"logs": ["x"] * 501}).status_code == 422
    assert client.post("/analyze", json={"logs": ["x" * 2001]}).status_code == 422
