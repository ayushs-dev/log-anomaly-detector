import json
import os
import pickle
import stat

import pytest

import train_pi_logs


def fake_journal(tmp_path, monkeypatch, windows):
    """Put a stand-in journalctl on PATH that prints `windows` 5-minute windows."""
    data = tmp_path / "journal.jsonl"
    data.write_text("".join(
        json.dumps({"MESSAGE": f"Started Session {i} of user pi.",
                    "__REALTIME_TIMESTAMP": str((1_800_000_000 + w * 300) * 1_000_000)}) + "\n"
        for w in range(windows) for i in range(10)
    ))
    script = tmp_path / "journalctl"
    script.write_text(f'#!/bin/sh\ncat "{data}"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")


def test_writes_model_and_report_and_keeps_previous(tmp_path, monkeypatch):
    fake_journal(tmp_path, monkeypatch, windows=20)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"old model")

    train_pi_logs.main(["--output", str(model)])

    assert (tmp_path / "model.prev.pkl").read_bytes() == b"old model"
    assert "unseen_limit" in pickle.loads(model.read_bytes())
    report = json.loads((tmp_path / "model.report.json").read_text())
    assert report["entries"] == 200
    assert report["windows"] == 20
    assert report["requested_since"] == "14 days ago"


def test_too_little_data_leaves_the_model_alone(tmp_path, monkeypatch):
    fake_journal(tmp_path, monkeypatch, windows=2)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"old model")

    with pytest.raises(SystemExit, match="need at least 5"):
        train_pi_logs.main(["--output", str(model)])

    assert model.read_bytes() == b"old model"
