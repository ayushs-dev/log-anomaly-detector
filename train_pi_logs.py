"""Train the model on a date range of this machine's journal."""
import argparse
import json
import os
import pickle
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone

from detector import evaluate, match_id, train

WINDOW_SECONDS = 300
MODEL_PATH = "pi_anomaly_model.pkl"

ATTACK_SAMPLE = [
    "Failed password for invalid user admin from 185.220.101.4 port 54321 ssh2",
    "Failed password for invalid user root from 185.220.101.4 port 54322 ssh2",
    "Failed password for invalid user test from 185.220.101.4 port 54323 ssh2",
    "Connection closed by authenticating user root 185.220.101.4 port 54324 [preauth]",
    "Failed password for invalid user ubuntu from 185.220.101.4 port 54325 ssh2",
]


def read_journal(since, until=None):
    """Return (timestamp_seconds, message) pairs for the range."""
    cmd = ["journalctl", "--since", since, "--output=json", "--no-pager"]
    if until:
        cmd += ["--until", until]
    entries = []
    # Read line by line: two weeks of journal can be large.
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            entry = json.loads(line)
            msg = entry.get("MESSAGE")
            ts_micro = entry.get("__REALTIME_TIMESTAMP")
            if isinstance(msg, str) and ts_micro:
                entries.append((int(ts_micro) // 1_000_000, msg))
    if process.returncode:
        raise SystemExit(f"journalctl failed with exit code {process.returncode}.")
    return entries


def group_windows(entries):
    windows = defaultdict(list)
    for seconds, msg in entries:
        windows[seconds // WINDOW_SECONDS].append(msg)
    return [windows[bucket] for bucket in sorted(windows)]


def build_report(entries, windows, artifacts, since, until):
    miner = artifacts["miner"]
    flagged = sum(evaluate(artifacts, w)["status"] == "ANOMALY" for w in windows)
    counts = Counter(match_id(miner, msg)[0] for _, msg in entries)
    templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}

    def utc(seconds):
        return datetime.fromtimestamp(seconds, timezone.utc).isoformat()

    times = [seconds for seconds, _ in entries]
    return {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_since": since,
        "requested_until": until or "now",
        "first_entry": utc(min(times)),
        "last_entry": utc(max(times)),
        "entries": len(entries),
        "windows": len(windows),
        "templates": len(templates),
        "unseen_limit": artifacts["unseen_limit"],
        "training_windows_flagged": flagged,
        "failed_password_lines": sum("Failed password" in m for _, m in entries),
        "top_templates": [
            {"count": n, "template": templates.get(i, "(unmatched)")}
            for i, n in counts.most_common(20)
        ],
    }


def save_model(artifacts, path):
    """Write the model, keeping the one it replaces as <name>.prev.pkl."""
    previous = None
    if os.path.exists(path):
        previous = os.path.splitext(path)[0] + ".prev.pkl"
        shutil.copy2(path, previous)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(artifacts, f)
    os.replace(path + ".tmp", path)
    return previous


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=14,
                        help="train on the last N days (default: 14)")
    parser.add_argument("--since", help='start time, e.g. "2027-01-01" (overrides --days)')
    parser.add_argument("--until", help="end time (default: now)")
    parser.add_argument("--output", default=MODEL_PATH, help="model file to write")
    args = parser.parse_args(argv)
    if args.days < 1:
        parser.error("--days must be at least 1")
    since = args.since or f"{args.days} days ago"

    print(f"Reading the journal since {since}...")
    entries = read_journal(since, args.until)
    windows = group_windows(entries)
    if len(windows) < 5:
        raise SystemExit(
            f"Only {len(windows)} 5-minute windows found; need at least 5. "
            "Check your journal permissions and `journalctl --list-boots`."
        )

    artifacts = train(windows)
    report = build_report(entries, windows, artifacts, since, args.until)
    previous = save_model(artifacts, args.output)
    report_path = os.path.splitext(args.output)[0] + ".report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Data: {report['first_entry']} to {report['last_entry']}")
    print(f"{report['entries']} entries, {report['windows']} windows, "
          f"{report['templates']} templates.")
    print(f"Failed password lines in the training data: {report['failed_password_lines']}")
    print(f"Training windows the model flags: {report['training_windows_flagged']}")
    print(f"A window with more than {report['unseen_limit']} unseen lines is flagged.")
    print(f"Saved model to {args.output} and report to {report_path}")
    if previous:
        print(f"Previous model kept at {previous}")
    print("Restart the API to load the new model.")

    # Smoke test only: the recent window was part of training.
    for name, lines in [("Recent window", windows[-1]),
                        ("With SSH attack", windows[-1] + ATTACK_SAMPLE)]:
        result = evaluate(artifacts, lines)
        print(f"{name}: {result['status']} (score: {result['score']:.4f}, "
              f"unseen: {result['unknown_count']}/{result['total_logs']})")


if __name__ == "__main__":
    main()
