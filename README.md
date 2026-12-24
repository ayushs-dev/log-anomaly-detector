# NetSentinel: log anomaly detection on a Raspberry Pi

**Status: in progress. A working prototype, not yet evaluated on labeled data.**

NetSentinel learns what a Linux machine's logs normally look like and flags
unusual 5-minute windows, without a hand-written rule for each failure.
It runs as a small FastAPI service on a Raspberry Pi 5.

## How it works

1. **Ingest.** Reads `journalctl` JSON output. Training groups messages into 5-minute windows.
2. **Parse.** IPs, MAC addresses, usernames after `user`, and numbers are masked,
   then [Drain3](https://github.com/logpai/Drain3) groups lines into event templates.
3. **Features.** Each window becomes 14 numbers: line count, unseen count,
   unseen ratio, unique templates, and counts of the 10 most common templates.
4. **Score.** `score = IsolationForest.decision_function(x) - 0.5 * unseen_ratio`.
5. **Flag.** A window is an `ANOMALY` if the score is below 0, or if it has more
   unseen lines than the limit measured during training.

Training data has no unseen templates, so Isolation Forest cannot learn from
the unseen features. The penalty and the limit cover that. The limit is the 95th
percentile of unseen lines in the newest 20% of windows, with a minimum of 3.

## Setup

Needs Linux with systemd and Python 3.10+. Your user must be able to read the
system journal (usually membership of the `adm` or `systemd-journal` group).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_pi_logs.py
uvicorn api:app --host 127.0.0.1 --port 8000
```

Training reads the last 14 days of your journal and writes `pi_anomaly_model.pkl`.

```bash
python train_pi_logs.py --days 7
python train_pi_logs.py --since "2027-01-01" --until "2027-01-10"
```

Each run also writes `pi_anomaly_model.report.json`, with the date range, counts,
failed-password lines and the most common templates. Read it before trusting the
model: whatever was in that period counts as normal. The model it replaces is
kept as `pi_anomaly_model.prev.pkl`. Retrain after updating the code, then
restart the API.

Set `ALLOWED_ORIGINS` (comma-separated) to
change which websites may call the API from a browser; the default is
`https://ayushbuilds.dev`.

To run the tests: `pip install pytest httpx`, then `python -m pytest`.

## API

| Endpoint | Description |
| --- | --- |
| `GET /live-status` | Scores the last 5 minutes of this machine's journal, without returning log text |
| `POST /analyze` | Scores up to 500 lines of 2,000 characters: `{"logs": ["line one"]}` |

Responses include `status`, `score`, `reasons`, `unknown_count`, `unknown_ratio`
and `total_logs`. `/analyze` also returns a per-line `details` list.

## Security

There is **no authentication or rate limiting**. Add both, or put the service
behind something that provides them, before exposing it to the internet. CORS
only restricts browsers.

The model file is a pickle built from your own logs. It and the report are
git-ignored: do not commit them, and do not load one you did not create.

## Limitations

- **Small attacks can slip through.** A few unseen lines, at or under the limit,
  may not be flagged.
- **Masking is basic.** Hostnames, file paths and some username formats are not masked.
- **Static baseline.** Trained on one fixed period. System updates can cause
  false positives until you retrain.
- **No benchmark.** Precision and recall are unmeasured.

## Scope and roadmap

**In scope:** one Raspberry Pi, its system journal, 5-minute windows, an API and a
public demo. **Out of scope for now:** multiple machines, blocking attackers,
real-time detection and deep learning. This is not a security product.

**Goal by mid-January 2027:** a model trained on a known, reviewed period that can
be rebuilt and explained.

**Goal by late February 2027:** measured results for how well it works.

| When | Work | Done when |
| --- | --- | --- |
| Late December 2026 | Review the training data, add rate limiting, turn off access logs | What the model learned from is known |
| Early January 2027 | Train on 14 days with a report and the previous model kept | The model's contents can be described |
| Mid January 2027 | Add a feature for spikes of rare lines; test with injected faults | A burst of failed logins is judged on its count |
| Late January 2027 | Benchmark on the labeled BGL dataset, split by time | Precision, recall and F1 for the model and a simple rule |
| Early February 2027 | Improve features based on the misses | Scores compared before and after |
| Late February 2027 | Retrain timer, alerts, write-up | Runs a week unattended |

Targets: precision, recall and F1 compared with the rule "flag any window with an
unseen line", and fewer than 3 false alarms a day on the Pi. BGL comes from a
supercomputer, so it tests the method, not accuracy on the Pi.

## Planned improvements

- [ ] Count rare templates, so a burst of a known but unusual line is visible
- [ ] Leave reviewed incidents (such as failed logins) out of the training data
- [ ] Benchmark on BGL against a simple rule
- [ ] Measure false alarms per day on the Pi
- [ ] Weekly retraining with a systemd timer
- [ ] Alerts when a window is flagged
- [ ] Rate limiting in front of the API
- [ ] Mask hostnames and file paths

## Files

- `train_pi_logs.py`: collect logs, train, save the model
- `detector.py`: masking, features and scoring
- `api.py`: FastAPI service
- `test_detector.py`, `test_train.py`: tests on made-up logs
- `prototype.py`: first experiment on made-up logs, not used by the service

## License

[MIT](LICENSE)
