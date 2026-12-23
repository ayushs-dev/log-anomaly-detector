import numpy as np
from drain3 import TemplateMiner
from sklearn.ensemble import IsolationForest

# --- STAGE 1: LOG PARSING (Drain3) ---
template_miner = TemplateMiner()

# Simulated "Normal" server logs (each sublist = 1 minute of logs)
normal_windows = [
    ["User alice logged in from 10.0.0.1", "GET /home 200 OK", "GET /profile 200 OK"],
    ["User bob logged in from 10.0.0.2", "GET /home 200 OK"],
    ["User charlie logged in from 10.0.0.3", "User dave logged in from 10.0.0.4", "GET /home 200 OK", "GET /settings 200 OK", "GET /profile 200 OK"],
    ["GET /home 200 OK", "GET /home 200 OK", "GET /profile 200 OK"],
    ["User eve logged in from 10.0.0.5", "GET /home 200 OK", "GET /settings 200 OK", "GET /home 200 OK"],
    ["User frank logged in from 10.0.0.6", "User grace logged in from 10.0.0.7", "GET /home 200 OK", "GET /profile 200 OK"],
    ["User heidi logged in from 10.0.0.8", "GET /settings 200 OK"],
    ["User ivan logged in from 10.0.0.9", "GET /home 200 OK", "GET /home 200 OK", "GET /profile 200 OK", "GET /settings 200 OK"],
]

# Simulated "Anomalous" minute (e.g., a database crash / retry storm)
anomalous_window = [
    "ERROR: DB connection timeout after 5000ms",
    "ERROR: DB connection timeout after 5000ms",
    "ERROR: DB connection timeout after 5000ms",
]

# Teach Drain3 our normal logs and record their Event IDs
def parse_window(log_lines, train=True):
    event_ids = []
    for line in log_lines:
        if train:
            result = template_miner.add_log_message(line)
            event_ids.append(result["cluster_id"])
        else:
            cluster = template_miner.match(line)
            # If Drain3 has NEVER seen this log template before, mark it as ID 0 ("Unknown")
            event_ids.append(cluster.cluster_id if cluster else 0)
    return event_ids

parsed_normal = [parse_window(w, train=True) for w in normal_windows]
parsed_anomaly = parse_window(anomalous_window, train=False)

print("Discovered Templates:")
for c in template_miner.drain.clusters:
    print(f"  ID {c.cluster_id}: {c.get_template()}")

# --- STAGE 2: SCOREBOARD (Event Count Vectors) ---
# Columns represent counts for: [Unknown (ID 0), ID 1, ID 2, ...]
num_templates = len(template_miner.drain.clusters) + 1

def to_vector(event_ids):
    vec = [0] * num_templates
    for eid in event_ids:
        if eid < num_templates:
            vec[eid] += 1
        else:
            vec[0] += 1
    return vec

X_train = np.array([to_vector(w) for w in parsed_normal])
X_test_normal = np.array([to_vector(parse_window(["User frank logged in from 10.0.0.9", "GET /home 200 OK"], train=False))])
X_test_anomaly = np.array([to_vector(parsed_anomaly)])

# --- STAGE 3: ML MODEL (Isolation Forest) ---
model = IsolationForest(contamination=0.05, random_state=42)
model.fit(X_train)

# Predict: 1 = Normal, -1 = Anomaly
print("\nNormal test prediction:", "NORMAL" if model.predict(X_test_normal)[0] == 1 else "ANOMALY")
print("Crash test prediction: ", "NORMAL" if model.predict(X_test_anomaly)[0] == 1 else "ANOMALY")
