import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import sys

ROOT = Path("research-data")
RESULT = ROOT / "fault-injection/results/20261213_161548"
MODEL_PATH = ROOT / "model/gcn_gru_model_v2.pt"

sys.path.insert(0, str(ROOT / "model"))
from predict_v2 import GCNGRU

saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
services = saved["services"]
mean = np.asarray(saved["mean"], dtype=np.float32)
std = np.asarray(saved["std"], dtype=np.float32)
medians = np.asarray(saved["medians"], dtype=np.float32)
thresholds = np.asarray(saved["threshold"], dtype=np.float32)
seq = int(saved["sequence_length"])
std_safe = np.where(std < 1e-8, 1, std)

m = pd.read_csv(RESULT / "combined_metrics.csv")
m["service"] = m["pod"].apply(
    lambda p: next((s for s in services if str(p).startswith(s + "-")), None)
)
m = m.dropna(subset=["service"])
m = m.groupby(["timestamp", "service"])[
    ["cpu_cores", "memory_bytes"]
].mean().reset_index()

wide = m.pivot(index="timestamp", columns="service",
               values=["cpu_cores", "memory_bytes"])
columns = pd.MultiIndex.from_product(
    [services, ["cpu_cores", "memory_bytes"]]
)
wide = wide.sort_index().swaplevel(0, 1, axis=1).reindex(columns=columns)

raw = wide.to_numpy(dtype=np.float32).reshape(len(wide), len(services), 2)
observed = np.isfinite(raw)

filled = raw.copy()
for t in range(len(filled)):
    missing = ~np.isfinite(filled[t])
    if t == 0:
        filled[t][missing] = medians[missing]
    else:
        filled[t][missing] = filled[t-1][missing]

data = np.clip((filled - mean) / std_safe, -8, 8)

edges = pd.read_csv(ROOT / "dependencies.csv")
idx = {s: i for i, s in enumerate(services)}
A = np.eye(len(services), dtype=np.float32)
for _, e in edges.iterrows():
    if e.source_service in idx and e.target_service in idx:
        i, j = idx[e.source_service], idx[e.target_service]
        A[i, j] = A[j, i] = 1
A /= np.sqrt(A.sum(1, keepdims=True) * A.sum(0, keepdims=True))

model = GCNGRU()
model.load_state_dict(saved["model_state"])
model.eval()

stages = json.loads((RESULT / "stages.json").read_text())
def stage_name(ts):
    for s in stages:
        if s["start"] <= ts <= s["end"]:
            return f'{s["latency_ms"]}ms'
    return "outside_experiment"

rows = []
with torch.no_grad():
    for t in range(seq, len(data)):
        x = torch.tensor(data[t-seq:t]).unsqueeze(0)
        forecast = model(x, torch.tensor(A)).squeeze(0).numpy()
        actual = (raw[t] - mean) / std_safe
        for i, service in enumerate(services):
            mask = observed[t, i]
            count = int(mask.sum())
            if count == 0 or not np.isfinite(thresholds[i]):
                continue
            score = float(np.mean((forecast[i, mask] - actual[i, mask]) ** 2))
            rows.append({
                "timestamp": int(wide.index[t]),
                "stage": stage_name(int(wide.index[t])),
                "service": service,
                "score": score,
                "threshold": float(thresholds[i]),
                "anomaly": score > thresholds[i],
                "observed_features": count
            })

out = pd.DataFrame(rows)
out.to_csv(RESULT / "timeline_scores.csv", index=False)

print("\nGCN-GRU EXPERIMENT TIMELINE")
print("Scores above service-specific healthy thresholds are anomaly candidates.")
print("\nStage summary:")
print(out.groupby("stage").agg(
    timestamps=("timestamp", "nunique"),
    anomaly_service_observations=("anomaly", "sum"),
    services_flagged=("service", lambda x: out.loc[x.index].query("anomaly")["service"].nunique())
).to_string())

print("\nFirst anomaly candidate per service:")
for service, group in out[out.anomaly].groupby("service"):
    first = group.sort_values("timestamp").iloc[0]
    print(f'{service:25s} stage={first.stage:8s} timestamp={first.timestamp} score={first.score:.5f} threshold={first.threshold:.5f}')

print("\nSaved:", RESULT / "timeline_scores.csv")
print("These are forecast-error anomaly indicators, not proof of future failure.")
