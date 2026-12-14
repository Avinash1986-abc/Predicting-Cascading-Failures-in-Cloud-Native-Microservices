import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

ROOT = Path("research-data")
MODEL_PATH = ROOT / "model/gcn_gru_model_v2.pt"
METRICS_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "metrics.csv"

class GCNGRU(nn.Module):
    def __init__(self, features=2, hidden=32):
        super().__init__()
        self.gcn = nn.Linear(features, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, x, adj):
        x = torch.einsum("ij,btjf->btif", adj, x)
        x = torch.relu(self.gcn(x))
        b, t, nodes, hidden = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * nodes, t, hidden)
        _, h = self.gru(x)
        return self.head(h[-1]).reshape(b, nodes, -1)

saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
services = saved["services"]
mean = np.asarray(saved["mean"], dtype=np.float32)
std = np.asarray(saved["std"], dtype=np.float32)
medians = np.asarray(saved["medians"], dtype=np.float32)
thresholds = np.asarray(saved["threshold"], dtype=np.float32)
seq = int(saved["sequence_length"])

m = pd.read_csv(METRICS_PATH)
m["service"] = m["pod"].apply(
    lambda p: next((s for s in services if p.startswith(s + "-")), None)
)
m = m.dropna(subset=["service"])

m = m.groupby(["timestamp", "service"])[
    ["cpu_cores", "memory_bytes"]
].mean().reset_index()

wide = m.pivot(
    index="timestamp", columns="service",
    values=["cpu_cores", "memory_bytes"]
)
columns = pd.MultiIndex.from_product(
    [services, ["cpu_cores", "memory_bytes"]]
)
wide = wide.sort_index().swaplevel(0, 1, axis=1).reindex(columns=columns)

raw = wide.to_numpy(dtype=np.float32).reshape(len(wide), len(services), 2)
observed = np.isfinite(raw)

def causal_fill(values, fallback):
    result = values.copy()
    for t in range(len(result)):
        missing = ~np.isfinite(result[t])
        if t == 0:
            result[t][missing] = fallback[missing]
        else:
            result[t][missing] = result[t - 1][missing]
    return result

filled = causal_fill(raw, medians)
data = np.clip((filled - mean) / np.where(std < 1e-8, 1, std), -8, 8)

if len(data) < seq + 1:
    raise RuntimeError(f"Need at least {seq + 1} timestamps.")

# Predict the latest timestamp using only the preceding SEQ timestamps.
x = torch.tensor(data[-seq-1:-1], dtype=torch.float32).unsqueeze(0)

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

with torch.no_grad():
    forecast = model(x, torch.tensor(A)).squeeze(0).numpy()

actual = (raw[-1] - mean) / np.where(std < 1e-8, 1, std)
valid = observed[-1]

print("\nGCN-GRU V2 — LATEST TIMESTAMP FORECAST ERROR")
print("Thresholds: service-specific validation thresholds")
print("Target timestamp:", int(wide.index[-1]))
print("-" * 65)

results = []
for i, service in enumerate(services):
    feature_mask = valid[i]
    count = int(feature_mask.sum())

    if count == 0:
        results.append((service, None, "INSUFFICIENT DATA", 0))
        continue

    score = float(np.mean((forecast[i, feature_mask] - actual[i, feature_mask]) ** 2))
    threshold = thresholds[i]
    status = (
        "INSUFFICIENT VALIDATION" if not np.isfinite(threshold)
        else "ANOMALY CANDIDATE" if score > threshold else "NORMAL"
    )
    results.append((service, score, status, count))

for service, score, status, count in sorted(
    results, key=lambda r: -1 if r[1] is None else r[1], reverse=True
):
    score_text = "N/A" if score is None else f"{score:.5f}"
    print(f"{service:25s} {score_text:>10s}  {status:22s} observed_features={count}/2")

print("\nNote: Forecast-error anomaly indicator, not failure probability.")
print("A high score does not establish a cascading failure.")
