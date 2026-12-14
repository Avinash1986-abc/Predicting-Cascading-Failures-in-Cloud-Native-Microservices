import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import torch.nn as nn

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

ROOT = Path("research-data")
MODEL_PATH = ROOT / "model/gcn_gru_model.pt"

saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
services = saved["services"]
mean, std = saved["mean"], saved["std"]
threshold = saved["threshold"]
seq = saved["sequence_length"]

m = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / "metrics.csv")
m["service"] = m["pod"].apply(
    lambda p: next((s for s in services if p.startswith(s + "-")), None)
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
wide = wide.swaplevel(0, 1, axis=1).reindex(columns=columns)
wide = wide.interpolate(method="linear", limit_direction="both")
wide = wide.fillna(wide.median()).fillna(0)

if len(wide) < seq + 1:
    raise RuntimeError("Not enough metric history.")

data = wide.to_numpy(dtype=np.float32).reshape(len(wide), len(services), 2)
data = np.clip((data - mean) / np.where(std < 1e-8, 1, std), -8, 8)

x = torch.tensor(data[-seq:]).unsqueeze(0)

edges = pd.read_csv(ROOT / "dependencies.csv")
idx = {s: i for i, s in enumerate(services)}
A = np.eye(len(services), dtype=np.float32)
for _, e in edges.iterrows():
    if e.source_service in idx and e.target_service in idx:
        A[idx[e.source_service], idx[e.target_service]] = 1
        A[idx[e.target_service], idx[e.source_service]] = 1
A /= np.sqrt(A.sum(1, keepdims=True) * A.sum(0, keepdims=True))
A = torch.tensor(A, dtype=torch.float32)

model = GCNGRU()
model.load_state_dict(saved["model_state"])
model.eval()

with torch.no_grad():
    forecast = model(x, A).squeeze(0).numpy()

actual = data[-1]
errors = ((forecast - actual) ** 2).mean(axis=1)

print("\nGCN-GRU SERVICE ANOMALY SCORES")
print("Healthy validation threshold:", round(threshold, 5))
print("-" * 48)

for service, score in sorted(
    zip(services, errors), key=lambda item: item[1], reverse=True
):
    status = "ANOMALY CANDIDATE" if score > threshold else "NORMAL"
    print(f"{service:25s} {score:9.5f}  {status}")

print("\nNote: This is an experimental anomaly indicator,")
print("not a validated cascading-failure prediction.")
