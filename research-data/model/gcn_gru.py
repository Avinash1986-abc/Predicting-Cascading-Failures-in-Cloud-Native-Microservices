import os
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)

ROOT = Path("research-data")
OUT = ROOT / "model"
OUT.mkdir(exist_ok=True)

SEQ = 10
EPOCHS = 25
DEVICE = torch.device("cpu")

# Load service graph
services = pd.read_csv(ROOT / "services.csv")["service"].tolist()
edges = pd.read_csv(ROOT / "dependencies.csv")

n = len(services)
index = {s: i for i, s in enumerate(services)}

A = np.eye(n, dtype=np.float32)
for _, e in edges.iterrows():
    if e.source_service in index and e.target_service in index:
        A[index[e.source_service], index[e.target_service]] = 1
        A[index[e.target_service], index[e.source_service]] = 1

degree = A.sum(axis=1)
A = A / np.sqrt(degree[:, None] * degree[None, :])
A = torch.tensor(A, dtype=torch.float32)

# Convert pod-level metrics into service-level time series
m = pd.read_csv(ROOT / "metrics.csv")
m["service"] = m["pod"].apply(
    lambda p: next((s for s in services if p.startswith(s + "-")), None)
)
m = m.dropna(subset=["service"])

m = m.groupby(["timestamp", "service"])[
    ["cpu_cores", "memory_bytes"]
].mean().reset_index()

times = sorted(m.timestamp.unique())
columns = pd.MultiIndex.from_product(
    [services, ["cpu_cores", "memory_bytes"]]
)

wide = m.pivot(index="timestamp", columns="service",
               values=["cpu_cores", "memory_bytes"])
wide = wide.reindex(index=times)
wide = wide.swaplevel(0, 1, axis=1).reindex(columns=columns)

# Interpolate missing values in time, then use training-safe fallback.
wide = wide.interpolate(method="linear", limit_direction="both")
wide = wide.fillna(wide.median()).fillna(0)

data = wide.to_numpy(dtype=np.float32).reshape(len(times), n, 2)

# Chronological split; scaler fitted only on training period.
split = int(len(data) * 0.8)
train_raw = data[:split]
mean = train_raw.reshape(-1, 2).mean(axis=0)
std = train_raw.reshape(-1, 2).std(axis=0)
std[std < 1e-8] = 1.0

data = np.clip((data - mean) / std, -8, 8)

def windows(start, end):
    xs, ys = [], []
    for t in range(max(start, SEQ), end):
        xs.append(data[t-SEQ:t])
        ys.append(data[t])
    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys))

X_train, Y_train = windows(SEQ, split)
X_val, Y_val = windows(split, len(data))

if len(X_train) < 10 or len(X_val) < 1:
    raise RuntimeError("Not enough time-series windows for training/validation.")

class GCNGRU(nn.Module):
    def __init__(self, features=2, hidden=32):
        super().__init__()
        self.gcn = nn.Linear(features, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, x, adj):
        # x: batch, time, nodes, features
        x = torch.einsum("ij,btjf->btif", adj, x)
        x = torch.relu(self.gcn(x))
        b, t, nodes, hidden = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * nodes, t, hidden)
        _, h = self.gru(x)
        y = self.head(h[-1])
        return y.reshape(b, nodes, -1)

model = GCNGRU().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# Small CPU batches
for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(X_train))
    total = 0.0

    for ids in order.split(16):
        pred = model(X_train[ids], A)
        loss = loss_fn(pred, Y_train[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(ids)

    print(f"Epoch {epoch+1:02d}/{EPOCHS} - "
          f"train MSE: {total / len(X_train):.5f}")

model.eval()
with torch.no_grad():
    val_pred = model(X_val, A)
    errors = ((val_pred - Y_val) ** 2).mean(dim=2).numpy()

# Calibrate an initial threshold from healthy validation windows.
scores = errors.mean(axis=1)
threshold = float(np.quantile(scores, 0.95))

torch.save({
    "model_state": model.state_dict(),
    "services": services,
    "mean": mean,
    "std": std,
    "threshold": threshold,
    "sequence_length": SEQ,
    "architecture": "GCN-GRU"
}, OUT / "gcn_gru_model.pt")

latest_score = errors[-1]
ranked = sorted(zip(services, latest_score),
                key=lambda x: x[1], reverse=True)

print("\nModel saved:", OUT / "gcn_gru_model.pt")
print("Architecture: GCN-GRU")
print("Training windows:", len(X_train))
print("Validation windows:", len(X_val))
print("Healthy validation threshold:", round(threshold, 5))
print("\nHighest latest forecast errors:")
for service, score in ranked[:5]:
    print(f"{service:25s} {score:.5f}")
