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
SEQ = 10
EPOCHS = 25

services = pd.read_csv(ROOT / "services.csv")["service"].tolist()
edges = pd.read_csv(ROOT / "dependencies.csv")
n = len(services)

# Build normalized service dependency graph
idx = {s: i for i, s in enumerate(services)}
A = np.eye(n, dtype=np.float32)

for _, e in edges.iterrows():
    if e.source_service in idx and e.target_service in idx:
        i, j = idx[e.source_service], idx[e.target_service]
        A[i, j] = A[j, i] = 1

A /= np.sqrt(A.sum(1, keepdims=True) * A.sum(0, keepdims=True))
A = torch.tensor(A, dtype=torch.float32)

# Aggregate pod metrics into service-level observations
m = pd.read_csv(ROOT / "metrics.csv")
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

raw = wide.to_numpy(dtype=np.float32).reshape(len(wide), n, 2)
observed = np.isfinite(raw)

# Chronological split BEFORE imputation or scaling
split = int(len(raw) * 0.8)
if split <= SEQ or len(raw) - split < 1:
    raise RuntimeError("Not enough data for chronological split.")

train_raw = raw[:split]
train_mask = observed[:split]

# Training-only per-service, per-feature medians
medians = np.zeros((n, 2), dtype=np.float32)
for i in range(n):
    for f in range(2):
        vals = train_raw[:, i, f]
        vals = vals[np.isfinite(vals)]
        medians[i, f] = np.median(vals) if len(vals) else 0.0

# Causal forward-fill; never use future observations
def causal_fill(values, fallback):
    result = values.copy()
    for t in range(len(result)):
        if t == 0:
            missing = ~np.isfinite(result[t])
            result[t][missing] = fallback[missing]
        else:
            missing = ~np.isfinite(result[t])
            result[t][missing] = result[t - 1][missing]
    return result

train_data = causal_fill(train_raw, medians)

# Validation starts from the final known training observation
val_raw = raw[split:]
combined = np.concatenate([train_data[-1:], val_raw], axis=0)
val_data = causal_fill(combined, medians)[1:]

data_raw = np.concatenate([train_data, val_data], axis=0)

# Fit normalization only on imputed training observations
mean = train_data.reshape(-1, 2).mean(axis=0)
std = train_data.reshape(-1, 2).std(axis=0)
std[std < 1e-8] = 1.0

data = np.clip((data_raw - mean) / std, -8, 8)

# Targets use real observations only; missing targets are masked
targets = np.nan_to_num(
    (raw - mean) / std, nan=0.0, posinf=0.0, neginf=0.0
)
mask = observed.astype(np.float32)

def make_windows(start, end):
    xs, ys, ms = [], [], []
    for t in range(max(SEQ, start), end):
        xs.append(data[t - SEQ:t])
        ys.append(targets[t])
        ms.append(mask[t])
    return (
        torch.tensor(np.asarray(xs), dtype=torch.float32),
        torch.tensor(np.asarray(ys), dtype=torch.float32),
        torch.tensor(np.asarray(ms), dtype=torch.float32)
    )

X_train, Y_train, M_train = make_windows(SEQ, split)
X_val, Y_val, M_val = make_windows(split, len(data))

if len(X_train) < 10 or len(X_val) < 1:
    raise RuntimeError("Insufficient training or validation windows.")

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

model = GCNGRU()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(X_train))
    total_loss = 0.0
    total_count = 0.0

    for ids in order.split(16):
        pred = model(X_train[ids], A)
        error = (pred - Y_train[ids]) ** 2
        weighted = error * M_train[ids]

        count = M_train[ids].sum() * 2
        if count.item() == 0:
            continue

        loss = weighted.sum() / count
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += weighted.sum().item()
        total_count += count.item()

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} - "
        f"observed-target MSE: {total_loss / max(total_count, 1):.5f}"
    )

# Calculate a separate validation threshold for each service
model.eval()
with torch.no_grad():
    pred = model(X_val, A)
    errors = (pred - Y_val) ** 2

    service_thresholds = np.full(n, np.nan, dtype=np.float32)
    valid_counts = np.zeros(n, dtype=np.int32)

    for i in range(n):
        feature_counts = M_val[:, i, :].sum(dim=1)
        valid_windows = feature_counts > 0

        if valid_windows.sum().item() < 5:
            continue

        service_scores = (
            (errors[:, i, :] * M_val[:, i, :]).sum(dim=1)
            / feature_counts.clamp(min=1)
        )

        scores = service_scores[valid_windows].numpy()
        valid_counts[i] = len(scores)
        service_thresholds[i] = np.quantile(scores, 0.95)

if np.isfinite(service_thresholds).sum() == 0:
    raise RuntimeError("No service has enough validation observations.")

checkpoint = {
    "model_state": model.state_dict(),
    "services": services,
    "mean": mean,
    "std": std,
    "medians": medians,
    "threshold": service_thresholds.tolist(),
    "threshold_valid_counts": valid_counts.tolist(),
    "sequence_length": SEQ,
    "architecture": "GCN-GRU",
    "preprocessing": "causal_forward_fill_train_median",
    "target_masking": True
}

print("\\nV2 VALIDATION THRESHOLDS")
for service, value, count in zip(services, service_thresholds, valid_counts):
    print(f"{service:25s} threshold={value:.5f} valid_windows={count}"
          if np.isfinite(value) else
          f"{service:25s} threshold=UNAVAILABLE valid_windows={count}")

print("\\nTraining windows:", len(X_train))
print("Validation windows:", len(X_val))
print("Checkpoint: research-data/model/gcn_gru_model_v2.pt")

torch.save(checkpoint, OUT / "gcn_gru_model_v2.pt")

print("\nV2 TRAINING COMPLETE")
print("Training windows:", len(X_train))
print("Validation windows:", len(X_val))
print("Valid validation windows:", len(scores))
print("Services with calibrated thresholds:", int(np.isfinite(service_thresholds).sum()), "/ ", len(services))
print("Checkpoint: research-data/model/gcn_gru_model_v2.pt")
