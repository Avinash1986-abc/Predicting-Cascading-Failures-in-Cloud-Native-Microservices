import json
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "research-data"
MODEL_PATH = DATA / "model" / "gcn_gru_model_v2.pt"
PROMETHEUS_URL = "http://localhost:9091"
PROM_STEP_SECONDS = 15

PROM_QUERIES = {
    "cpu_cores": 'sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="default",container!="",container!="POD"}[5m]))',
    "memory_bytes": 'sum by (pod) (container_memory_working_set_bytes{namespace="default",container!="",container!="POD"})',
}

STAGE_NAMES = {
    1: "Baseline (0 ms)",
    2: "Fault (100 ms)",
    3: "Fault (300 ms)",
    4: "Recovery (0 ms)",
}

_MODEL_CACHE = None
_MODEL_LOCK = threading.Lock()
_LIVE_HISTORY = deque(maxlen=2400)  # up to ~240 timestamps x 10 services
_LIVE_LAST_TARGET_TS = None
_LIVE_LOCK = threading.Lock()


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


def _load_model_bundle():
    global _MODEL_CACHE
    with _MODEL_LOCK:
        if _MODEL_CACHE is not None:
            return _MODEL_CACHE

        saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        services = list(saved["services"])
        mean = np.asarray(saved["mean"], dtype=np.float32)
        std = np.asarray(saved["std"], dtype=np.float32)
        medians = np.asarray(saved["medians"], dtype=np.float32)
        thresholds = np.asarray(saved["threshold"], dtype=np.float32)
        seq = int(saved["sequence_length"])

        edges = pd.read_csv(DATA / "dependencies.csv")
        idx = {service: i for i, service in enumerate(services)}
        adj = np.eye(len(services), dtype=np.float32)
        for _, edge in edges.iterrows():
            if edge.source_service in idx and edge.target_service in idx:
                i, j = idx[edge.source_service], idx[edge.target_service]
                adj[i, j] = 1.0
                adj[j, i] = 1.0
        adj /= np.sqrt(adj.sum(1, keepdims=True) * adj.sum(0, keepdims=True))

        model = GCNGRU()
        model.load_state_dict(saved["model_state"])
        model.eval()

        _MODEL_CACHE = {
            "services": services,
            "mean": mean,
            "std": std,
            "medians": medians,
            "thresholds": thresholds,
            "seq": seq,
            "adj": torch.tensor(adj, dtype=torch.float32),
            "model": model,
        }
        return _MODEL_CACHE


def _iso_utc(ts_seconds):
    return (
        datetime.fromtimestamp(ts_seconds, timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _build_wide_metrics(df, services):
    frame = df.copy()
    frame["service"] = frame["pod"].apply(
        lambda p: next((s for s in services if str(p).startswith(s + "-")), None)
    )
    frame = frame.dropna(subset=["service"])
    if frame.empty:
        return None

    frame["cpu_cores"] = pd.to_numeric(frame["cpu_cores"], errors="coerce")
    frame["memory_bytes"] = pd.to_numeric(frame["memory_bytes"], errors="coerce")
    frame = (
        frame.groupby(["timestamp", "service"])[["cpu_cores", "memory_bytes"]]
        .mean()
        .reset_index()
    )
    wide = frame.pivot(
        index="timestamp", columns="service", values=["cpu_cores", "memory_bytes"]
    )
    columns = pd.MultiIndex.from_product([services, ["cpu_cores", "memory_bytes"]])
    return wide.sort_index().swaplevel(0, 1, axis=1).reindex(columns=columns)


def _run_gcn_gru_inference(wide, bundle):
    services = bundle["services"]
    mean = bundle["mean"]
    std = bundle["std"]
    medians = bundle["medians"]
    thresholds = bundle["thresholds"]
    seq = bundle["seq"]

    raw = wide.to_numpy(dtype=np.float32).reshape(len(wide), len(services), 2)
    observed = np.isfinite(raw)

    if len(raw) < seq + 1:
        raise RuntimeError(f"Need at least {seq + 1} timestamps, got {len(raw)}.")

    # Match v2 preprocessing: causal forward-fill, then training medians.
    filled = raw.copy()
    for t in range(len(filled)):
        missing = ~np.isfinite(filled[t])
        if t == 0:
            filled[t][missing] = medians[missing]
        else:
            filled[t][missing] = filled[t - 1][missing]

    safe_std = np.where(std < 1e-8, 1.0, std)
    data = np.clip((filled - mean) / safe_std, -8.0, 8.0)

    x = torch.tensor(data[-seq - 1 : -1], dtype=torch.float32).unsqueeze(0)
    actual = (raw[-1] - mean) / safe_std
    valid = observed[-1]

    with torch.no_grad():
        forecast = bundle["model"](x, bundle["adj"]).squeeze(0).numpy()

    results = []
    for i, service in enumerate(services):
        mask = valid[i]
        count = int(mask.sum())
        threshold = float(thresholds[i]) if np.isfinite(thresholds[i]) else None

        if count == 0:
            score = None
            status = "INSUFFICIENT DATA"
        else:
            score = float(np.mean((forecast[i, mask] - actual[i, mask]) ** 2))
            if threshold is None:
                status = "INSUFFICIENT VALIDATION"
            elif score > threshold:
                status = "ANOMALY CANDIDATE"
            else:
                status = "NORMAL"

        results.append({
            "service": service,
            "score": None if score is None else round(score, 5),
            "threshold": None if threshold is None else round(threshold, 5),
            "status": status,
            "observed_features": count,
        })

    results.sort(
        key=lambda item: -1 if item["score"] is None else item["score"],
        reverse=True,
    )
    target_ts = int(wide.index[-1])
    return results, target_ts


def _fetch_prometheus_metrics(services, window_seconds=900):
    try:
        with urllib.request.urlopen(f"{PROMETHEUS_URL}/-/ready", timeout=1.5) as resp:
            if resp.status != 200:
                return None, f"Prometheus returned HTTP {resp.status}"
    except Exception:
        return None, "Prometheus offline (localhost:9091)"

    end = int(time.time())
    start = end - window_seconds
    rows = {}

    try:
        for metric, query in PROM_QUERIES.items():
            params = urllib.parse.urlencode({
                "query": query,
                "start": start,
                "end": end,
                "step": PROM_STEP_SECONDS,
            })
            url = f"{PROMETHEUS_URL}/api/v1/query_range?{params}"
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.load(resp)
            if payload.get("status") != "success":
                return None, f"Prometheus query error: {payload.get('status')}"

            for series in payload["data"]["result"]:
                pod = series["metric"].get("pod", "unknown")
                for ts, val in series["values"]:
                    row = rows.setdefault((int(float(ts)), pod), {})
                    row[metric] = val
    except Exception as exc:
        return None, f"Prometheus query failed: {exc}"

    if not rows:
        return None, "Prometheus returned no pod metrics"

    records = [
        {
            "timestamp": ts,
            "pod": pod,
            "cpu_cores": vals.get("cpu_cores"),
            "memory_bytes": vals.get("memory_bytes"),
        }
        for (ts, pod), vals in sorted(rows.items())
    ]
    df = pd.DataFrame(records)
    wide = _build_wide_metrics(df, services)
    if wide is None or wide.empty:
        return None, "No matching Online Boutique pods in Prometheus"
    return wide, None


def _latest_experiment_dir():
    results_root = DATA / "fault-injection" / "results"
    if not results_root.exists():
        return None
    folders = [p for p in results_root.iterdir() if p.is_dir()]
    if not folders:
        return None
    # Prefer the newest run that actually contains rolling_predictions.csv
    with_rolling = [
        p for p in folders if (p / "rolling_predictions.csv").exists()
    ]
    candidates = with_rolling if with_rolling else folders
    return sorted(candidates, key=lambda p: p.name, reverse=True)[0]


def get_model_scores():
    bundle = _load_model_bundle()
    services = bundle["services"]
    thresholds = bundle["thresholds"]
    thresh_map = {
        s: (round(float(thresholds[i]), 5) if np.isfinite(thresholds[i]) else None)
        for i, s in enumerate(services)
    }

    # 1. Try safe, read-only live Prometheus collection + GCN-GRU V2 inference.
    live_wide, prom_err = _fetch_prometheus_metrics(services)
    if live_wide is not None and len(live_wide) >= bundle["seq"] + 1:
        try:
            results, target_ts = _run_gcn_gru_inference(live_wide, bundle)
            pred_time = _iso_utc(int(time.time()))
            global _LIVE_LAST_TARGET_TS
            with _LIVE_LOCK:
                if _LIVE_LAST_TARGET_TS != target_ts:
                    _LIVE_LAST_TARGET_TS = target_ts
                    for item in results:
                        _LIVE_HISTORY.append({
                            "time": pred_time,
                            "stage": 0,
                            "injected_latency_ms": 0,
                            "service": item["service"],
                            "score": item["score"],
                            "threshold": item["threshold"],
                            "status": item["status"],
                        })
            meta = {
                "data_source": "live_prometheus",
                "prometheus_status": "Connected (localhost:9091)",
                "last_prediction_time": pred_time,
                "model_target_timestamp": target_ts,
                "live_wide": live_wide,
            }
            return results, "Per-service P95 (Live Prometheus)", services, meta
        except Exception as exc:
            prom_err = f"Live inference fallback: {exc}"

    # 2. Do NOT reuse stale historical experiment CSVs in the live status section.
    if live_wide is not None and len(live_wide) < bundle["seq"] + 1:
        prom_err = (
            f"Insufficient live Prometheus history ({len(live_wide)}/{bundle['seq'] + 1} timestamps)"
        )

    results = [
        {
            "service": service,
            "score": None,
            "threshold": thresh_map.get(service),
            "status": "INSUFFICIENT DATA",
            "observed_features": 0,
        }
        for service in services
    ]
    meta = {
        "data_source": "prometheus_unavailable",
        "prometheus_status": prom_err or "Prometheus offline — waiting for live metrics",
        "last_prediction_time": None,
        "model_target_timestamp": None,
        "live_wide": None,
    }
    return results, "Per-service P95 (Waiting for Live Prometheus)", services, meta


def get_pod_health(services):
    health = {s: {"pods": 0, "ready": 0, "restarts": 0} for s in services}
    try:
        result = subprocess.run(
            ["kubectl", "get", "pods", "-n", "default", "-o", "json"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        pods = json.loads(result.stdout).get("items", [])
        for pod in pods:
            name = pod["metadata"]["name"]
            service = next((s for s in services if name.startswith(s + "-")), None)
            if service is None:
                continue
            health[service]["pods"] += 1
            statuses = pod.get("status", {}).get("containerStatuses", [])
            ready = bool(statuses) and all(c.get("ready", False) for c in statuses)
            if ready:
                health[service]["ready"] += 1
            health[service]["restarts"] += sum(
                c.get("restartCount", 0) for c in statuses
            )
    except Exception as exc:
        return health, str(exc)
    return health, None


def get_experiment_data():
    run = _latest_experiment_dir()
    if run is None:
        return {"run": None, "rows": [], "stages": [], "trace_timeline": []}

    rows = []
    trace_timeline = []
    frontend_stages = {}

    for file in sorted(run.glob("stage_*_traces.csv")):
        match = re.match(r"stage_(\d+)_(\d+)ms_traces\.csv", file.name)
        if not match:
            match = re.match(r"stage_(\d+)_", file.name)
            injected_ms = 0
        else:
            injected_ms = int(match.group(2))
        if not match:
            continue

        stage = int(match.group(1))
        stage_label = STAGE_NAMES.get(stage, f"Stage {stage}")
        frame = pd.read_csv(file)
        if frame.empty or "duration_ms" not in frame.columns:
            continue

        frame["duration_ms"] = pd.to_numeric(frame["duration_ms"], errors="coerce")
        frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce")
        frame = frame.dropna(subset=["duration_ms", "timestamp"])

        for service, group in frame.groupby("service"):
            med = round(float(group["duration_ms"].median()), 4)
            p95 = round(float(group["duration_ms"].quantile(0.95)), 4)
            mx = round(float(group["duration_ms"].max()), 4)
            cnt = int(len(group))
            rows.append({
                "stage": stage_label,
                "stage_number": stage,
                "service": str(service),
                "spans": cnt,
                "median_ms": med,
                "p95_ms": p95,
            })
            if str(service) == "frontend":
                frontend_stages[stage] = {
                    "stage_number": stage,
                    "stage_label": stage_label,
                    "injected_latency_ms": injected_ms,
                    "spans": cnt,
                    "median_ms": med,
                    "p95_ms": p95,
                    "max_ms": mx,
                }

        for _, r in frame.iterrows():
            trace_timeline.append({
                "time": _iso_utc(float(r["timestamp"])),
                "timestamp": float(r["timestamp"]),
                "stage": stage,
                "stage_label": stage_label,
                "service": str(r["service"]),
                "span_name": str(r.get("span_name", "")),
                "duration_ms": round(float(r["duration_ms"]), 4),
            })

    rows.sort(key=lambda r: (r["stage_number"], r["service"]))
    trace_timeline.sort(key=lambda r: r["timestamp"])
    stages_list = [frontend_stages[k] for k in sorted(frontend_stages)]
    return {
        "run": run.name,
        "rows": rows,
        "stages": stages_list,
        "trace_timeline": trace_timeline,
    }


def _get_chart_timelines(bundle, experiment_run, live_wide):
    services = bundle["services"]
    thresholds = bundle["thresholds"]
    thresh_map = {
        s: (round(float(thresholds[i]), 5) if np.isfinite(thresholds[i]) else None)
        for i, s in enumerate(services)
    }

    # 1. Anomaly score timeline
    anomaly_timeline = []
    if live_wide is not None:
        with _LIVE_LOCK:
            anomaly_timeline = list(_LIVE_HISTORY)

    if not anomaly_timeline and experiment_run:
        rp_path = DATA / "fault-injection" / "results" / experiment_run / "rolling_predictions.csv"
        if rp_path.exists():
            rp = pd.read_csv(rp_path)
            for _, row in rp.iterrows():
                svc = str(row["service"])
                score = float(row["anomaly_score"])
                anomaly_timeline.append({
                    "time": str(row["prediction_time_utc"]),
                    "stage": int(row["stage"]),
                    "injected_latency_ms": int(row["injected_latency_ms"]),
                    "service": svc,
                    "score": round(score, 5) if np.isfinite(score) else None,
                    "threshold": thresh_map.get(svc),
                    "status": str(row["status"]),
                })

    # 2. CPU & Memory timeline
    wide = live_wide
    resource_source = "live_prometheus"
    if wide is None:
        resource_source = "recorded_experiment"
        wide_path = None
        if experiment_run:
            rm = DATA / "fault-injection" / "results" / experiment_run / "rolling_metrics.csv"
            cm = DATA / "fault-injection" / "results" / experiment_run / "combined_metrics.csv"
            if rm.exists():
                wide_path = rm
            elif cm.exists():
                wide_path = cm
        if wide_path is None and (DATA / "metrics.csv").exists():
            wide_path = DATA / "metrics.csv"

        if wide_path is not None:
            df = pd.read_csv(wide_path)
            wide = _build_wide_metrics(df, services)
            if wide is not None and len(wide) > 60:
                # Keep the most recent continuous segment (e.g. experiment window)
                # if there is a multi-minute gap, or last 60 samples.
                ts_vals = wide.index.to_numpy(dtype=np.int64)
                gaps = np.where(np.diff(ts_vals) > 600)[0]
                if len(gaps) > 0:
                    wide = wide.iloc[gaps[-1] + 1 :]
                else:
                    wide = wide.iloc[-60:]

    resource_timeline = {"timestamps": [], "services": {}, "source": resource_source}
    if wide is not None and not wide.empty:
        resource_timeline["timestamps"] = [_iso_utc(int(ts)) for ts in wide.index]
        for svc in services:
            cpu_series = wide[(svc, "cpu_cores")].tolist()
            mem_series = wide[(svc, "memory_bytes")].tolist()
            resource_timeline["services"][svc] = {
                "cpu": [
                    None if pd.isna(v) else round(float(v), 5) for v in cpu_series
                ],
                "memory_mib": [
                    None if pd.isna(v) else round(float(v) / (1024 * 1024), 2)
                    for v in mem_series
                ],
            }

    return {
        "anomaly_timeline": anomaly_timeline,
        "resource_timeline": resource_timeline,
    }


def get_dashboard_data():
    bundle = _load_model_bundle()
    results, threshold, services, meta = get_model_scores()
    health, kube_error = get_pod_health(services)
    edges = pd.read_csv(DATA / "dependencies.csv").fillna("").to_dict("records")
    experiment = get_experiment_data()
    charts = _get_chart_timelines(bundle, experiment.get("run"), meta.get("live_wide"))

    for item in results:
        item["health"] = health[item["service"]]

    return {
        "services": results,
        "experiment": {
            "run": experiment["run"],
            "rows": experiment["rows"],
            "stages": experiment["stages"],
        },
        "edges": edges,
        "threshold": threshold,
        "data_source": meta["data_source"],
        "prometheus_status": meta["prometheus_status"],
        "last_prediction_time": meta["last_prediction_time"],
        "model_target_timestamp": meta["model_target_timestamp"],
        "charts": {
            "anomaly_timeline": charts["anomaly_timeline"],
            "resource_timeline": charts["resource_timeline"],
            "trace_timeline": experiment["trace_timeline"],
            "stage_frontend_latency": experiment["stages"],
        },
        "kubernetes_error": kube_error,
        "note": "Experimental healthy-baseline anomaly indicator. Not a failure probability or validated cascading-failure prediction.",
    }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GCN-GRU V2 · Online Boutique Anomaly Monitor</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{
  --bg:#0b1220; --surface:#111c30; --surface-2:#17253e; --border:#273854;
  --text:#e6edf7; --muted:#9fb0c9; --accent:#3b82f6;
  --normal:#22c55e; --anomaly:#f59e0b; --bad:#ef4444; --neutral:#64748b;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;line-height:1.45}
header{padding:18px 4%;background:linear-gradient(135deg,#101b2f,#16243d);border-bottom:1px solid var(--border);display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:14px}
header h1{margin:0;font-size:22px;font-weight:700;letter-spacing:-0.01em}
header p{margin:4px 0 0;color:var(--muted);font-size:13px}
.header-controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.pill{display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--border);background:var(--surface)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--neutral)}
.pill.live .dot{background:var(--normal);box-shadow:0 0 8px var(--normal)}
.pill.recorded .dot{background:var(--accent)}
button,select{background:var(--surface-2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 12px;font-size:12px;font-weight:600;cursor:pointer}
button:hover{border-color:var(--accent)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
main{max-width:1380px;margin:auto;padding:20px 24px 48px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}
.card,.panel{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.card small{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:0.04em}
.card strong{display:block;font-size:24px;margin-top:6px;font-weight:700}
.card .sub{font-size:11px;color:var(--muted);margin-top:4px}
.panel{margin-top:18px}
.panel-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px}
.panel h2{font-size:16px;margin:0;font-weight:700}
.muted{color:var(--muted);font-size:12px}
.note{color:#fbbf24;font-size:12px;background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.25);padding:8px 12px;border-radius:8px;margin:8px 0 12px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;min-width:720px;font-size:13px}
th,td{text-align:left;padding:10px 10px;border-bottom:1px solid var(--border)}
th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:0.04em}
.badge{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:700}
.badge.normal{background:rgba(34,197,94,0.15);color:#4ade80;border:1px solid rgba(34,197,94,0.35)}
.badge.anomaly{background:rgba(245,158,11,0.18);color:#fbbf24;border:1px solid rgba(245,158,11,0.45)}
.badge.bad{background:rgba(239,68,68,0.15);color:#f87171;border:1px solid rgba(239,68,68,0.35)}
.grid-2{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:18px;margin-top:18px}
.grid-2 .panel{margin-top:0}
.plot{width:100%;height:360px}
.plot-tall{width:100%;height:430px}
.stages{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:12px 0 16px}
.stage-card{background:var(--surface-2);border:1px solid var(--border);border-radius:10px;padding:12px 14px;position:relative}
.stage-card.fault{border-color:rgba(245,158,11,0.5)}
.stage-card .st-label{font-size:12px;color:var(--muted);font-weight:600}
.stage-card .st-val{font-size:20px;font-weight:700;margin-top:4px}
.stage-card .st-meta{font-size:11px;color:var(--muted);margin-top:4px}
.edge-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;margin-top:10px}
.edge{padding:8px 10px;background:var(--surface-2);border:1px solid var(--border);border-radius:7px;font-size:12px;color:#cbd8e9;display:flex;justify-content:space-between}
.bad-text{color:#f87171;font-size:12px}
@media(max-width:640px){.grid-2{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div>
    <h1>GCN-GRU V2 · Online Boutique Anomaly Monitor</h1>
    <p>Microservice Telemetry, Observed Dependency Graph &amp; Fault-Injection Experiment View</p>
  </div>
  <div class="header-controls">
    <span id="sourcePill" class="pill recorded"><span class="dot"></span><span id="sourceText">Loading...</span></span>
    <span class="pill">Last Prediction: <span id="lastPred">--</span></span>
    <button id="toggleAuto" onclick="toggleAutoRefresh()">Auto: 10s</button>
    <button class="primary" onclick="refresh()">Refresh Now</button>
  </div>
</header>

<main>
  <div class="cards">
    <div class="card"><small>Services Monitored</small><strong id="total">--</strong><div class="sub">GCN-GRU V2 nodes</div></div>
    <div class="card"><small>Anomaly Candidates</small><strong id="anomalies" style="color:var(--anomaly)">--</strong><div class="sub">Score &gt; validation threshold</div></div>
    <div class="card"><small>Normal Services</small><strong id="normal" style="color:var(--normal)">--</strong><div class="sub">Within validation threshold</div></div>
    <div class="card"><small>Threshold Method</small><strong id="threshold" style="font-size:16px;margin-top:10px">--</strong><div class="sub" id="updated">Syncing...</div></div>
  </div>

  <!-- TASK 2: LIVE ANOMALY STATUS -->
  <section class="panel">
    <div class="panel-head">
      <h2>Live Microservice Anomaly Status &amp; Kubernetes Health</h2>
      <span class="muted" id="promStatus">Checking Prometheus...</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Service</th>
            <th>Anomaly Score</th>
            <th>Validation Threshold</th>
            <th>Ratio (Score / Thresh)</th>
            <th>Model Status</th>
            <th>Features</th>
            <th>Ready / Total Pods</th>
            <th>Restarts</th>
          </tr>
        </thead>
        <tbody id="services"></tbody>
      </table>
    </div>
  </section>

  <!-- TASK 4: OBSERVED MICROSERVICE DEPENDENCY GRAPH -->
  <section class="panel">
    <div class="panel-head">
      <h2>Observed Microservice Dependency Graph (10 Services · 12 Observed Edges)</h2>
      <span class="muted">Node color updates dynamically from live service status (Green = NORMAL, Amber = ANOMALY CANDIDATE)</span>
    </div>
    <div class="note">
      <strong>Scope Notice:</strong> This is an <strong>observed dependency graph</strong> derived from collected Jaeger trace calls (<code>research-data/dependencies.csv</code>), <strong>not</strong> a complete verified architecture. No missing edges are inferred.
    </div>
    <div id="depGraph" class="plot-tall"></div>
    <div id="edges" class="edge-list"></div>
  </section>

  <!-- TASK 3: INTERACTIVE PLOTLY GRAPHS -->
  <div class="grid-2">
    <section class="panel">
      <div class="panel-head">
        <h2>1. Anomaly Score Over Time</h2>
        <select id="anomalySvcSelect" onchange="renderAnomalyChart()">
          <option value="ALL">All 10 Services</option>
        </select>
      </div>
      <div id="anomalyChart" class="plot"></div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>2. Fault Injection Stages vs Observed Frontend Latency</h2>
        <span class="muted">Actual Jaeger spans</span>
      </div>
      <div id="stageLatencyChart" class="plot"></div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>3. CPU Usage Over Time (Cores)</h2>
        <span class="muted" id="cpuSource">Telemetry</span>
      </div>
      <div id="cpuChart" class="plot"></div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>4. Memory Usage Over Time (MiB)</h2>
        <span class="muted" id="memSource">Telemetry</span>
      </div>
      <div id="memChart" class="plot"></div>
    </section>
  </div>

  <section class="panel">
    <div class="panel-head">
      <h2>5. Observed Trace Latency Over Time (Jaeger Spans)</h2>
      <span class="muted" id="traceCountLabel">Actual span durations</span>
    </div>
    <div id="traceLatencyChart" class="plot"></div>
  </section>

  <!-- TASK 5: EXPERIMENT VIEW -->
  <section class="panel">
    <div class="panel-head">
      <h2>Fault Injection Experiment View — 4 Stages (Baseline 0 ms → Fault 100 ms → Fault 300 ms → Recovery 0 ms)</h2>
      <span class="muted" id="experimentRun">Loading experiment...</span>
    </div>
    <div class="note">
      Actual Jaeger application-span measurements collected during the four experiment stages. Values are observed latency, not model predictions.
    </div>
    <div id="stageCards" class="stages"></div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Stage</th><th>Service</th><th>Spans</th><th>Median Latency (ms)</th><th>P95 Latency (ms)</th></tr></thead>
        <tbody id="experimentRows"></tbody>
      </table>
    </div>
  </section>

  <!-- TASK 6: INTERPRETATION & LIMITATIONS -->
  <section class="panel">
    <div class="panel-head"><h2>Interpretation &amp; Scientific Limitations</h2></div>
    <p class="note" id="note"></p>
    <p class="muted">Scores measure forecast MSE against the saved healthy-baseline GCN-GRU V2 model. Each service uses its own validation threshold. These are experimental anomaly indicators, not failure probabilities or validated cascading-failure predictions. Early warning is not claimed unless timestamps prove it.</p>
    <p id="kubeerror" class="bad-text"></p>
  </section>
</main>

<script>
let LAST_DATA = null;
let AUTO_REFRESH = true;
let TIMER_ID = null;

const PLOT_LAYOUT_BASE = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(17,28,48,0.45)',
  font: { color: '#e6edf7', size: 11 },
  margin: { t: 28, r: 18, b: 48, l: 56 },
  xaxis: { gridcolor: '#22334e', zerolinecolor: '#22334e' },
  yaxis: { gridcolor: '#22334e', zerolinecolor: '#22334e' },
  legend: { orientation: 'h', y: -0.22, font: { size: 10 } }
};

function toggleAutoRefresh() {
  AUTO_REFRESH = !AUTO_REFRESH;
  const btn = document.getElementById('toggleAuto');
  btn.textContent = AUTO_REFRESH ? 'Auto: 10s' : 'Paused';
  if (AUTO_REFRESH) {
    refresh();
    TIMER_ID = setInterval(refresh, 10000);
  } else if (TIMER_ID) {
    clearInterval(TIMER_ID);
    TIMER_ID = null;
  }
}

function statusBadge(status) {
  if (status === 'NORMAL') return '<span class="badge normal">NORMAL</span>';
  if (status === 'ANOMALY CANDIDATE') return '<span class="badge anomaly">ANOMALY CANDIDATE</span>';
  return `<span class="badge bad">${status}</span>`;
}

function renderAnomalyChart() {
  if (!LAST_DATA) return;
  const rows = (LAST_DATA.charts && LAST_DATA.charts.anomaly_timeline) || [];
  const selected = document.getElementById('anomalySvcSelect').value;
  if (!rows.length) {
    Plotly.purge('anomalyChart');
    return;
  }

  const bySvc = {};
  rows.forEach(r => {
    if (selected !== 'ALL' && r.service !== selected) return;
    if (!bySvc[r.service]) bySvc[r.service] = { x: [], y: [], thresh: r.threshold, text: [] };
    bySvc[r.service].x.push(r.time);
    bySvc[r.service].y.push(r.score);
    bySvc[r.service].text.push(`${r.service}<br>Score: ${r.score}<br>Status: ${r.status}<br>Stage: ${r.stage} (${r.injected_latency_ms} ms)`);
  });

  const traces = Object.keys(bySvc).sort().map(svc => ({
    name: svc,
    x: bySvc[svc].x,
    y: bySvc[svc].y,
    text: bySvc[svc].text,
    hoverinfo: 'text',
    mode: 'lines+markers',
    marker: { size: 6 },
    line: { width: 2 }
  }));

  if (selected !== 'ALL' && bySvc[selected] && bySvc[selected].thresh !== null) {
    const xs = bySvc[selected].x;
    traces.push({
      name: `Threshold (${bySvc[selected].thresh})`,
      x: [xs[0], xs[xs.length - 1]],
      y: [bySvc[selected].thresh, bySvc[selected].thresh],
      mode: 'lines',
      line: { color: '#f59e0b', width: 2, dash: 'dash' }
    });
  }

  Plotly.react('anomalyChart', traces, {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: 'MSE Anomaly Score' },
    xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: 'Prediction Time (UTC)' }
  }, { responsive: true, displayModeBar: false });
}

function renderResourceCharts(d) {
  const res = (d.charts && d.charts.resource_timeline) || { timestamps: [], services: {} };
  const ts = res.timestamps || [];
  document.getElementById('cpuSource').textContent = res.source === 'live_prometheus' ? 'Live Prometheus' : 'Recorded Experiment';
  document.getElementById('memSource').textContent = res.source === 'live_prometheus' ? 'Live Prometheus' : 'Recorded Experiment';

  const cpuTraces = [];
  const memTraces = [];
  Object.keys(res.services || {}).sort().forEach(svc => {
    const s = res.services[svc];
    cpuTraces.push({ name: svc, x: ts, y: s.cpu, mode: 'lines+markers', marker: { size: 4 }, line: { width: 1.8 } });
    memTraces.push({ name: svc, x: ts, y: s.memory_mib, mode: 'lines+markers', marker: { size: 4 }, line: { width: 1.8 } });
  });

  Plotly.react('cpuChart', cpuTraces, {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: 'CPU (cores)' }
  }, { responsive: true, displayModeBar: false });

  Plotly.react('memChart', memTraces, {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: 'Memory (MiB)' }
  }, { responsive: true, displayModeBar: false });
}

function renderStageLatencyChart(d) {
  const stages = (d.charts && d.charts.stage_frontend_latency) || [];
  if (!stages.length) return;

  const x = stages.map(s => `Stage ${s.stage_number}: ${s.stage_label}`);
  const traces = [
    { name: 'Median (ms)', x, y: stages.map(s => s.median_ms), type: 'bar', marker: { color: '#3b82f6' } },
    { name: 'P95 (ms)', x, y: stages.map(s => s.p95_ms), type: 'bar', marker: { color: '#f59e0b' } }
  ];

  Plotly.react('stageLatencyChart', traces, {
    ...PLOT_LAYOUT_BASE,
    barmode: 'group',
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: 'Frontend Latency (ms)' }
  }, { responsive: true, displayModeBar: false });
}

function renderTraceTimelineChart(d) {
  const rows = (d.charts && d.charts.trace_timeline) || [];
  document.getElementById('traceCountLabel').textContent = `${rows.length} observed Jaeger spans`;
  if (!rows.length) return;

  const bySvc = {};
  rows.forEach(r => {
    if (!bySvc[r.service]) bySvc[r.service] = { x: [], y: [], text: [] };
    bySvc[r.service].x.push(r.time);
    bySvc[r.service].y.push(r.duration_ms);
    bySvc[r.service].text.push(`${r.service}<br>${r.span_name}<br>Duration: ${r.duration_ms} ms<br>${r.stage_label}`);
  });

  const traces = Object.keys(bySvc).sort().map(svc => ({
    name: svc,
    x: bySvc[svc].x,
    y: bySvc[svc].y,
    text: bySvc[svc].text,
    hoverinfo: 'text',
    mode: 'markers',
    marker: { size: 8, opacity: 0.85 }
  }));

  Plotly.react('traceLatencyChart', traces, {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: 'Observed Span Duration (ms)' },
    xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: 'Span Timestamp (UTC)' }
  }, { responsive: true, displayModeBar: false });
}

function renderDependencyGraph(d) {
  // Deterministic layered layout for the 10 Online Boutique services
  const pos = {
    frontend: [0.08, 0.50],
    adservice: [0.46, 0.90],
    cartservice: [0.46, 0.76],
    currencyservice: [0.46, 0.62],
    productcatalogservice: [0.46, 0.48],
    recommendationservice: [0.46, 0.34],
    shippingservice: [0.46, 0.20],
    checkoutservice: [0.46, 0.06],
    emailservice: [0.88, 0.26],
    paymentservice: [0.88, 0.08]
  };

  const svcMap = {};
  (d.services || []).forEach(s => { svcMap[s.service] = s; });

  const edgeX = [], edgeY = [];
  const midX = [], midY = [], midText = [];
  (d.edges || []).forEach(e => {
    const p1 = pos[e.source_service];
    const p2 = pos[e.target_service];
    if (!p1 || !p2) return;
    edgeX.push(p1[0], p2[0], null);
    edgeY.push(p1[1], p2[1], null);
    midX.push((p1[0] + p2[0]) / 2);
    midY.push((p1[1] + p2[1]) / 2);
    midText.push(`${e.source_service} → ${e.target_service}<br>Observed calls: ${e.call_count}<br>Avg duration: ${e.avg_duration_ms} ms`);
  });

  const edgeTrace = {
    x: edgeX, y: edgeY,
    mode: 'lines',
    line: { color: '#475569', width: 1.8 },
    hoverinfo: 'none',
    showlegend: false
  };

  const edgeHoverTrace = {
    x: midX, y: midY,
    mode: 'markers',
    marker: { size: 10, color: 'rgba(148,163,184,0.25)' },
    text: midText,
    hoverinfo: 'text',
    showlegend: false
  };

  const nodeNames = Object.keys(pos);
  const nodeX = [], nodeY = [], nodeColor = [], nodeLineColor = [], nodeText = [], nodeLabel = [];
  nodeNames.forEach(name => {
    const info = svcMap[name] || { status: 'INSUFFICIENT DATA', score: null, threshold: null };
    nodeX.push(pos[name][0]);
    nodeY.push(pos[name][1]);
    const isAnom = info.status === 'ANOMALY CANDIDATE';
    const isNorm = info.status === 'NORMAL';
    nodeColor.push(isAnom ? '#f59e0b' : isNorm ? '#22c55e' : '#64748b');
    nodeLineColor.push(isAnom ? '#fef08a' : '#0b1220');
    const scoreStr = info.score === null || info.score === undefined ? 'N/A' : info.score.toFixed(5);
    const threshStr = info.threshold === null || info.threshold === undefined ? 'N/A' : info.threshold.toFixed(5);
    nodeLabel.push(`<b>${name}</b>`);
    nodeText.push(`<b>${name}</b><br>Status: ${info.status}<br>Score: ${scoreStr}<br>Threshold: ${threshStr}`);
  });

  const nodeTrace = {
    x: nodeX, y: nodeY,
    mode: 'markers+text',
    text: nodeLabel,
    textposition: 'right',
    textfont: { color: '#e6edf7', size: 11 },
    hovertext: nodeText,
    hoverinfo: 'text',
    marker: {
      size: 20,
      color: nodeColor,
      line: { color: nodeLineColor, width: 2.5 }
    },
    showlegend: false
  };

  Plotly.react('depGraph', [edgeTrace, edgeHoverTrace, nodeTrace], {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(17,28,48,0.45)',
    margin: { t: 16, r: 120, b: 16, l: 24 },
    xaxis: { visible: false, range: [-0.02, 1.12] },
    yaxis: { visible: false, range: [-0.02, 1.02] },
    hovermode: 'closest'
  }, { responsive: true, displayModeBar: false });
}

async function refresh() {
  try {
    const response = await fetch('/api/data');
    const d = await response.json();
    if (d.error) throw new Error(d.error);
    LAST_DATA = d;

    const anomalies = d.services.filter(s => s.status === 'ANOMALY CANDIDATE').length;
    const normals = d.services.filter(s => s.status === 'NORMAL').length;
    document.getElementById('total').textContent = d.services.length;
    document.getElementById('anomalies').textContent = anomalies;
    document.getElementById('normal').textContent = normals;
    document.getElementById('threshold').textContent = d.threshold;
    document.getElementById('updated').textContent = 'UI refreshed: ' + new Date().toLocaleTimeString();
    document.getElementById('lastPred').textContent = d.last_prediction_time || '--';
    document.getElementById('promStatus').textContent = d.prometheus_status || '';
    document.getElementById('note').textContent = d.note;

    const pill = document.getElementById('sourcePill');
    const isLive = d.data_source === 'live_prometheus';
    pill.className = 'pill ' + (isLive ? 'live' : 'recorded');
    document.getElementById('sourceText').textContent = isLive
      ? 'LIVE PROMETHEUS + GCN-GRU V2'
      : 'PROMETHEUS OFFLINE (WAITING FOR LIVE METRICS)';

    // Populate service dropdown once
    const sel = document.getElementById('anomalySvcSelect');
    if (sel.options.length <= 1) {
      d.services.map(s => s.service).sort().forEach(svc => {
        const opt = document.createElement('option');
        opt.value = svc;
        opt.textContent = svc;
        sel.appendChild(opt);
      });
    }

    // Service table
    document.getElementById('services').innerHTML = d.services.map(s => {
      const h = s.health || { ready: 0, pods: 0, restarts: 0 };
      const scoreStr = s.score === null ? 'N/A' : s.score.toFixed(5);
      const threshStr = s.threshold === null || s.threshold === undefined ? 'N/A' : s.threshold.toFixed(5);
      const ratio = (s.score !== null && s.threshold) ? (s.score / s.threshold).toFixed(2) + 'x' : '--';
      return `<tr>
        <td><strong>${s.service}</strong></td>
        <td>${scoreStr}</td>
        <td>${threshStr}</td>
        <td>${ratio}</td>
        <td>${statusBadge(s.status)}</td>
        <td>${s.observed_features}/2</td>
        <td>${h.ready} / ${h.pods}</td>
        <td>${h.restarts}</td>
      </tr>`;
    }).join('');

    // Dependency edge list
    document.getElementById('edges').innerHTML = (d.edges || []).map(e =>
      `<div class="edge"><span>${e.source_service} → ${e.target_service}</span><span class="muted">${e.call_count} calls · ${e.avg_duration_ms} ms</span></div>`
    ).join('');

    // Experiment stages
    const exp = d.experiment || { rows: [], stages: [] };
    document.getElementById('experimentRun').textContent = exp.run ? `Experiment run: ${exp.run}` : 'No experiment data found.';
    document.getElementById('stageCards').innerHTML = (exp.stages || []).map(st => `
      <div class="stage-card ${st.injected_latency_ms > 0 ? 'fault' : ''}">
        <div class="st-label">Stage ${st.stage_number} · ${st.stage_label}</div>
        <div class="st-val">${st.p95_ms.toFixed(2)} ms <span class="muted">P95</span></div>
        <div class="st-meta">Frontend Median: ${st.median_ms.toFixed(2)} ms · ${st.spans} spans</div>
      </div>
    `).join('');

    document.getElementById('experimentRows').innerHTML = (exp.rows || []).map(r => `<tr>
      <td>${r.stage}</td><td>${r.service}</td><td>${r.spans}</td>
      <td>${Number(r.median_ms).toFixed(4)}</td><td>${Number(r.p95_ms).toFixed(4)}</td>
    </tr>`).join('') || '<tr><td colspan="5">No trace measurements available.</td></tr>';

    document.getElementById('kubeerror').textContent = d.kubernetes_error
      ? 'Kubernetes pod status unavailable: ' + d.kubernetes_error
      : '';

    // Render Plotly charts if Plotly loaded
    if (typeof Plotly !== 'undefined') {
      renderDependencyGraph(d);
      renderAnomalyChart();
      renderStageLatencyChart(d);
      renderResourceCharts(d);
      renderTraceTimelineChart(d);
    }
  } catch (e) {
    document.getElementById('updated').textContent = 'Dashboard error: ' + e.message;
  }
}

refresh();
TIMER_ID = setInterval(refresh, 10000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/data":
            try:
                payload = json.dumps(get_dashboard_data()).encode()
                self.send_response(200)
            except Exception as exc:
                payload = json.dumps({"error": str(exc)}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/":
            payload = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


if __name__ == "__main__":
    print("Dashboard running at http://localhost:8050")
    ThreadingHTTPServer(("0.0.0.0", 8050), Handler).serve_forever()
