import json
import subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "research-data"
MODEL_PATH = DATA / "model" / "gcn_gru_model.pt"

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

def get_model_scores():
    saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    services = saved["services"]
    mean, std = saved["mean"], saved["std"]
    threshold = float(saved["threshold"])
    seq = int(saved["sequence_length"])

    m = pd.read_csv(DATA / "metrics.csv")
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
        raise RuntimeError("Not enough metric history to run inference.")

    data = wide.to_numpy(dtype=np.float32).reshape(
        len(wide), len(services), 2
    )
    data = np.clip(
        (data - mean) / np.where(std < 1e-8, 1, std), -8, 8
    )
    x = torch.tensor(data[-seq:]).unsqueeze(0)

    edges = pd.read_csv(DATA / "dependencies.csv")
    idx = {s: i for i, s in enumerate(services)}
    A = np.eye(len(services), dtype=np.float32)

    for _, e in edges.iterrows():
        if e.source_service in idx and e.target_service in idx:
            A[idx[e.source_service], idx[e.target_service]] = 1
            A[idx[e.target_service], idx[e.source_service]] = 1

    A /= np.sqrt(A.sum(1, keepdims=True) * A.sum(0, keepdims=True))

    model = GCNGRU()
    model.load_state_dict(saved["model_state"])
    model.eval()

    with torch.no_grad():
        forecast = model(x, torch.tensor(A)).squeeze(0).numpy()

    errors = ((forecast - data[-1]) ** 2).mean(axis=1)

    results = []
    for service, score in zip(services, errors):
        results.append({
            "service": service,
            "score": round(float(score), 5),
            "status": "ANOMALY CANDIDATE" if score > threshold else "NORMAL"
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results, threshold, services

def get_pod_health(services):
    health = {s: {"pods": 0, "ready": 0, "restarts": 0}
              for s in services}

    try:
        result = subprocess.run(
            ["kubectl", "get", "pods", "-n", "default", "-o", "json"],
            capture_output=True, text=True, timeout=8, check=True
        )
        pods = json.loads(result.stdout).get("items", [])

        for pod in pods:
            name = pod["metadata"]["name"]
            service = next(
                (s for s in services if name.startswith(s + "-")), None
            )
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

def get_dashboard_data():
    results, threshold, services = get_model_scores()
    health, kube_error = get_pod_health(services)
    edges = pd.read_csv(DATA / "dependencies.csv").fillna("").to_dict("records")

    for item in results:
        item["health"] = health[item["service"]]

    return {
        "services": results,
        "edges": edges,
        "threshold": round(threshold, 5),
        "kubernetes_error": kube_error,
        "note": "Experimental healthy-baseline anomaly indicator. Not a failure probability or validated cascading-failure prediction."
    }

HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GCN-GRU Microservice Monitor</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#101827;color:#e8eef8;font-family:Arial,sans-serif}
header{padding:22px 5%;background:#172338;border-bottom:1px solid #30415c}
h1{margin:0;font-size:25px}
header p{color:#aabbd1;margin:8px 0 0}
main{max-width:1200px;margin:auto;padding:24px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}
.card,.panel{background:#1a2940;border:1px solid #30415c;border-radius:12px;padding:18px}
.card small{color:#aabbd1}
.card strong{display:block;font-size:27px;margin-top:10px}
.panel{margin-top:20px;overflow-x:auto}
h2{font-size:18px;margin:0 0 15px}
table{width:100%;border-collapse:collapse;min-width:650px}
th,td{text-align:left;padding:12px 10px;border-bottom:1px solid #30415c}
th{color:#aabbd1;font-size:13px}
.normal{color:#62d9a2;font-weight:bold}
.anomaly{color:#ffb45e;font-weight:bold}
.bad{color:#ff7777}
.good{color:#62d9a2}
.edge-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px}
.edge{padding:10px;background:#22334c;border-radius:7px;color:#cbd8e9}
.note{color:#f5ca79;line-height:1.5}
#updated{color:#aabbd1;font-size:13px}
button{background:#385d91;color:white;border:0;border-radius:7px;padding:10px 15px;cursor:pointer}
</style>
</head>
<body>
<header>
<h1>GCN-GRU Microservice Monitor</h1>
<p>Online Boutique · Experimental anomaly monitoring dashboard</p>
</header>
<main>
<div class="cards">
<div class="card"><small>Services monitored</small><strong id="total">--</strong></div>
<div class="card"><small>Anomaly candidates</small><strong id="anomalies">--</strong></div>
<div class="card"><small>Normal services</small><strong id="normal">--</strong></div>
<div class="card"><small>Healthy threshold</small><strong id="threshold">--</strong></div>
</div>

<section class="panel">
<h2>Service scores and Kubernetes health</h2>
<p id="updated">Loading...</p>
<table>
<thead><tr><th>Service</th><th>Anomaly score</th><th>Model status</th><th>Ready pods</th><th>Total pods</th><th>Restarts</th></tr></thead>
<tbody id="services"></tbody>
</table>
</section>

<section class="panel">
<h2>Observed service dependencies</h2>
<p class="note">These are the 12 dependencies observed in the collected traces, not necessarily the complete application dependency graph.</p>
<div id="edges" class="edge-list"></div>
</section>

<section class="panel">
<h2>Interpretation and limitations</h2>
<p class="note" id="note"></p>
<p>Scores measure forecast error against the saved healthy-baseline model. They are not failure probabilities. The threshold is provisional and based on a small healthy validation set.</p>
<p id="kubeerror" class="bad"></p>
<button onclick="refresh()">Refresh now</button>
</section>
</main>
<script>
async function refresh(){
 try{
  const response=await fetch('/api/data');
  const d=await response.json();
  if(d.error) throw new Error(d.error);
  const anomalies=d.services.filter(s=>s.status!=='NORMAL').length;
  document.getElementById('total').textContent=d.services.length;
  document.getElementById('anomalies').textContent=anomalies;
  document.getElementById('normal').textContent=d.services.length-anomalies;
  document.getElementById('threshold').textContent=d.threshold;
  document.getElementById('updated').textContent='Updated: '+new Date().toLocaleTimeString();
  document.getElementById('note').textContent=d.note;
  document.getElementById('kubeerror').textContent=d.kubernetes_error ?
    'Kubernetes status unavailable: '+d.kubernetes_error : '';
  document.getElementById('services').innerHTML=d.services.map(s=>{
   const h=s.health;
   return `<tr>
    <td>${s.service}</td><td>${s.score.toFixed(5)}</td>
    <td class="${s.status==='NORMAL'?'normal':'anomaly'}">${s.status}</td>
    <td>${h.ready}</td><td>${h.pods}</td><td class="${h.restarts>0?'anomaly':''}">${h.restarts}</td>
   </tr>`;
  }).join('');
  document.getElementById('edges').innerHTML=d.edges.map(e=>
   `<div class="edge">${e.source_service} → ${e.target_service}</div>`
  ).join('');
 }catch(e){
  document.getElementById('updated').textContent='Dashboard error: '+e.message;
 }
}
refresh();
setInterval(refresh,15000);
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
