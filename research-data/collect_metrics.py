import urllib.request, urllib.parse, json, csv, time

BASE = "http://localhost:9091/api/v1/query_range"
end = int(time.time())
start = end - 3600

queries = {
    "cpu_cores": 'sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="default",container!="",container!="POD"}[5m]))',
    "memory_bytes": 'sum by (pod) (container_memory_working_set_bytes{namespace="default",container!="",container!="POD"})'
}

data = {}

for metric, query in queries.items():
    params = urllib.parse.urlencode({
        "query": query, "start": start, "end": end, "step": 15
    })
    url = BASE + "?" + params
    with urllib.request.urlopen(url, timeout=30) as response:
        result = json.load(response)

    if result["status"] != "success":
        raise RuntimeError(result)

    for series in result["data"]["result"]:
        pod = series["metric"].get("pod", "unknown")
        for timestamp, value in series["values"]:
            row = data.setdefault((timestamp, pod), {})
            row[metric] = value

with open("research-data/metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["timestamp", "pod", "cpu_cores", "memory_bytes"])
    for (timestamp, pod), values in sorted(data.items()):
        writer.writerow([
            timestamp, pod,
            values.get("cpu_cores", ""),
            values.get("memory_bytes", "")
        ])

print("Metrics exported:", len(data), "records")
print("File: research-data/metrics.csv")
