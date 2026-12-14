import json, csv, re
from collections import Counter, defaultdict

INPUT = "research-data/frontend-traces.json"
OUT = "research-data"

with open(INPUT) as f:
    data = json.load(f)

def get_attrs(items):
    result = {}
    for item in items:
        value = item.get("value", {})
        result[item["key"]] = (
            value.get("stringValue")
            or value.get("intValue")
            or value.get("doubleValue")
            or value.get("boolValue")
            or ""
        )
    return result

spans = []
edges = defaultdict(list)
services = set()

for resource in data["result"].get("resourceSpans", []):
    resource_attrs = get_attrs(
        resource.get("resource", {}).get("attributes", [])
    )
    source = resource_attrs.get("service.name", "unknown")
    services.add(source)

    for scope in resource.get("scopeSpans", []):
        for span in scope.get("spans", []):
            kind = span.get("kind", 0)
            attrs = get_attrs(span.get("attributes", []))

            start = int(span.get("startTimeUnixNano", 0))
            end = int(span.get("endTimeUnixNano", 0))
            duration = max(0, (end - start) / 1_000_000)

            spans.append({
                "trace_id": span.get("traceId", ""),
                "service": source,
                "span_name": span.get("name", ""),
                "span_kind": kind,
                "span_type": {2: "SERVER", 3: "CLIENT"}.get(kind, "OTHER"),
                "start_time_ns": start,
                "end_time_ns": end,
                "duration_ms": round(duration, 3),
                "rpc_status": attrs.get("rpc.response.status_code", ""),
                "http_method": attrs.get("http.request.method", "")
                               or attrs.get("http.method", "")
            })

            # Only outgoing client spans are used to create dependency edges.
            if kind == 3:
                method = attrs.get("rpc.method", "") or span.get("name", "")
                match = re.search(r"([A-Za-z]+Service)/", method)

                if match and match.group(1).lower() in {"adservice", "cartservice", "checkoutservice", "currencyservice", "emailservice", "frontend", "paymentservice", "productcatalogservice", "recommendationservice", "shippingservice"}:
                    target = match.group(1)
                    target = target.lower()
                    edges[(source, target)].append(duration)
                    services.add(target)

with open(f"{OUT}/spans.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=spans[0].keys())
    writer.writeheader()
    writer.writerows(spans)

with open(f"{OUT}/services.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["service"])
    for service in sorted(services):
        writer.writerow([service])

with open(f"{OUT}/dependencies.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["source_service", "target_service",
                     "call_count", "avg_duration_ms"])
    for (source, target), durations in sorted(edges.items()):
        writer.writerow([
            source, target, len(durations),
            round(sum(durations) / len(durations), 3)
        ])

print("EXTRACTION COMPLETE")
print("Total spans:", len(spans))
print("Services:", len(services))
print("Unique dependencies:", len(edges))
print("\nFiles created:")
for name in ["services.csv", "dependencies.csv", "spans.csv"]:
    print(f"research-data/{name}")

print("\nDEPENDENCY EDGES:")
for (source, target), durations in sorted(edges.items()):
    print(f"{source} -> {target}: {len(durations)} calls")
