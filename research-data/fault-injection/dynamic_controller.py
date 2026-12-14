import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research-data" / "fault-injection" / "results"

PROM = "http://localhost:9091"
JAEGER = "http://localhost:16688"
KUBECTL = "kubectl"

CHAOS_NAME = "currencyservice-dynamic-delay"
NAMESPACE = "chaos-mesh"
DURATION = 45
STEP = 15

TRACE_SERVICES = ["frontend", "currencyservice"]

QUERIES = {
    "cpu_cores": 'sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="default",container!="",container!="POD"}[5m]))',
    "memory_bytes": 'sum by (pod) (container_memory_working_set_bytes{namespace="default",container!="",container!="POD"})'
}


def command(args, input_text=None):
    result = subprocess.run(
        args, input=input_text, text=True,
        capture_output=True
    )
    if result.returncode != 0:
        print("COMMAND ERROR:", result.stderr)
        print("COMMAND OUTPUT:", result.stdout)
        result.check_returncode()
    return result


def get_json(url, timeout=30):
    request = urllib.request.Request(
        url, headers={"Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def preflight():
    print("\nChecking data collection connections...")

    prom = urllib.request.urlopen(
        PROM + "/-/ready", timeout=5
    )
    if prom.status != 200:
        raise RuntimeError("Prometheus is not ready.")

    jaeger = get_json(JAEGER + "/api/v3/services", timeout=10)
    services = jaeger.get("services", [])

    if not services:
        raise RuntimeError("Jaeger returned no services.")

    print("Prometheus: OK")
    print("Jaeger: OK")
    print("Jaeger services:", ", ".join(services))


def delete_fault():
    command([
        KUBECTL, "delete", "networkchaos", CHAOS_NAME,
        "-n", NAMESPACE, "--ignore-not-found=true"
    ])


def apply_fault(latency):
    delete_fault()

    if latency == 0:
        print("No injected latency: baseline/recovery stage.")
        return

    manifest = {
        "apiVersion": "chaos-mesh.org/v1alpha1",
        "kind": "NetworkChaos",
        "metadata": {
            "name": CHAOS_NAME,
            "namespace": NAMESPACE
        },
        "spec": {
            "action": "delay",
            "mode": "all",
            "selector": {
                "namespaces": ["default"],
                "labelSelectors": {"app": "currencyservice"}
            },
            "delay": {"latency": f"{latency}ms"},
            "direction": "to",
            "duration": f"{DURATION}s"
        }
    }

    command(
        [KUBECTL, "apply", "-f", "-"],
        json.dumps(manifest)
    )


def collect_metrics(start, end, stage_file):
    rows = {}

    for metric, query in QUERIES.items():
        params = urllib.parse.urlencode({
            "query": query,
            "start": start,
            "end": end,
            "step": STEP
        })
        result = get_json(
            f"{PROM}/api/v1/query_range?{params}"
        )

        if result.get("status") != "success":
            raise RuntimeError(
                f"Prometheus query failed: {result}"
            )

        for series in result["data"]["result"]:
            pod = series["metric"].get("pod", "unknown")
            for timestamp, value in series["values"]:
                row = rows.setdefault((timestamp, pod), {})
                row[metric] = value

    with stage_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", "pod", "cpu_cores", "memory_bytes"
        ])
        for (timestamp, pod), values in sorted(rows.items()):
            writer.writerow([
                timestamp, pod,
                values.get("cpu_cores", ""),
                values.get("memory_bytes", "")
            ])

    return len(rows)


def iso_time(timestamp):
    return datetime.fromtimestamp(
        timestamp, timezone.utc
    ).isoformat(timespec="seconds").replace("+00:00", "Z")


def collect_traces(start, end, trace_file):
    rows = {}
    start_text = iso_time(start)
    end_text = iso_time(end)

    for service in TRACE_SERVICES:
        params = urllib.parse.urlencode({
            "query.serviceName": service,
            "query.startTimeMin": start_text,
            "query.startTimeMax": end_text,
            "query.searchDepth": "500"
        })

        url = f"{JAEGER}/api/v3/traces?{params}"
        data = get_json(url, timeout=30)
        resource_spans = data.get(
            "result", {}
        ).get("resourceSpans", [])

        for resource in resource_spans:
            attributes = resource.get(
                "resource", {}
            ).get("attributes", [])

            resource_service = ""
            for attr in attributes:
                if attr.get("key") == "service.name":
                    resource_service = attr.get(
                        "value", {}
                    ).get("stringValue", "")

            for scope in resource.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    name = span.get("name", "")

                    # Ignore health checks and telemetry export traffic.
                    if "health" in name.lower():
                        continue
                    if "traceservice/export" in name.lower():
                        continue
                    if name == "/api/v3/traces":
                        continue

                    start_ns = int(span.get(
                        "startTimeUnixNano", "0"
                    ))
                    end_ns = int(span.get(
                        "endTimeUnixNano", "0"
                    ))

                    if not start_ns or end_ns < start_ns:
                        continue

                    duration_ms = (end_ns - start_ns) / 1_000_000
                    span_time = start_ns / 1_000_000_000

                    status = span.get("status", {})
                    status_code = status.get("code", "")

                    key = (
                        span.get("traceId", ""),
                        span.get("spanId", "")
                    )

                    rows[key] = [
                        span_time,
                        resource_service or service,
                        name,
                        span.get("kind", ""),
                        round(duration_ms, 4),
                        status_code,
                        span.get("traceId", ""),
                        span.get("spanId", "")
                    ]

    with trace_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", "service", "span_name", "span_kind",
            "duration_ms", "status_code", "trace_id", "span_id"
        ])
        writer.writerows(sorted(
            rows.values(), key=lambda row: row[0]
        ))

    return len(rows)


def run_prediction(stage_files, result_dir):
    original = ROOT / "research-data" / "metrics.csv"
    combined = result_dir / "combined_metrics.csv"

    with combined.open("w", newline="") as output:
        writer = csv.writer(output)

        with original.open(newline="") as source:
            writer.writerows(csv.reader(source))

        for path in stage_files:
            with path.open(newline="") as source:
                reader = csv.reader(source)
                next(reader, None)
                writer.writerows(reader)

    result = command([
        sys.executable,
        str(ROOT / "research-data" / "model" / "predict_v2.py"),
        str(combined)
    ])

    return result.stdout


def append_prediction_rows(output, prediction_time, stage, latency, writer):
    target = re.search(r"Target timestamp:\s*(\d+)", output)
    pattern = re.compile(
        r"^\s*([A-Za-z0-9_-]+)\s+([0-9.]+)\s+"
        r"(ANOMALY CANDIDATE|NORMAL|INSUFFICIENT DATA)"
        r"\s+observed_features=(\d+)/(\d+)",
        re.MULTILINE
    )
    count = 0
    for match in pattern.finditer(output):
        writer.writerow([
            prediction_time, stage, latency,
            target.group(1) if target else "",
            match.group(1), match.group(2), match.group(3),
            match.group(4), match.group(5)
        ])
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--execute", action="store_true",
        help="Actually apply network faults"
    )
    parser.add_argument(
        "--stage-seconds", type=int, default=30
    )
    args = parser.parse_args()

    if args.stage_seconds < 15:
        parser.error("Use at least 15 seconds per stage.")

    stages = [0, 100, 300, 0]

    print("Target: currencyservice in namespace default")
    print("Latency stages:", stages, "ms")
    print("Duration per stage:", args.stage_seconds, "seconds")
    print("Trace services:", TRACE_SERVICES)

    if not args.execute:
        print("\nDRY RUN: no faults will be applied.")
        return

    # Verify both collectors before any fault can be applied.
    preflight()

    confirmation = input(
        "\nThis will inject network latency into currencyservice. "
        "Type INJECT to continue: "
    )
    if confirmation != "INJECT":
        print("Cancelled. No fault was applied.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = OUT / timestamp
    result_dir.mkdir(parents=True, exist_ok=True)

    metric_files = []
    summary = []
    prediction = ""
    experiment_start = int(time.time())
    rolling_file = result_dir / "rolling_metrics.csv"
    timeline_file = result_dir / "rolling_predictions.csv"
    rolling_count = 0

    try:
        with timeline_file.open("w", newline="") as timeline:
            writer = csv.writer(timeline)
            writer.writerow([
                "prediction_time_utc", "stage", "injected_latency_ms",
                "model_target_timestamp", "service", "anomaly_score",
                "status", "observed_features", "total_features"
            ])

            for index, latency in enumerate(stages):
                stage_number = index + 1
                print(f"\\nStage {stage_number}/{len(stages)}: {latency} ms")
                apply_fault(latency)

                start = int(time.time())
                stage_end = start + args.stage_seconds
                next_poll = start + STEP

                while time.time() < stage_end:
                    wait = min(next_poll, stage_end) - time.time()
                    if wait > 0:
                        time.sleep(wait)

                    poll_end = int(time.time())
                    if poll_end <= experiment_start:
                        continue

                    try:
                        collect_metrics(experiment_start, poll_end, rolling_file)
                        output = run_prediction([rolling_file], result_dir)
                        added = append_prediction_rows(
                            output, iso_time(poll_end),
                            stage_number, latency, writer
                        )
                        timeline.flush()
                        rolling_count += added
                        (result_dir / "latest_rolling_prediction.txt").write_text(output)
                        print(
                            f"Rolling prediction: {added} service rows "
                            f"at {iso_time(poll_end)}"
                        )
                    except Exception as exc:
                        print("Rolling prediction unavailable:", exc)

                    next_poll += STEP
                    if poll_end >= stage_end:
                        break

                end = int(time.time())
                metric_file = result_dir / f"stage_{stage_number}_{latency}ms.csv"
                trace_file = result_dir / f"stage_{stage_number}_{latency}ms_traces.csv"

                metric_count = collect_metrics(start, end, metric_file)
                trace_count = collect_traces(start, end, trace_file)
                metric_files.append(metric_file)

                print(f"Collected {metric_count} metric records.")
                print(f"Collected {trace_count} application spans.")

                summary.append({
                    "stage": stage_number,
                    "latency_ms": latency,
                    "start": start,
                    "end": end,
                    "metric_records": metric_count,
                    "trace_spans": trace_count
                })

        prediction = run_prediction(metric_files, result_dir)
        (result_dir / "prediction.txt").write_text(prediction)
        print(f"Rolling prediction rows saved: {rolling_count}")

    finally:
        print("\nRemoving any active fault...")
        try:
            delete_fault()
            print("Cleanup command completed.")
        except Exception as exc:
            print("WARNING: Automatic cleanup failed:", exc)
            print("Verify NetworkChaos is removed.")

    (result_dir / "stages.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nExperiment data saved to:", result_dir)
    print("\nPrediction output:")
    print(prediction)
    print(
        "\nNOTE: GCN-GRU prediction currently uses CPU/memory. "
        "Trace latency is collected separately and is not yet "
        "a trained GCN-GRU input feature."
    )


if __name__ == "__main__":
    main()
