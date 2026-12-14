# Predicting Cascading Failures in Cloud-Native Microservices using GCN-GRU

**Author:** Avinash Zirli

## 1. Project Overview

This research project studies abnormal behaviour in microservices using service dependency information and CPU/memory time series. A GCN learns relationships between services, and a GRU learns patterns over time.

## 2. Problem Statement

Microservices depend on each other, so a problem in one service may spread to others. This project investigates whether dependency and resource-usage patterns can help identify abnormal behaviour associated with such cascading failures.

## 3. Objectives

- Collect CPU and memory metrics from running microservices.
- Observe service communication through distributed traces.
- Build a GCN-GRU model that produces anomaly scores.
- Test the system with controlled fault injection.
- Show service status on a monitoring dashboard.

## 4. Technologies Used

- Python, PyTorch, Plotly/Dash
- Docker, Kubernetes, Minikube, Helm
- Prometheus, Jaeger, OpenTelemetry
- Chaos Mesh

## 5. System Architecture

```mermaid
flowchart TD
    A[Microservices on Kubernetes] --> B[Prometheus: CPU and memory]
    A --> C[Jaeger: traces and latency]
    C --> D[Service dependency graph]
    B --> E[GCN-GRU V2 model]
    D --> E
    E --> F[Anomaly score per service]
    F --> G[Compare with healthy P95 threshold]
    G --> H[Dashboard]
    C --> H
```

## 6. Model

- Model: GCN-GRU V2
- Services: 10 microservices
- Inputs: CPU and memory
- Sequence length: 10
- Anomaly score: forecasting error (MSE)
- Threshold: healthy-validation P95, set separately for each service

## 7. Experiments and Results

### CPU Stress on `productcatalogservice`

Healthy threshold: 0.08183

| Stage | Anomaly score (approx.) | Status |
|---|---|---|
| Baseline | 0.02732 | Normal |
| During stress | 0.26784, 0.30507 | Anomaly candidate |
| After recovery | 0.01857, 0.01632 | Normal |

### Network Delay on `currencyservice`

Delay stages: 0 ms, 100 ms, 300 ms, 0 ms. Latency was observed using Jaeger. The model does not use latency as an input.

## 8. Dashboard

- Service anomaly scores, thresholds and status
- CPU, memory and trace latency graphs
- Fault-injection experiment history
- Pod readiness and restart information

## 9. Project Structure

```
├── dashboard/             # Monitoring dashboard
├── research-data/
│   ├── model/             # Model code and weights
│   └── fault-injection/   # Experiment results
├── src/                   # Microservices source code
├── kubernetes-manifests/  # Deployment files
├── helm-chart/
├── LICENSE
└── README.md
```

## 10. Limitations

- Results are experimental and do not prove accurate prediction of cascading failures.
- Accuracy, precision, recall and F1-score are not reported.
- The model does not directly detect network delay.
- Experiments ran on a local Minikube cluster.
- Automatic recovery is not demonstrated.

## 11. Future Scope

- Include latency as a model input.
- Evaluate on more fault types and a multi-node cluster.

## 12. Conclusion

In the CPU stress experiment, the anomaly score rose above the service threshold during the fault and returned to normal after recovery. This is an initial result that needs further validation.

## Acknowledgement

The microservices application is based on Google's Online Boutique, licensed under Apache 2.0. See [LICENSE](LICENSE).
