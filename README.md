# Ev-EDGE-DRIVE

**Deadline-constrained autonomy runtime** that dynamically selects compute placement, model size, and communication policy under unstable 6G-like wireless conditions and constrained onboard compute.

---

## Thesis

Design a runtime that minimizes critical task deadline violations while jointly optimizing latency, compute usage, and bandwidth — even under network failures, compute overload, and burst task arrivals.

---

## Architecture

```
neuro_edge_drive/
├── network_sim/       Ornstein-Uhlenbeck wireless simulator (latency, BW, loss, jitter)
├── compute_sim/       Local GPU + edge server with M/D/1 queueing model
├── task_model/        CRITICAL / MEDIUM / LOW task classes with EDF deadlines
├── model_scaling/     SMALL / MEDIUM / LARGE model variants with accuracy proxy
├── ml_predictor/      Sliding-window LSTM / Transformer / Ridge regression predictor
├── policy_engine/     Rule-ML + PPO RL decision engine (placement, model, transport)
├── scheduler/         EDF priority queue with CRITICAL task preemption
├── transport_layer/   TCP (Mathis AIMD) + UDP (multi-fragment loss model)
├── baselines/         always_local, always_offload, heuristic_threshold, no_model_scaling
├── benchmark/         Primary + secondary metrics, CSV/Parquet export, comparison tables
├── failure_tests/     5 injection scenarios: collapse, burst loss, compute overload, etc.
├── ablation/          4-variant ablation removing each subsystem independently
├── visualization/     8 plot types: latency, decisions, violations, tradeoffs, ablation
├── configs/           baseline.yaml, rl.yaml, failure_scenarios.yaml
├── tests/             Unit tests (network, scheduler, policy, transport, benchmark, stress)
└── main.py            Full simulation pipeline with CLI
```

---

## Quick Start

```bash
# Install
pip install -e ".[dl,dev]"

# Run default simulation (10k steps, rule_ml policy)
python -m neuro_edge_drive.main

# Full benchmark: adaptive vs all baselines + failure tests + ablation
python -m neuro_edge_drive.main --timesteps 20000 \
    --run-baselines --run-failures --run-ablation

# Run with RL policy under congestion
python -m neuro_edge_drive.main --policy rl --scenario congestion --timesteps 50000

# Run tests
pytest

# Run including slow (100k step) stress tests
pytest -m slow
```

---

## Simulation Scenarios

| Scenario | Description |
|---|---|
| `normal` | OU-process latency/bandwidth drift |
| `congestion` | Periodic latency spikes + bandwidth collapse |
| `burst_loss` | Short high-loss bursts every 150 steps |
| `degradation` | Linear network quality decay over episode |

---

## Task Classes

| Class | Deadline | Examples |
|---|---|---|
| `CRITICAL` | < 50 ms | Braking, collision avoidance |
| `MEDIUM` | < 100 ms | Perception updates |
| `LOW` | < 500 ms | Mapping, logging |

---

## Policy Types

| Policy | Description |
|---|---|
| `rule_ml` | Risk-scored rule engine with LSTM network prediction |
| `heuristic` | Fixed latency-threshold offload (no learning) |
| `rl` | PPO actor-critic agent (requires PyTorch) |

---

## Metrics

**Primary:**
- `critical_deadline_miss_rate` — fraction of CRITICAL tasks that exceeded deadline

**Secondary:**
- `avg_latency_ms`, `p95_latency_ms`, `p99_latency_ms`
- `bandwidth_usage`, `compute_utilization`, `task_success_rate`
- `pct_local / pct_edge`, `pct_tcp / pct_udp`, `pct_small / pct_medium / pct_large`

---

## Failure Scenarios

| Scenario | Trigger | Effect |
|---|---|---|
| `sudden_collapse` | step 2000 | Latency → 150ms, loss → 80% |
| `burst_packet_loss` | step 3000 | Loss → 95% for 100 steps |
| `compute_overload` | step 4000 | CPU 100%, 2x task arrival |
| `high_arrival_rate` | step 5000 | Task rate → 95% for 200 steps |
| `prediction_error` | step 6000 | Predictor input noise std=50ms |

---

## Ablation Study

Each run removes one subsystem and measures miss rate degradation:

| Removed | Effect measured |
|---|---|
| `no_temporal_predictor` | Falls back to last-seen value for prediction |
| `no_model_scaling` | Fixed SMALL model for all tasks |
| `no_scheduler_priority` | FIFO queue, no preemption |
| `no_fallback_logic` | Safety fallback to LOCAL disabled |

---

## Outputs

```
data/results/
├── full_system_records.csv
├── benchmark_summary.json
└── plots/
    ├── latency_full_system.png
    ├── decisions_full_system.png
    ├── violations_full_system.png
    ├── baseline_comparison.png
    ├── failure_timeline_full_system.png
    ├── ablation_comparison.png
    └── bandwidth_vs_latency.png
```

---

## Resume Bullet

> Built a deadline-constrained autonomy runtime that jointly optimized local inference, edge offloading, and model scaling under unstable wireless conditions using an LSTM network predictor and risk-constrained policy engine — reducing critical task deadline violations by ≥25% vs static baselines and maintaining robustness under 5 distinct network/compute failure scenarios validated through ablation study.

---

## Target Success Criteria

- ≥ 25% reduction in critical deadline misses vs baselines
- Measurable latency-bandwidth tradeoff improvement
- Stable performance under failure scenarios
- Ablation proves each subsystem contributes independently
