"""
Benchmark metrics collection and reporting.

Tracks per-timestep events and computes aggregate statistics for:
  PRIMARY:   critical_deadline_miss_rate
  SECONDARY: avg_latency, bandwidth_usage, compute_utilization,
             task_success_rate, p95_latency, p99_latency
"""

from __future__ import annotations

import os
import json
import statistics
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np


@dataclass
class StepRecord:
    timestep: int
    task_id: str
    task_class: str
    deadline_ms: float
    outcome_latency_ms: float
    deadline_met: bool
    compute_location: str
    model_size: str
    transport: str
    network_latency_ms: float
    bandwidth_mbps: float
    packet_loss: float
    compute_utilization: float
    risk_score: float
    is_failure_step: bool = False


@dataclass
class BenchmarkResult:
    policy_name: str
    total_tasks: int
    critical_tasks: int
    critical_deadline_misses: int
    critical_deadline_miss_rate: float
    overall_deadline_miss_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_bandwidth_mbps: float
    avg_compute_utilization: float
    task_success_rate: float
    pct_local: float
    pct_edge: float
    pct_tcp: float
    pct_udp: float
    pct_small: float
    pct_medium: float
    pct_large: float
    extra: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    def summary_str(self) -> str:
        return (
            f"[{self.policy_name}]\n"
            f"  Critical deadline miss rate : {self.critical_deadline_miss_rate:.3f} "
            f"({self.critical_deadline_misses}/{self.critical_tasks})\n"
            f"  Overall deadline miss rate  : {self.overall_deadline_miss_rate:.3f}\n"
            f"  Avg latency                 : {self.avg_latency_ms:.1f} ms\n"
            f"  p95 / p99 latency           : {self.p95_latency_ms:.1f} / {self.p99_latency_ms:.1f} ms\n"
            f"  Task success rate           : {self.task_success_rate:.3f}\n"
            f"  Avg bandwidth used          : {self.avg_bandwidth_mbps:.2f} Mbps\n"
            f"  Compute utilization         : {self.avg_compute_utilization:.3f}\n"
            f"  Placement  — local {self.pct_local:.1%} / edge {self.pct_edge:.1%}\n"
            f"  Transport  — TCP  {self.pct_tcp:.1%} / UDP {self.pct_udp:.1%}\n"
            f"  Model      — S {self.pct_small:.1%} / M {self.pct_medium:.1%} / L {self.pct_large:.1%}\n"
        )


class BenchmarkMetrics:
    """
    Accumulates step-level records and computes final BenchmarkResult.
    """

    def __init__(self, policy_name: str):
        self.policy_name = policy_name
        self._records: List[StepRecord] = []

    def record(self, rec: StepRecord) -> None:
        self._records.append(rec)

    def compute(self) -> BenchmarkResult:
        if not self._records:
            return self._empty_result()

        latencies = [r.outcome_latency_ms for r in self._records]
        critical = [r for r in self._records if r.task_class == "CRITICAL"]
        missed_critical = [r for r in critical if not r.deadline_met]
        missed_all = [r for r in self._records if not r.deadline_met]

        lat_arr = np.array(latencies)

        locs = [r.compute_location for r in self._records]
        transports = [r.transport for r in self._records]
        models = [r.model_size for r in self._records]

        n = len(self._records)

        return BenchmarkResult(
            policy_name=self.policy_name,
            total_tasks=n,
            critical_tasks=len(critical),
            critical_deadline_misses=len(missed_critical),
            critical_deadline_miss_rate=len(missed_critical) / (len(critical) + 1e-9),
            overall_deadline_miss_rate=len(missed_all) / (n + 1e-9),
            avg_latency_ms=float(np.mean(lat_arr)),
            p50_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_latency_ms=float(np.percentile(lat_arr, 95)),
            p99_latency_ms=float(np.percentile(lat_arr, 99)),
            avg_bandwidth_mbps=float(np.mean([r.bandwidth_mbps for r in self._records])),
            avg_compute_utilization=float(np.mean([r.compute_utilization for r in self._records])),
            task_success_rate=1.0 - len(missed_all) / (n + 1e-9),
            pct_local=locs.count("LOCAL") / (n + 1e-9),
            pct_edge=locs.count("EDGE") / (n + 1e-9),
            pct_tcp=transports.count("TCP") / (n + 1e-9),
            pct_udp=transports.count("UDP") / (n + 1e-9),
            pct_small=models.count("SMALL") / (n + 1e-9),
            pct_medium=models.count("MEDIUM") / (n + 1e-9),
            pct_large=models.count("LARGE") / (n + 1e-9),
        )

    def get_records(self) -> List[StepRecord]:
        return list(self._records)

    def to_dataframe(self):
        """Convert to pandas DataFrame if available."""
        try:
            import pandas as pd
            return pd.DataFrame([asdict(r) for r in self._records])
        except ImportError:
            return None

    def save(self, output_dir: str, fmt: str = "csv") -> None:
        os.makedirs(output_dir, exist_ok=True)
        fname = os.path.join(output_dir, f"{self.policy_name}_records.{fmt}")
        df = self.to_dataframe()
        if df is not None:
            if fmt == "parquet":
                df.to_parquet(fname, index=False)
            else:
                df.to_csv(fname, index=False)
        else:
            # Fallback: JSON
            fname = os.path.join(output_dir, f"{self.policy_name}_records.json")
            with open(fname, "w") as f:
                json.dump([asdict(r) for r in self._records], f)

    def _empty_result(self) -> BenchmarkResult:
        return BenchmarkResult(
            policy_name=self.policy_name,
            total_tasks=0, critical_tasks=0, critical_deadline_misses=0,
            critical_deadline_miss_rate=0.0, overall_deadline_miss_rate=0.0,
            avg_latency_ms=0.0, p50_latency_ms=0.0, p95_latency_ms=0.0,
            p99_latency_ms=0.0, avg_bandwidth_mbps=0.0,
            avg_compute_utilization=0.0, task_success_rate=1.0,
            pct_local=0.0, pct_edge=0.0, pct_tcp=0.0, pct_udp=0.0,
            pct_small=0.0, pct_medium=0.0, pct_large=0.0,
        )


def compare_results(results: List[BenchmarkResult], reference_name: str) -> Dict:
    """
    Compute percentage improvement of each policy vs a reference baseline.
    """
    ref = next((r for r in results if r.policy_name == reference_name), None)
    if ref is None:
        return {}

    comparisons = {}
    for r in results:
        if r.policy_name == reference_name:
            continue
        miss_improvement = (
            (ref.critical_deadline_miss_rate - r.critical_deadline_miss_rate)
            / (ref.critical_deadline_miss_rate + 1e-9)
            * 100
        )
        lat_improvement = (
            (ref.avg_latency_ms - r.avg_latency_ms)
            / (ref.avg_latency_ms + 1e-9)
            * 100
        )
        comparisons[r.policy_name] = {
            "critical_miss_improvement_pct": miss_improvement,
            "latency_improvement_pct": lat_improvement,
            "absolute_miss_rate": r.critical_deadline_miss_rate,
            "absolute_avg_latency_ms": r.avg_latency_ms,
        }
    return comparisons
