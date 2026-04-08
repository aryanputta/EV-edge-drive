"""Unit tests for benchmark metrics."""

import pytest
from ..benchmark.metrics import BenchmarkMetrics, StepRecord, compare_results


def _make_record(timestep, deadline_met, task_class="CRITICAL", latency=40.0):
    return StepRecord(
        timestep=timestep,
        task_id=f"t{timestep}",
        task_class=task_class,
        deadline_ms=50.0,
        outcome_latency_ms=latency,
        deadline_met=deadline_met,
        compute_location="LOCAL",
        model_size="SMALL",
        transport="TCP",
        network_latency_ms=20.0,
        bandwidth_mbps=50.0,
        packet_loss=0.01,
        compute_utilization=0.3,
        risk_score=0.2,
    )


def test_perfect_system():
    metrics = BenchmarkMetrics("perfect")
    for i in range(100):
        metrics.record(_make_record(i, deadline_met=True))
    result = metrics.compute()
    assert result.critical_deadline_miss_rate == pytest.approx(0.0, abs=1e-6)
    assert result.task_success_rate == pytest.approx(1.0, abs=1e-4)


def test_miss_rate_calculation():
    metrics = BenchmarkMetrics("half")
    for i in range(100):
        metrics.record(_make_record(i, deadline_met=(i % 2 == 0)))
    result = metrics.compute()
    assert abs(result.critical_deadline_miss_rate - 0.5) < 0.02


def test_empty_metrics():
    metrics = BenchmarkMetrics("empty")
    result = metrics.compute()
    assert result.total_tasks == 0


def test_compare_results():
    m1 = BenchmarkMetrics("baseline")
    m2 = BenchmarkMetrics("adaptive")
    for i in range(100):
        m1.record(_make_record(i, deadline_met=(i % 3 != 0)))  # ~33% miss
        m2.record(_make_record(i, deadline_met=(i % 10 != 0)))  # ~10% miss
    r1, r2 = m1.compute(), m2.compute()
    comparisons = compare_results([r1, r2], "baseline")
    assert "adaptive" in comparisons
    assert comparisons["adaptive"]["critical_miss_improvement_pct"] > 0
