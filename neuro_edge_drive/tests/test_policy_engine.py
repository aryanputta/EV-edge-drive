"""Unit tests for policy engine decision validity."""

import pytest
from ..policy_engine.policy import (
    PolicyEngine, Decision, ComputeLocation, TransportProtocol
)
from ..model_scaling.scaler import ModelScaler
from ..network_sim.simulator import NetworkState, NetworkScenario
from ..compute_sim.simulator import ComputeState
from ..task_model.task import Task, TaskClass
from ..ml_predictor.predictor import PredictionResult


def _make_net_state(latency=20.0, loss=0.01, blocked=False):
    return NetworkState(
        timestep=0,
        latency_ms=latency,
        bandwidth_mbps=50.0,
        packet_loss=loss,
        jitter_ms=2.0,
        is_blocked=blocked,
        scenario=NetworkScenario.NORMAL,
    )


def _make_comp_state(util=0.2, queue=2):
    return ComputeState(timestep=0, local_queue_depth=queue, local_utilization=util, edge_available=True)


def _make_task(task_class=TaskClass.CRITICAL, deadline=50.0):
    return Task(
        task_id="t1", task_class=task_class,
        compute_cost=1.0, data_size_mb=0.5,
        deadline_ms=deadline, priority=10, created_at=0,
    )


BASE_CFG = {
    "risk_threshold": 0.65,
    "fallback_to_local": True,
    "model_scaling": {
        "small": {"inference_multiplier": 1.0, "accuracy_proxy": 0.72, "data_size_factor": 0.5},
        "medium": {"inference_multiplier": 2.5, "accuracy_proxy": 0.86, "data_size_factor": 1.0},
        "large": {"inference_multiplier": 5.0, "accuracy_proxy": 0.94, "data_size_factor": 2.0},
    }
}

COMPUTE_CFG = {"local_gpu_base_ms": 10.0, "edge_base_ms": 3.0}


def _make_policy(policy_type="rule_ml"):
    scaler = ModelScaler(BASE_CFG)
    return PolicyEngine(BASE_CFG, scaler, policy_type=policy_type, compute_cfg=COMPUTE_CFG)


def test_decision_has_all_fields():
    policy = _make_policy()
    d = policy.decide(
        _make_task(), _make_net_state(), _make_comp_state(),
        PredictionResult(latency_ms=20.0, packet_loss=0.01)
    )
    assert isinstance(d.compute_location, ComputeLocation)
    assert isinstance(d.transport, TransportProtocol)
    assert d.model_profile is not None
    assert 0.0 <= d.risk_score <= 1.0


def test_critical_task_forced_local_under_high_risk():
    policy = _make_policy()
    # Blocked network → very high risk
    net = _make_net_state(latency=140.0, loss=0.9, blocked=True)
    pred = PredictionResult(latency_ms=140.0, packet_loss=0.9)
    d = policy.decide(_make_task(TaskClass.CRITICAL), net, _make_comp_state(), pred)
    assert d.compute_location == ComputeLocation.LOCAL
    assert d.fallback is True


def test_low_latency_allows_edge():
    policy = _make_policy()
    net = _make_net_state(latency=8.0, loss=0.005)
    pred = PredictionResult(latency_ms=8.0, packet_loss=0.005)
    # MEDIUM task with generous deadline should go to edge
    d = policy.decide(
        _make_task(TaskClass.MEDIUM, deadline=100.0),
        net, _make_comp_state(util=0.8, queue=15), pred
    )
    # With loaded local compute and fast edge, should prefer EDGE
    assert d.compute_location == ComputeLocation.EDGE


def test_heuristic_policy_uses_threshold():
    policy = _make_policy("heuristic")
    # latency=20ms < threshold=30ms → offload to EDGE
    net = _make_net_state(latency=20.0, loss=0.01)
    pred = PredictionResult(latency_ms=20.0, packet_loss=0.01)
    d = policy.decide(_make_task(TaskClass.MEDIUM, 100.0), net, _make_comp_state(), pred)
    assert d.compute_location == ComputeLocation.EDGE

    # latency=40ms > threshold=30ms → stay LOCAL
    net2 = _make_net_state(latency=40.0, loss=0.01)
    pred2 = PredictionResult(latency_ms=40.0, packet_loss=0.01)
    d2 = policy.decide(_make_task(TaskClass.MEDIUM, 100.0), net2, _make_comp_state(), pred2)
    assert d2.compute_location == ComputeLocation.LOCAL
