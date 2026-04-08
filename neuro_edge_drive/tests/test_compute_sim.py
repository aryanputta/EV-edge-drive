"""Unit tests for compute simulator."""

import pytest
from ..compute_sim.simulator import ComputeSimulator


BASE_CFG = {
    "seed": 42,
    "local_gpu_base_ms": 10.0,
    "edge_base_ms": 3.0,
    "queue_depth_max": 20,
    "load_spike_prob": 0.0,
    "load_spike_magnitude": 3.0,
}


def test_local_latency_increases_with_model_size():
    sim = ComputeSimulator(BASE_CFG)
    lat_small = sim.local_inference_latency(1.0)
    lat_large = sim.local_inference_latency(5.0)
    assert lat_large > lat_small


def test_edge_latency_includes_network():
    sim = ComputeSimulator(BASE_CFG)
    rtt = 30.0
    lat = sim.edge_inference_latency(1.0, rtt)
    assert lat >= rtt


def test_queue_depth_increases_latency():
    sim = ComputeSimulator(BASE_CFG)
    lat_empty = sim.local_inference_latency(1.0)
    for _ in range(15):
        sim.enqueue_task()
    sim.step()
    lat_loaded = sim.local_inference_latency(1.0)
    assert lat_loaded >= lat_empty


def test_load_override():
    sim = ComputeSimulator(BASE_CFG)
    sim.apply_load_override(1.0)
    state = sim.step()
    # Override drives utilization to 1.0 (saturated)
    assert state.local_utilization == pytest.approx(1.0)


def test_state_fields():
    sim = ComputeSimulator(BASE_CFG)
    state = sim.step()
    assert 0 <= state.local_utilization <= 1.0
    assert state.local_queue_depth >= 0
