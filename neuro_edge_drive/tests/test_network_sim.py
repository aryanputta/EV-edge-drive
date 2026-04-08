"""Unit tests for network_sim."""

import pytest
from ..network_sim.simulator import NetworkSimulator, NetworkState, NetworkScenario


BASE_CFG = {
    "seed": 0,
    "latency_min_ms": 5.0,
    "latency_max_ms": 150.0,
    "bandwidth_min_mbps": 1.0,
    "bandwidth_max_mbps": 100.0,
    "packet_loss_min": 0.0,
    "packet_loss_max": 0.15,
    "jitter_std_ms": 5.0,
    "blockage_prob": 0.0,   # deterministic test
    "blockage_duration_steps": 20,
    "scenario": "normal",
}


def test_state_within_bounds():
    sim = NetworkSimulator(BASE_CFG)
    for _ in range(500):
        state = sim.step()
        assert BASE_CFG["latency_min_ms"] - 20 <= state.latency_ms <= BASE_CFG["latency_max_ms"] + 20
        assert 0.0 <= state.packet_loss <= 1.0
        assert state.bandwidth_mbps > 0


def test_feature_vector_length():
    sim = NetworkSimulator(BASE_CFG)
    state = sim.step()
    assert len(state.to_feature_vector()) == NetworkSimulator.FEATURE_DIM


def test_override_applies():
    sim = NetworkSimulator(BASE_CFG)
    sim.apply_override(latency_ms=120.0, packet_loss=0.8)
    state = sim.step()
    assert state.latency_ms >= 120.0
    assert state.packet_loss >= 0.8
    sim.clear_override()


def test_blockage_forces_max_latency():
    cfg = {**BASE_CFG, "blockage_prob": 1.0, "blockage_duration_steps": 5}
    sim = NetworkSimulator(cfg)
    state = sim.step()
    assert state.is_blocked
    assert state.latency_ms >= BASE_CFG["latency_max_ms"] * 0.9


def test_reproducibility():
    sim1 = NetworkSimulator(BASE_CFG)
    sim2 = NetworkSimulator(BASE_CFG)
    for _ in range(100):
        s1, s2 = sim1.step(), sim2.step()
        assert abs(s1.latency_ms - s2.latency_ms) < 1e-6


def test_congestion_scenario():
    cfg = {**BASE_CFG, "scenario": "congestion"}
    sim = NetworkSimulator(cfg)
    latencies = [sim.step().latency_ms for _ in range(30)]
    # Congestion should produce spikes above normal range
    assert max(latencies) > BASE_CFG["latency_min_ms"] * 3
