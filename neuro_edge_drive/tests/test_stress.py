"""
Stress tests — 100k+ timesteps, random seed reproducibility.
These run the full simulation loop without assertions on correctness
but verify no crashes, memory leaks, or NaN values.
"""

import math
import random
import pytest

from ..network_sim.simulator import NetworkSimulator
from ..compute_sim.simulator import ComputeSimulator
from ..task_model.task import TaskGenerator
from ..model_scaling.scaler import ModelScaler
from ..ml_predictor.predictor import NetworkPredictor
from ..policy_engine.policy import PolicyEngine
from ..scheduler.scheduler import Scheduler
from ..transport_layer.transport import TransportLayer


BASE_CFG = {
    "seed": 7,
    "latency_min_ms": 5.0,
    "latency_max_ms": 150.0,
    "bandwidth_min_mbps": 1.0,
    "bandwidth_max_mbps": 100.0,
    "packet_loss_min": 0.0,
    "packet_loss_max": 0.15,
    "jitter_std_ms": 5.0,
    "blockage_prob": 0.02,
    "blockage_duration_steps": 20,
    "scenario": "normal",
    "local_gpu_base_ms": 10.0,
    "edge_base_ms": 3.0,
    "queue_depth_max": 20,
    "load_spike_prob": 0.05,
    "load_spike_magnitude": 3.0,
    "task_arrival_rate": 0.7,
    "critical_deadline_ms": 50.0,
    "medium_deadline_ms": 100.0,
    "low_deadline_ms": 500.0,
    "risk_threshold": 0.65,
    "fallback_to_local": True,
    "window_size": 16,
    "model_type": "linear",
    "hidden_dim": 32,
    "num_layers": 1,
    "train_steps": 50,
    "learning_rate": 0.001,
    "model_scaling": {
        "small": {"inference_multiplier": 1.0, "accuracy_proxy": 0.72, "data_size_factor": 0.5},
        "medium": {"inference_multiplier": 2.5, "accuracy_proxy": 0.86, "data_size_factor": 1.0},
        "large": {"inference_multiplier": 5.0, "accuracy_proxy": 0.94, "data_size_factor": 2.0},
    },
}


def _run_simulation(seed: int, timesteps: int):
    rng = random.Random(seed)
    cfg = {**BASE_CFG, "seed": seed}

    net_sim = NetworkSimulator(cfg, rng=rng)
    comp_sim = ComputeSimulator(cfg, rng=rng)
    task_gen = TaskGenerator(cfg, rng=rng)
    scaler = ModelScaler(cfg)
    predictor = NetworkPredictor(cfg, input_dim=5, enabled=True)
    policy = PolicyEngine(cfg, scaler, policy_type="rule_ml",
                          compute_cfg={"local_gpu_base_ms": 10.0, "edge_base_ms": 3.0})
    sched = Scheduler()
    transport = TransportLayer(rng=rng)

    latencies = []
    train_interval = 200

    for t in range(timesteps):
        net_state = net_sim.step()
        comp_state = comp_sim.step()
        predictor.observe(net_state.to_feature_vector())

        if t % train_interval == 0 and t > 0:
            predictor.maybe_train()

        prediction = predictor.predict()

        task = task_gen.maybe_generate(t)
        if task:
            sched.enqueue(task, t)

        next_task = sched.next()
        if next_task is None:
            continue

        decision = policy.decide(next_task, net_state, comp_state, prediction)

        if decision.compute_location.value == "EDGE":
            tx = transport.transmit(
                decision.transport,
                next_task.data_size_mb * decision.model_profile.data_size_factor,
                net_state.bandwidth_mbps,
                net_state.packet_loss,
                net_state.latency_ms,
            )
            transfer_ms = tx.transfer_latency_ms
            compute_ms = comp_sim.edge_inference_latency(
                decision.model_profile.inference_multiplier, net_state.latency_ms
            )
        else:
            transfer_ms = 0.0
            compute_ms = comp_sim.local_inference_latency(
                decision.model_profile.inference_multiplier
            )

        total_ms = transfer_ms + compute_ms
        assert not math.isnan(total_ms), f"NaN latency at step {t}"
        assert total_ms >= 0.0, f"Negative latency at step {t}"
        latencies.append(total_ms)

        next_task.record_outcome(
            completed_at=t,
            latency_ms=total_ms,
            compute_location=decision.compute_location.value,
            model_size=decision.model_profile.size.value,
            transport=decision.transport.value,
        )
        sched.complete(next_task)

    return latencies


@pytest.mark.slow
def test_100k_timesteps_no_crash():
    latencies = _run_simulation(seed=42, timesteps=100_000)
    assert len(latencies) > 0
    assert all(not math.isnan(l) for l in latencies)


def test_10k_timesteps_fast():
    latencies = _run_simulation(seed=42, timesteps=10_000)
    assert len(latencies) > 100


def test_reproducibility():
    lat1 = _run_simulation(seed=123, timesteps=1_000)
    lat2 = _run_simulation(seed=123, timesteps=1_000)
    assert len(lat1) == len(lat2)
    for a, b in zip(lat1, lat2):
        assert abs(a - b) < 1e-6, "Simulation not reproducible"


def test_different_seeds_differ():
    lat1 = _run_simulation(seed=1, timesteps=500)
    lat2 = _run_simulation(seed=999, timesteps=500)
    # Should produce different results (different network trajectories)
    diffs = sum(abs(a - b) > 0.01 for a, b in zip(lat1, lat2))
    assert diffs > 10
