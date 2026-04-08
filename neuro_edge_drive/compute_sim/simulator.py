"""
Compute simulator for onboard EV and edge server resources.

Models:
- Local GPU latency scaled by model complexity
- Edge server latency (fast compute + network RTT)
- Priority queueing with depth-dependent delay
- Random load spikes (simulating burst traffic from other sensors)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class ComputeState:
    timestep: int
    local_queue_depth: int
    local_utilization: float        # 0.0 – 1.0
    edge_available: bool
    compute_load_override: Optional[float] = None   # set by FailureInjector

    def to_feature_vector(self):
        return [
            float(self.local_queue_depth),
            self.local_utilization,
            float(self.edge_available),
        ]


class ComputeSimulator:
    """
    Simulates local GPU and edge server compute with queueing dynamics.
    """

    FEATURE_DIM = 3

    def __init__(self, cfg: dict, rng: Optional[random.Random] = None):
        self.cfg = cfg
        self.rng = rng or random.Random(cfg.get("seed", 42))

        self.local_base_ms = cfg["local_gpu_base_ms"]
        self.edge_base_ms = cfg["edge_base_ms"]
        self.queue_max = cfg["queue_depth_max"]
        self.spike_prob = cfg["load_spike_prob"]
        self.spike_mag = cfg["load_spike_magnitude"]

        self._queue_depth = 0
        self._utilization = 0.0
        self._step = 0

        # Overrides
        self._load_override: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self) -> ComputeState:
        self._step += 1
        self._update_queue()
        return ComputeState(
            timestep=self._step,
            local_queue_depth=self._queue_depth,
            local_utilization=self._get_utilization(),
            edge_available=True,     # edge always reachable unless network blocked
        )

    def local_inference_latency(self, model_multiplier: float) -> float:
        """
        Return expected local inference latency in ms for a given model complexity.
        Queueing delay adds M/D/1-like overhead proportional to utilization.
        """
        util = self._get_utilization()
        queue_penalty = 0.0
        if util < 1.0:
            queue_penalty = (util / (1.0 - util + 1e-6)) * self.local_base_ms * 0.3
        else:
            queue_penalty = self.queue_max * self.local_base_ms  # saturated

        return self.local_base_ms * model_multiplier + queue_penalty

    def edge_inference_latency(self, model_multiplier: float, network_rtt_ms: float) -> float:
        """
        Edge compute is fast; cost = (edge_base * model_mult) + one-way network RTT.
        RTT here is the one-way latency from the network simulator (already measured).
        """
        return self.edge_base_ms * model_multiplier + network_rtt_ms

    def apply_load_override(self, load: float) -> None:
        self._load_override = max(0.0, min(1.0, load))

    def clear_override(self) -> None:
        self._load_override = None

    def enqueue_task(self) -> None:
        self._queue_depth = min(self.queue_max, self._queue_depth + 1)

    def dequeue_task(self) -> None:
        self._queue_depth = max(0, self._queue_depth - 1)

    def reset(self) -> None:
        self._queue_depth = 0
        self._utilization = 0.0
        self._step = 0
        self.clear_override()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _update_queue(self) -> None:
        # Natural queue drain
        drain = self.rng.randint(0, 2)
        self._queue_depth = max(0, self._queue_depth - drain)

        # Random load spike
        if self.rng.random() < self.spike_prob:
            spike = int(self.spike_mag * self.rng.uniform(1.0, 3.0))
            self._queue_depth = min(self.queue_max, self._queue_depth + spike)

        # Smooth utilization estimate (EWMA)
        raw = self._queue_depth / self.queue_max
        self._utilization = 0.8 * self._utilization + 0.2 * raw

    def _get_utilization(self) -> float:
        if self._load_override is not None:
            return self._load_override
        return self._utilization
