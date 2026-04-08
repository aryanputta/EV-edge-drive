"""
Network simulator for 6G-like wireless conditions.

Simulates dynamic latency, bandwidth, packet loss, jitter, and blockage events
across four operating scenarios: normal, congestion, burst_loss, degradation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class NetworkScenario(str, Enum):
    NORMAL = "normal"
    CONGESTION = "congestion"
    BURST_LOSS = "burst_loss"
    DEGRADATION = "degradation"


@dataclass
class NetworkState:
    timestep: int
    latency_ms: float
    bandwidth_mbps: float
    packet_loss: float          # 0.0 – 1.0
    jitter_ms: float
    is_blocked: bool
    scenario: NetworkScenario

    def to_feature_vector(self) -> List[float]:
        """Returns a fixed-length numeric feature vector for the predictor."""
        return [
            self.latency_ms,
            self.bandwidth_mbps,
            self.packet_loss,
            self.jitter_ms,
            float(self.is_blocked),
        ]


class NetworkSimulator:
    """
    Stateful network simulator driven by an Ornstein-Uhlenbeck process for
    smooth latency/bandwidth drift plus scenario-specific shock events.
    """

    FEATURE_DIM = 5  # length of NetworkState.to_feature_vector()

    def __init__(self, cfg: dict, rng: Optional[random.Random] = None):
        self.cfg = cfg
        self.rng = rng or random.Random(cfg.get("seed", 42))

        self.lat_min = cfg["latency_min_ms"]
        self.lat_max = cfg["latency_max_ms"]
        self.bw_min = cfg["bandwidth_min_mbps"]
        self.bw_max = cfg["bandwidth_max_mbps"]
        self.loss_min = cfg["packet_loss_min"]
        self.loss_max = cfg["packet_loss_max"]
        self.jitter_std = cfg["jitter_std_ms"]
        self.blockage_prob = cfg["blockage_prob"]
        self.blockage_duration = cfg["blockage_duration_steps"]
        self.scenario = NetworkScenario(cfg.get("scenario", "normal"))

        # OU process state
        self._lat = (self.lat_min + self.lat_max) / 2
        self._bw = (self.bw_min + self.bw_max) / 2
        self._loss = (self.loss_min + self.loss_max) / 2

        # OU parameters
        self._ou_theta = 0.15
        self._ou_sigma_lat = 8.0
        self._ou_sigma_bw = 5.0
        self._ou_sigma_loss = 0.02

        # Blockage state
        self._blocked_remaining = 0
        self._step = 0

        # Overrides (set by FailureInjector)
        self._override_latency: Optional[float] = None
        self._override_loss: Optional[float] = None
        self._override_bw: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self) -> NetworkState:
        self._step += 1
        self._apply_scenario_shocks()
        self._update_ou()
        state = self._build_state()
        return state

    def apply_override(
        self,
        latency_ms: Optional[float] = None,
        packet_loss: Optional[float] = None,
        bandwidth_mbps: Optional[float] = None,
    ) -> None:
        self._override_latency = latency_ms
        self._override_loss = packet_loss
        self._override_bw = bandwidth_mbps

    def clear_override(self) -> None:
        self._override_latency = None
        self._override_loss = None
        self._override_bw = None

    def reset(self) -> None:
        self._lat = (self.lat_min + self.lat_max) / 2
        self._bw = (self.bw_min + self.bw_max) / 2
        self._loss = (self.loss_min + self.loss_max) / 2
        self._blocked_remaining = 0
        self._step = 0
        self.clear_override()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_ou(self) -> None:
        """Ornstein-Uhlenbeck update for smooth mean-reverting time series."""
        mid_lat = (self.lat_min + self.lat_max) / 2
        mid_bw = (self.bw_min + self.bw_max) / 2
        mid_loss = (self.loss_min + self.loss_max) / 2

        self._lat += self._ou_theta * (mid_lat - self._lat) + self._ou_sigma_lat * self.rng.gauss(0, 1)
        self._bw += self._ou_theta * (mid_bw - self._bw) + self._ou_sigma_bw * self.rng.gauss(0, 1)
        self._loss += self._ou_theta * (mid_loss - self._loss) + self._ou_sigma_loss * self.rng.gauss(0, 1)

        self._lat = max(self.lat_min, min(self.lat_max, self._lat))
        self._bw = max(self.bw_min, min(self.bw_max, self._bw))
        self._loss = max(self.loss_min, min(self.loss_max, self._loss))

    def _apply_scenario_shocks(self) -> None:
        if self.scenario == NetworkScenario.CONGESTION:
            # Every ~200 steps, spike latency for 30 steps
            phase = self._step % 200
            if phase < 30:
                self._lat = min(self.lat_max, self._lat + 40.0)
                self._bw = max(self.bw_min, self._bw * 0.4)

        elif self.scenario == NetworkScenario.BURST_LOSS:
            # Short bursts of high packet loss
            if self._step % 150 == 0:
                self._loss = min(self.loss_max, self._loss + 0.5)

        elif self.scenario == NetworkScenario.DEGRADATION:
            # Gradual linear degradation over the simulation
            frac = min(1.0, self._step / 5000.0)
            self._lat = self.lat_min + frac * (self.lat_max - self.lat_min)
            self._bw = self.bw_max - frac * (self.bw_max - self.bw_min)
            self._loss = self.loss_min + frac * (self.loss_max - self.loss_min)

    def _build_state(self) -> NetworkState:
        # Blockage logic
        if self._blocked_remaining > 0:
            self._blocked_remaining -= 1
            blocked = True
        elif self.rng.random() < self.blockage_prob:
            self._blocked_remaining = self.blockage_duration
            blocked = True
        else:
            blocked = False

        latency = self._override_latency if self._override_latency is not None else self._lat
        bw = self._override_bw if self._override_bw is not None else self._bw
        loss = self._override_loss if self._override_loss is not None else self._loss

        # Add jitter on top of base latency
        jitter = abs(self.rng.gauss(0, self.jitter_std))
        effective_latency = latency + jitter
        if blocked:
            effective_latency = self.lat_max
            loss = max(loss, 0.9)

        return NetworkState(
            timestep=self._step,
            latency_ms=max(0.0, effective_latency),
            bandwidth_mbps=max(0.1, bw),
            packet_loss=max(0.0, min(1.0, loss)),
            jitter_ms=jitter,
            is_blocked=blocked,
            scenario=self.scenario,
        )
