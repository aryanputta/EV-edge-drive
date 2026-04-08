"""
Baseline policies for comparison against the adaptive policy engine.

Four baselines:
  AlwaysLocal        — always run inference on-device, always MEDIUM model
  AlwaysOffload      — always send to edge, always MEDIUM model
  HeuristicThreshold — offload if measured latency < threshold (no prediction)
  NoModelScaling     — adaptive placement but fixed SMALL model (no scaling)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..policy_engine.policy import (
    ComputeLocation,
    Decision,
    TransportProtocol,
)
from ..model_scaling.scaler import ModelScaler, ModelSize
from ..network_sim.simulator import NetworkState
from ..compute_sim.simulator import ComputeState
from ..task_model.task import Task, TaskClass
from ..ml_predictor.predictor import PredictionResult


@runtime_checkable
class BaselinePolicy(Protocol):
    name: str

    def decide(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision: ...


class AlwaysLocal:
    """Never offload. Use MEDIUM model regardless of conditions."""
    name = "always_local"

    def __init__(self, cfg: dict):
        self.scaler = ModelScaler(cfg)

    def decide(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        return Decision(
            compute_location=ComputeLocation.LOCAL,
            model_profile=self.scaler.get_profile(ModelSize.MEDIUM),
            transport=TransportProtocol.TCP,
            risk_score=0.0,
            fallback=False,
        )


class AlwaysOffload:
    """Always send to edge. Use LARGE model (edge has more compute)."""
    name = "always_offload"

    def __init__(self, cfg: dict):
        self.scaler = ModelScaler(cfg)

    def decide(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        return Decision(
            compute_location=ComputeLocation.EDGE,
            model_profile=self.scaler.get_profile(ModelSize.LARGE),
            transport=TransportProtocol.TCP,
            risk_score=0.0,
            fallback=False,
        )


class HeuristicThreshold:
    """
    Offload if the *measured* (not predicted) network latency is below a fixed
    threshold. Uses MEDIUM model always. Represents a common production heuristic.
    """
    name = "heuristic_threshold"

    def __init__(self, cfg: dict, latency_threshold_ms: float = 30.0):
        self.scaler = ModelScaler(cfg)
        self.threshold = latency_threshold_ms

    def decide(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        # Uses actual measured latency (oracle-like but no learning)
        if net_state.latency_ms < self.threshold and not net_state.is_blocked:
            location = ComputeLocation.EDGE
        else:
            location = ComputeLocation.LOCAL

        return Decision(
            compute_location=location,
            model_profile=self.scaler.get_profile(ModelSize.MEDIUM),
            transport=TransportProtocol.TCP,
            risk_score=0.0,
            fallback=False,
        )


class NoModelScaling:
    """
    Adaptive placement (same as rule_ml) but always uses SMALL model.
    Isolates the contribution of model scaling to deadline miss rates.
    """
    name = "no_model_scaling"

    def __init__(self, cfg: dict, compute_cfg: dict = None):
        self.scaler = ModelScaler(cfg, enabled=False)
        self.compute_cfg = compute_cfg or {}
        self._risk_threshold = cfg.get("policy", {}).get("risk_threshold", 0.65)

    def decide(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        # Replicate placement logic from rule_ml but lock model to SMALL
        risk = self._risk(task, net_state, comp_state, prediction)
        if task.task_class == TaskClass.CRITICAL and risk > self._risk_threshold:
            location = ComputeLocation.LOCAL
        elif net_state.is_blocked:
            location = ComputeLocation.LOCAL
        else:
            edge_t = self.compute_cfg.get("edge_base_ms", 3.0) + prediction.latency_ms
            local_t = self.compute_cfg.get("local_gpu_base_ms", 10.0) * task.compute_cost
            location = ComputeLocation.EDGE if edge_t < local_t else ComputeLocation.LOCAL

        return Decision(
            compute_location=location,
            model_profile=self.scaler.get_profile(ModelSize.SMALL),
            transport=TransportProtocol.TCP,
            risk_score=risk,
            fallback=False,
        )

    def _risk(self, task, net_state, comp_state, pred) -> float:
        lat_ratio = pred.latency_ms / (task.deadline_ms + 1e-6)
        loss_f = pred.packet_loss * 2.0
        util_f = comp_state.local_utilization
        blocked_f = 1.0 if net_state.is_blocked else 0.0
        return min(1.0, 0.35 * lat_ratio + 0.25 * loss_f + 0.15 * util_f + 0.15 * blocked_f)
