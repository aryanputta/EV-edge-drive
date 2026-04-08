"""
Failure injection and scenario management.

Reads failure_scenarios.yaml and injects overrides into the network and compute
simulators at configured trigger steps. Tracks recovery metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..network_sim.simulator import NetworkSimulator
from ..compute_sim.simulator import ComputeSimulator
from ..ml_predictor.predictor import NetworkPredictor
from ..task_model.task import TaskGenerator


@dataclass
class FailureScenario:
    name: str
    description: str
    trigger_step: int
    duration_steps: int
    latency_override_ms: Optional[float] = None
    packet_loss_override: Optional[float] = None
    bandwidth_override_mbps: Optional[float] = None
    compute_load_override: Optional[float] = None
    extra_task_rate: Optional[float] = None
    task_arrival_rate_override: Optional[float] = None
    predictor_noise_std: Optional[float] = None

    @property
    def end_step(self) -> int:
        return self.trigger_step + self.duration_steps


@dataclass
class FailureEvent:
    scenario_name: str
    step: int
    active: bool
    recovery_step: Optional[int] = None
    steps_to_recovery: Optional[int] = None


class FailureInjector:
    """
    Manages multiple failure scenarios. On each timestep, checks whether
    any scenario should be activated/deactivated and applies the corresponding
    overrides to the simulators.
    """

    def __init__(
        self,
        scenarios_cfg: Dict,
        net_sim: NetworkSimulator,
        comp_sim: ComputeSimulator,
        predictor: NetworkPredictor,
        task_generator: TaskGenerator,
        recovery_cfg: Dict = None,
    ):
        self.net_sim = net_sim
        self.comp_sim = comp_sim
        self.predictor = predictor
        self.task_gen = task_generator
        self.recovery_cfg = recovery_cfg or {}
        self._grace = recovery_cfg.get("grace_period_steps", 50) if recovery_cfg else 50
        self._recovery_threshold = recovery_cfg.get("recovery_threshold", 0.05) if recovery_cfg else 0.05

        self._scenarios: List[FailureScenario] = []
        self._active_scenarios: Dict[str, FailureScenario] = {}
        self._events: List[FailureEvent] = []
        self._miss_window: List[bool] = []  # rolling window for recovery detection
        self._default_arrival_rate = task_generator.arrival_rate

        self._load_scenarios(scenarios_cfg)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self, timestep: int) -> List[str]:
        """
        Apply/remove failure overrides for the current timestep.

        Returns list of scenario names currently active.
        """
        newly_active = []
        newly_inactive = []

        for sc in self._scenarios:
            if sc.trigger_step == timestep:
                self._activate(sc)
                newly_active.append(sc.name)
            elif sc.end_step == timestep and sc.name in self._active_scenarios:
                self._deactivate(sc)
                newly_inactive.append(sc.name)

        return list(self._active_scenarios.keys())

    def record_miss(self, deadline_met: bool) -> None:
        """Feed deadline outcome for recovery tracking."""
        self._miss_window.append(not deadline_met)
        if len(self._miss_window) > 100:
            self._miss_window.pop(0)

    def is_recovered(self) -> bool:
        if len(self._miss_window) < self._grace:
            return False
        recent_miss_rate = sum(self._miss_window[-self._grace:]) / self._grace
        return recent_miss_rate <= self._recovery_threshold

    def active_scenario_names(self) -> List[str]:
        return list(self._active_scenarios.keys())

    def get_events(self) -> List[FailureEvent]:
        return list(self._events)

    def is_failure_step(self, timestep: int) -> bool:
        return bool(self._active_scenarios)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _activate(self, sc: FailureScenario) -> None:
        self._active_scenarios[sc.name] = sc
        self._events.append(FailureEvent(scenario_name=sc.name, step=sc.trigger_step, active=True))

        self.net_sim.apply_override(
            latency_ms=sc.latency_override_ms,
            packet_loss=sc.packet_loss_override,
            bandwidth_mbps=sc.bandwidth_override_mbps,
        )
        if sc.compute_load_override is not None:
            self.comp_sim.apply_load_override(sc.compute_load_override)
        if sc.predictor_noise_std is not None:
            self.predictor.set_noise(sc.predictor_noise_std)
        if sc.task_arrival_rate_override is not None:
            self.task_gen.arrival_rate = sc.task_arrival_rate_override
        if sc.extra_task_rate is not None:
            self.task_gen.arrival_rate = min(1.0, self._default_arrival_rate * sc.extra_task_rate)

    def _deactivate(self, sc: FailureScenario) -> None:
        if sc.name not in self._active_scenarios:
            return
        del self._active_scenarios[sc.name]

        # Only clear overrides if no remaining scenario covers them
        if not self._active_scenarios:
            self.net_sim.clear_override()
            self.comp_sim.clear_override()
            self.predictor.clear_noise()
            self.task_gen.arrival_rate = self._default_arrival_rate

        self._events.append(FailureEvent(scenario_name=sc.name, step=sc.end_step, active=False))

    def _load_scenarios(self, cfg: Dict) -> None:
        for name, sc_cfg in cfg.get("scenarios", {}).items():
            self._scenarios.append(FailureScenario(
                name=name,
                description=sc_cfg.get("description", ""),
                trigger_step=sc_cfg["trigger_step"],
                duration_steps=sc_cfg["duration_steps"],
                latency_override_ms=sc_cfg.get("latency_override_ms"),
                packet_loss_override=sc_cfg.get("packet_loss_override"),
                bandwidth_override_mbps=sc_cfg.get("bandwidth_override_mbps"),
                compute_load_override=sc_cfg.get("compute_load_override"),
                extra_task_rate=sc_cfg.get("extra_task_rate"),
                task_arrival_rate_override=sc_cfg.get("task_arrival_rate_override"),
                predictor_noise_std=sc_cfg.get("predictor_noise_std"),
            ))
        # Sort by trigger step
        self._scenarios.sort(key=lambda s: s.trigger_step)
