"""
Task model for autonomous EV workloads.

Defines task classes (CRITICAL / MEDIUM / LOW) with deadlines, compute costs,
data sizes, and priorities. TaskGenerator produces a stream of tasks with
configurable arrival probabilities.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class TaskClass(str, Enum):
    CRITICAL = "CRITICAL"   # braking, collision avoidance  — deadline < 50 ms
    MEDIUM = "MEDIUM"       # perception updates            — deadline < 100 ms
    LOW = "LOW"             # mapping, logging              — soft deadline


# Static profiles per task class (values scaled to match config defaults)
_TASK_PROFILES: Dict[TaskClass, Dict] = {
    TaskClass.CRITICAL: {
        "compute_cost": 1.0,      # relative cost (maps to model_multiplier baseline)
        "data_size_mb": 0.5,
        "priority": 10,
        "deadline_key": "critical_deadline_ms",
        "arrival_prob": 0.20,     # 20% of all tasks
    },
    TaskClass.MEDIUM: {
        "compute_cost": 2.0,
        "data_size_mb": 2.0,
        "priority": 3,
        "deadline_key": "medium_deadline_ms",
        "arrival_prob": 0.50,
    },
    TaskClass.LOW: {
        "compute_cost": 3.0,
        "data_size_mb": 5.0,
        "priority": 1,
        "deadline_key": "low_deadline_ms",
        "arrival_prob": 0.30,
    },
}


@dataclass
class Task:
    task_id: str
    task_class: TaskClass
    compute_cost: float       # relative model complexity demand
    data_size_mb: float       # payload size (affects bandwidth cost)
    deadline_ms: float        # hard (CRITICAL/MEDIUM) or soft (LOW) deadline
    priority: int             # higher = more urgent
    created_at: int           # simulation timestep when task was created
    completed_at: Optional[int] = None
    outcome_latency_ms: Optional[float] = None
    deadline_met: Optional[bool] = None
    compute_location: Optional[str] = None
    model_size_used: Optional[str] = None
    transport_used: Optional[str] = None

    @property
    def is_critical(self) -> bool:
        return self.task_class == TaskClass.CRITICAL

    def record_outcome(
        self,
        completed_at: int,
        latency_ms: float,
        compute_location: str,
        model_size: str,
        transport: str,
    ) -> None:
        self.completed_at = completed_at
        self.outcome_latency_ms = latency_ms
        self.deadline_met = latency_ms <= self.deadline_ms
        self.compute_location = compute_location
        self.model_size_used = model_size
        self.transport_used = transport

    def to_log_row(self) -> Dict:
        return {
            "task_id": self.task_id,
            "task_class": self.task_class.value,
            "deadline_ms": self.deadline_ms,
            "priority": self.priority,
            "data_size_mb": self.data_size_mb,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "outcome_latency_ms": self.outcome_latency_ms,
            "deadline_met": self.deadline_met,
            "compute_location": self.compute_location,
            "model_size_used": self.model_size_used,
            "transport_used": self.transport_used,
        }


class TaskGenerator:
    """
    Generates tasks at each timestep according to a configurable arrival rate
    and class distribution.
    """

    def __init__(self, cfg: dict, rng: Optional[random.Random] = None):
        self.cfg = cfg
        self.rng = rng or random.Random(cfg.get("seed", 42))
        self.arrival_rate = cfg.get("task_arrival_rate", 0.7)
        self._deadlines = {
            "critical_deadline_ms": cfg.get("critical_deadline_ms", 50.0),
            "medium_deadline_ms": cfg.get("medium_deadline_ms", 100.0),
            "low_deadline_ms": cfg.get("low_deadline_ms", 500.0),
        }
        # Normalised class probabilities
        probs = {tc: _TASK_PROFILES[tc]["arrival_prob"] for tc in TaskClass}
        total = sum(probs.values())
        self._class_probs = {tc: p / total for tc, p in probs.items()}
        self._classes = list(self._class_probs.keys())
        self._weights = [self._class_probs[tc] for tc in self._classes]

    def maybe_generate(self, timestep: int) -> Optional[Task]:
        """Returns a Task with probability arrival_rate, else None."""
        if self.rng.random() > self.arrival_rate:
            return None
        return self._generate(timestep)

    def generate_burst(self, timestep: int, count: int) -> List[Task]:
        return [self._generate(timestep) for _ in range(count)]

    def _generate(self, timestep: int) -> Task:
        tc = self.rng.choices(self._classes, weights=self._weights, k=1)[0]
        profile = _TASK_PROFILES[tc]
        deadline_ms = self._deadlines[profile["deadline_key"]]
        # Add small jitter to deadline (±5%)
        deadline_ms *= self.rng.uniform(0.95, 1.05)

        return Task(
            task_id=str(uuid.uuid4())[:8],
            task_class=tc,
            compute_cost=profile["compute_cost"],
            data_size_mb=profile["data_size_mb"] * self.rng.uniform(0.8, 1.2),
            deadline_ms=deadline_ms,
            priority=profile["priority"],
            created_at=timestep,
        )
