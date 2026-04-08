"""
Deadline-aware priority scheduler.

Implements a priority queue where:
  - CRITICAL tasks are always processed first
  - Within the same priority, earliest-deadline-first (EDF) ordering is used
  - Preemption: a newly arrived CRITICAL task can displace a running LOW task
  - Admission control: tasks that have already expired their deadline at queue
    entry are dropped (and counted as violations)
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..task_model.task import Task, TaskClass


@dataclass(order=True)
class ScheduledTask:
    """Heap entry: lower sort key = higher priority."""
    sort_key: Tuple = field(compare=True)
    task: Task = field(compare=False)

    @classmethod
    def from_task(cls, task: Task) -> "ScheduledTask":
        # sort key: (-priority, deadline_ms, created_at)
        # negative priority so highest priority sorts first in a min-heap
        return cls(
            sort_key=(-task.priority, task.deadline_ms, task.created_at),
            task=task,
        )


class Scheduler:
    """
    EDF+priority heap scheduler with CRITICAL-task preemption.

    Usage:
        sched.enqueue(task)
        task = sched.next()   # returns next task to execute
        sched.complete(task)
    """

    def __init__(self, priority_enabled: bool = True):
        self.priority_enabled = priority_enabled
        self._heap: List[ScheduledTask] = []
        self._in_flight: Optional[Task] = None   # currently executing task
        self._dropped: List[Task] = []
        self._completed: List[Task] = []
        self._total_enqueued = 0
        self._preemptions = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enqueue(self, task: Task, current_timestep: int) -> bool:
        """
        Add a task to the queue.

        Returns False if the task's deadline has already passed (admission control).
        """
        self._total_enqueued += 1

        # Admission control: drop if deadline already missed at arrival
        # (only for non-CRITICAL to protect safety tasks)
        if task.task_class != TaskClass.CRITICAL:
            age_ms = (current_timestep - task.created_at) * 10.0  # ~10ms/step
            if age_ms > task.deadline_ms:
                task.record_outcome(
                    completed_at=current_timestep,
                    latency_ms=age_ms,
                    compute_location="DROPPED",
                    model_size="N/A",
                    transport="N/A",
                )
                self._dropped.append(task)
                return False

        entry = ScheduledTask.from_task(task)
        heapq.heappush(self._heap, entry)

        # Preemption: if in-flight task is LOW and new task is CRITICAL, mark preemption
        if (
            self.priority_enabled
            and self._in_flight is not None
            and task.task_class == TaskClass.CRITICAL
            and self._in_flight.task_class == TaskClass.LOW
        ):
            self._preemptions += 1
            # Re-queue the in-flight LOW task (simplified: just note the event)
            # In a real system we'd context-switch; here we log it
            heapq.heappush(self._heap, ScheduledTask.from_task(self._in_flight))
            self._in_flight = None

        return True

    def next(self) -> Optional[Task]:
        """Pop and return the next task to execute."""
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        self._in_flight = entry
        return entry.task

    def peek(self) -> Optional[Task]:
        """Return the next task without removing it."""
        if not self._heap:
            return None
        return self._heap[0].task

    def complete(self, task: Task) -> None:
        self._completed.append(task)
        if self._in_flight is not None and self._in_flight.task is task:
            self._in_flight = None

    def queue_depth(self) -> int:
        return len(self._heap)

    def stats(self) -> dict:
        return {
            "total_enqueued": self._total_enqueued,
            "total_completed": len(self._completed),
            "total_dropped": len(self._dropped),
            "preemptions": self._preemptions,
            "queue_depth": self.queue_depth(),
        }

    def reset(self) -> None:
        self._heap.clear()
        self._in_flight = None
        self._dropped.clear()
        self._completed.clear()
        self._total_enqueued = 0
        self._preemptions = 0
