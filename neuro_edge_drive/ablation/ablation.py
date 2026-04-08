"""
Ablation study framework.

Runs the full simulation four times, each time disabling one subsystem:
  1. no_temporal_predictor — predictor always returns last-seen value (no LSTM)
  2. no_model_scaling      — model size is fixed to SMALL (scaler disabled)
  3. no_scheduler_priority — FIFO queue, no priority or preemption
  4. no_fallback_logic     — safety fallback to LOCAL is removed

Each ablation run shares the same random seed as the baseline run for fair
comparison. Results are returned as a dict of {ablation_name: BenchmarkResult}.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional

from ..benchmark.metrics import BenchmarkResult, compare_results


class AblationStudy:
    """
    Orchestrates ablation experiments.

    Usage:
        ablation = AblationStudy(run_fn)
        results = ablation.run_all()
        report = ablation.report(results)

    The `run_fn` signature:
        run_fn(cfg, ablation_flags) -> BenchmarkResult
    where ablation_flags is a dict with boolean keys:
        disable_predictor, disable_model_scaling,
        disable_scheduler_priority, disable_fallback
    """

    ABLATION_CONFIGS = {
        "full_system": {
            "disable_predictor": False,
            "disable_model_scaling": False,
            "disable_scheduler_priority": False,
            "disable_fallback": False,
        },
        "no_temporal_predictor": {
            "disable_predictor": True,
            "disable_model_scaling": False,
            "disable_scheduler_priority": False,
            "disable_fallback": False,
        },
        "no_model_scaling": {
            "disable_predictor": False,
            "disable_model_scaling": True,
            "disable_scheduler_priority": False,
            "disable_fallback": False,
        },
        "no_scheduler_priority": {
            "disable_predictor": False,
            "disable_model_scaling": False,
            "disable_scheduler_priority": True,
            "disable_fallback": False,
        },
        "no_fallback_logic": {
            "disable_predictor": False,
            "disable_model_scaling": False,
            "disable_scheduler_priority": False,
            "disable_fallback": True,
        },
    }

    def __init__(self, run_fn: Callable, base_cfg: dict):
        self.run_fn = run_fn
        self.base_cfg = base_cfg

    def run_all(self) -> Dict[str, BenchmarkResult]:
        results = {}
        for ablation_name, flags in self.ABLATION_CONFIGS.items():
            cfg = copy.deepcopy(self.base_cfg)
            result = self.run_fn(cfg, flags)
            result.policy_name = ablation_name
            results[ablation_name] = result
        return results

    def run_one(self, ablation_name: str) -> BenchmarkResult:
        if ablation_name not in self.ABLATION_CONFIGS:
            raise ValueError(f"Unknown ablation: {ablation_name}. "
                             f"Choose from {list(self.ABLATION_CONFIGS.keys())}")
        flags = self.ABLATION_CONFIGS[ablation_name]
        cfg = copy.deepcopy(self.base_cfg)
        result = self.run_fn(cfg, flags)
        result.policy_name = ablation_name
        return result

    @staticmethod
    def report(results: Dict[str, BenchmarkResult]) -> str:
        """Generate a human-readable ablation report."""
        reference = results.get("full_system")
        if reference is None:
            return "No full_system result found."

        lines = [
            "=" * 60,
            "ABLATION STUDY RESULTS",
            f"Reference: full_system  (miss rate = {reference.critical_deadline_miss_rate:.4f})",
            "=" * 60,
        ]

        comparisons = compare_results(list(results.values()), "full_system")
        for name, comp in comparisons.items():
            delta_miss = reference.critical_deadline_miss_rate - results[name].critical_deadline_miss_rate
            direction = "WORSE" if delta_miss < 0 else "better"
            lines += [
                f"\n[{name}]",
                f"  Critical miss rate : {results[name].critical_deadline_miss_rate:.4f}  "
                f"(Δ = {delta_miss:+.4f} — {direction} than full system)",
                f"  Avg latency        : {results[name].avg_latency_ms:.1f} ms  "
                f"(Δ = {reference.avg_latency_ms - results[name].avg_latency_ms:+.1f} ms)",
                f"  Contribution       : removing this module increases miss rate by "
                f"{abs(comp['critical_miss_improvement_pct']):.1f}%",
            ]

        lines += [
            "\n" + "=" * 60,
            "SUBSYSTEM CONTRIBUTIONS (miss rate increase when removed):",
        ]
        contributions = {}
        for name in ["no_temporal_predictor", "no_model_scaling",
                     "no_scheduler_priority", "no_fallback_logic"]:
            if name in results:
                degradation = (
                    results[name].critical_deadline_miss_rate
                    - reference.critical_deadline_miss_rate
                )
                contributions[name] = degradation

        for name, deg in sorted(contributions.items(), key=lambda x: -x[1]):
            label = name.replace("no_", "")
            lines.append(f"  {label:<28} +{deg:.4f} miss rate degradation")

        lines.append("=" * 60)
        return "\n".join(lines)
