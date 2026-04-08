"""
Visualization module.

Generates publication-quality plots using matplotlib:
  1. latency_over_time        — latency time series with deadline bands
  2. decision_switches        — compute location and model size decisions over time
  3. deadline_violations      — rolling miss rate over time
  4. baseline_comparison      — bar chart of critical miss rates across policies
  5. failure_timeline         — latency/miss rate highlighting failure windows
  6. ablation_comparison      — grouped bar chart of ablation contributions
  7. transport_breakdown      — TCP vs UDP usage over time
  8. bandwidth_vs_latency     — scatter tradeoff plot
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend (safe for headless)
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

from ..benchmark.metrics import BenchmarkResult, StepRecord


_COLORS = {
    "full_system": "#2196F3",
    "always_local": "#FF5722",
    "always_offload": "#4CAF50",
    "heuristic_threshold": "#FF9800",
    "no_model_scaling": "#9C27B0",
    "no_temporal_predictor": "#F44336",
    "no_scheduler_priority": "#795548",
    "no_fallback_logic": "#607D8B",
}

_DEADLINE_COLOR = "#EF5350"
_FAILURE_COLOR = "#FFF9C4"


class Visualizer:
    def __init__(self, output_dir: str = "data/plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        if not _MPL_AVAILABLE:
            print("[Visualizer] matplotlib not available — plots disabled.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot_latency_over_time(
        self,
        records: List[StepRecord],
        policy_name: str,
        deadline_ms: float = 50.0,
        window: int = 50,
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        fig, ax = plt.subplots(figsize=(14, 4))
        steps = [r.timestep for r in records]
        latencies = [r.outcome_latency_ms for r in records]

        # Rolling average
        smoothed = np.convolve(latencies, np.ones(window) / window, mode="valid")
        ax.plot(steps, latencies, alpha=0.25, color="#90CAF9", linewidth=0.6, label="raw")
        ax.plot(steps[window - 1:], smoothed, color=_COLORS.get(policy_name, "#2196F3"),
                linewidth=1.8, label=f"rolling avg (w={window})")
        ax.axhline(deadline_ms, color=_DEADLINE_COLOR, linewidth=1.5,
                   linestyle="--", label=f"CRITICAL deadline ({deadline_ms}ms)")

        self._shade_failures(ax, records)
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"Latency over time — {policy_name}")
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"latency_{policy_name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_decision_switches(
        self, records: List[StepRecord], policy_name: str
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        steps = [r.timestep for r in records]
        locs = [1 if r.compute_location == "EDGE" else 0 for r in records]
        models_map = {"SMALL": 0, "MEDIUM": 1, "LARGE": 2}
        sizes = [models_map.get(r.model_size, 0) for r in records]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5), sharex=True)

        ax1.fill_between(steps, locs, alpha=0.6, color="#42A5F5", step="post")
        ax1.set_yticks([0, 1])
        ax1.set_yticklabels(["LOCAL", "EDGE"])
        ax1.set_ylabel("Placement")
        ax1.set_title(f"Decision switching — {policy_name}")

        ax2.fill_between(steps, sizes, alpha=0.6, color="#66BB6A", step="post")
        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(["SMALL", "MEDIUM", "LARGE"])
        ax2.set_ylabel("Model size")
        ax2.set_xlabel("Timestep")

        self._shade_failures(ax1, records)
        self._shade_failures(ax2, records)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"decisions_{policy_name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_deadline_violations(
        self, records: List[StepRecord], policy_name: str, window: int = 100
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        critical = [r for r in records if r.task_class == "CRITICAL"]
        if not critical:
            return None

        steps = [r.timestep for r in critical]
        misses = [float(not r.deadline_met) for r in critical]
        roll = np.convolve(misses, np.ones(window) / window, mode="valid")

        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(steps[window - 1:], roll, color=_DEADLINE_COLOR, linewidth=1.8)
        ax.axhline(0.05, color="#888", linewidth=1.0, linestyle=":", label="5% threshold")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Rolling miss rate")
        ax.set_title(f"Critical deadline miss rate (rolling {window}) — {policy_name}")
        ax.set_ylim(0, 1)
        self._shade_failures(ax, records)
        ax.legend(fontsize=8)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"violations_{policy_name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_baseline_comparison(
        self, results: List[BenchmarkResult]
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        names = [r.policy_name for r in results]
        miss_rates = [r.critical_deadline_miss_rate for r in results]
        colors = [_COLORS.get(n, "#78909C") for n in names]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(names, miss_rates, color=colors, edgecolor="black", linewidth=0.7)
        ax.set_ylabel("Critical deadline miss rate")
        ax.set_title("Baseline comparison — critical deadline miss rate")
        ax.set_ylim(0, min(1.0, max(miss_rates) * 1.3 + 0.05))

        for bar, val in zip(bars, miss_rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=9,
            )

        plt.xticks(rotation=20, ha="right", fontsize=9)
        plt.tight_layout()
        path = os.path.join(self.output_dir, "baseline_comparison.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_failure_timeline(
        self, records: List[StepRecord], policy_name: str
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        steps = [r.timestep for r in records]
        latencies = [r.outcome_latency_ms for r in records]
        misses = [0 if r.deadline_met else 1 for r in records]
        failure_steps = [r.timestep for r in records if r.is_failure_step]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

        ax1.plot(steps, latencies, color="#42A5F5", linewidth=0.8, alpha=0.8)
        self._shade_failures(ax1, records)
        ax1.set_ylabel("Latency (ms)")
        ax1.set_title(f"Failure timeline — {policy_name}")

        ax2.fill_between(steps, misses, color=_DEADLINE_COLOR, alpha=0.7, step="post", label="missed")
        self._shade_failures(ax2, records)
        ax2.set_ylabel("Deadline violated (1=yes)")
        ax2.set_xlabel("Timestep")
        ax2.set_ylim(-0.1, 1.1)
        ax2.legend(fontsize=8)

        plt.tight_layout()
        path = os.path.join(self.output_dir, f"failure_timeline_{policy_name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_ablation_comparison(
        self, ablation_results: Dict[str, BenchmarkResult]
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        full = ablation_results.get("full_system")
        if full is None:
            return None

        names = [k for k in ablation_results if k != "full_system"]
        degradations = [
            ablation_results[n].critical_deadline_miss_rate - full.critical_deadline_miss_rate
            for n in names
        ]
        colors = ["#EF5350" if d > 0 else "#66BB6A" for d in degradations]

        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(names, degradations, color=colors, edgecolor="black", linewidth=0.7)
        ax.axhline(0, color="black", linewidth=1.0)
        ax.set_ylabel("Δ Critical miss rate vs full system")
        ax.set_title("Ablation study — contribution of each subsystem")

        for bar, val in zip(bars, degradations):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.001 * (1 if val >= 0 else -1),
                f"{val:+.4f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=9,
            )

        plt.xticks(rotation=20, ha="right", fontsize=9)
        plt.tight_layout()
        path = os.path.join(self.output_dir, "ablation_comparison.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_bandwidth_vs_latency(
        self, results: List[BenchmarkResult]
    ) -> Optional[str]:
        if not _MPL_AVAILABLE:
            return None

        fig, ax = plt.subplots(figsize=(7, 5))
        for r in results:
            color = _COLORS.get(r.policy_name, "#78909C")
            ax.scatter(r.avg_bandwidth_mbps, r.avg_latency_ms,
                       s=120, color=color, zorder=5, label=r.policy_name,
                       edgecolors="black", linewidth=0.7)
            ax.annotate(r.policy_name, (r.avg_bandwidth_mbps, r.avg_latency_ms),
                        fontsize=8, xytext=(5, 5), textcoords="offset points")

        ax.set_xlabel("Avg bandwidth used (Mbps)")
        ax.set_ylabel("Avg latency (ms)")
        ax.set_title("Bandwidth vs latency tradeoff")
        ax.legend(fontsize=7, loc="upper right")
        plt.tight_layout()
        path = os.path.join(self.output_dir, "bandwidth_vs_latency.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def save_all(
        self,
        main_records: List[StepRecord],
        policy_name: str,
        all_results: List[BenchmarkResult],
        ablation_results: Optional[Dict[str, BenchmarkResult]] = None,
    ) -> List[str]:
        """Generate and save all standard plots. Returns list of saved paths."""
        paths = []
        for fn in [
            lambda: self.plot_latency_over_time(main_records, policy_name),
            lambda: self.plot_decision_switches(main_records, policy_name),
            lambda: self.plot_deadline_violations(main_records, policy_name),
            lambda: self.plot_baseline_comparison(all_results),
            lambda: self.plot_failure_timeline(main_records, policy_name),
            lambda: self.plot_bandwidth_vs_latency(all_results),
        ]:
            p = fn()
            if p:
                paths.append(p)

        if ablation_results:
            p = self.plot_ablation_comparison(ablation_results)
            if p:
                paths.append(p)

        return paths

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _shade_failures(self, ax, records: List[StepRecord]) -> None:
        """Shade timestep ranges where failure injection is active."""
        in_failure = False
        start = None
        for r in records:
            if r.is_failure_step and not in_failure:
                start = r.timestep
                in_failure = True
            elif not r.is_failure_step and in_failure:
                ax.axvspan(start, r.timestep, color=_FAILURE_COLOR, alpha=0.6, zorder=0)
                in_failure = False
        if in_failure and start is not None:
            ax.axvspan(start, records[-1].timestep, color=_FAILURE_COLOR, alpha=0.6, zorder=0)
