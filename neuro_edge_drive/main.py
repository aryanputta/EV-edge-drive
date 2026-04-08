"""
Ev-EDGE-DRIVE — main simulation pipeline.

Usage:
    python -m neuro_edge_drive.main [--config PATH] [--timesteps N]
         [--policy {rule_ml,heuristic,rl}] [--scenario {normal,congestion,...}]
         [--run-baselines] [--run-ablation] [--run-failures]
         [--no-plots] [--output-dir PATH]

Examples:
    python -m neuro_edge_drive.main
    python -m neuro_edge_drive.main --timesteps 20000 --run-baselines --run-ablation
    python -m neuro_edge_drive.main --config configs/rl.yaml --policy rl
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .network_sim.simulator import NetworkSimulator
from .compute_sim.simulator import ComputeSimulator
from .task_model.task import Task, TaskClass, TaskGenerator
from .model_scaling.scaler import ModelScaler
from .ml_predictor.predictor import NetworkPredictor
from .policy_engine.policy import PolicyEngine, ComputeLocation
from .scheduler.scheduler import Scheduler
from .transport_layer.transport import TransportLayer
from .baselines.baselines import AlwaysLocal, AlwaysOffload, HeuristicThreshold, NoModelScaling
from .benchmark.metrics import BenchmarkMetrics, BenchmarkResult, StepRecord, compare_results
from .failure_tests.failure import FailureInjector
from .ablation.ablation import AblationStudy
from .visualization.plots import Visualizer


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Flatten nested sections for convenience
    flat = {}
    for section in ("simulation", "network", "compute", "tasks",
                    "model_scaling", "predictor", "policy", "transport", "benchmark"):
        flat.update(cfg.get(section, {}))
    flat["_raw"] = cfg
    return flat


def default_config() -> dict:
    base_path = Path(__file__).parent / "configs" / "baseline.yaml"
    return load_config(str(base_path))


# ---------------------------------------------------------------------------
# Single-policy simulation run
# ---------------------------------------------------------------------------

def run_simulation(
    cfg: dict,
    policy_engine,   # PolicyEngine or baseline object
    policy_name: str,
    timesteps: int,
    failure_cfg: Optional[dict] = None,
    ablation_flags: Optional[dict] = None,
    seed: Optional[int] = None,
) -> BenchmarkMetrics:
    """
    Run a full simulation episode and return filled BenchmarkMetrics.

    ablation_flags keys:
        disable_predictor, disable_model_scaling,
        disable_scheduler_priority, disable_fallback
    """
    ablation_flags = ablation_flags or {}
    seed = seed if seed is not None else cfg.get("seed", 42)
    rng = random.Random(seed)

    net_sim = NetworkSimulator(cfg, rng=random.Random(seed))
    comp_sim = ComputeSimulator(cfg, rng=random.Random(seed + 1))
    task_gen = TaskGenerator(cfg, rng=random.Random(seed + 2))
    transport = TransportLayer(
        tcp_retransmit_delay_ms=cfg.get("tcp_retransmit_delay_ms", 20.0),
        udp_loss_penalty_ms=cfg.get("udp_loss_penalty_ms", 0.0),
        rng=random.Random(seed + 3),
    )

    predictor_enabled = not ablation_flags.get("disable_predictor", False)
    scaler_enabled = not ablation_flags.get("disable_model_scaling", False)
    scheduler_priority = not ablation_flags.get("disable_scheduler_priority", False)

    predictor = NetworkPredictor(
        cfg, input_dim=NetworkSimulator.FEATURE_DIM, enabled=predictor_enabled
    )
    sched = Scheduler(priority_enabled=scheduler_priority)
    metrics = BenchmarkMetrics(policy_name)

    # Override policy fallback flag if ablation disables it
    if ablation_flags.get("disable_fallback", False):
        if hasattr(policy_engine, "fallback_to_local"):
            policy_engine.fallback_to_local = False
        if hasattr(policy_engine, "_risk_threshold"):
            policy_engine._risk_threshold = 1.1  # effectively disabled

    # Failure injector (only if cfg provided)
    failure_injector: Optional[FailureInjector] = None
    if failure_cfg:
        failure_injector = FailureInjector(
            scenarios_cfg=failure_cfg,
            net_sim=net_sim,
            comp_sim=comp_sim,
            predictor=predictor,
            task_generator=task_gen,
            recovery_cfg=failure_cfg.get("recovery", {}),
        )

    train_interval = max(100, cfg.get("train_steps", 200))
    compute_cfg = {
        "local_gpu_base_ms": cfg.get("local_gpu_base_ms", 10.0),
        "edge_base_ms": cfg.get("edge_base_ms", 3.0),
    }

    for t in range(timesteps):
        # Failure injection
        active_failures = []
        if failure_injector:
            active_failures = failure_injector.step(t)

        net_state = net_sim.step()
        comp_state = comp_sim.step()
        predictor.observe(net_state.to_feature_vector())

        if t > 0 and t % train_interval == 0:
            predictor.maybe_train()

        prediction = predictor.predict()

        # Task generation
        task = task_gen.maybe_generate(t)
        if task:
            # Extra burst tasks under failure
            if failure_injector and failure_injector.is_failure_step(t):
                extra = task_gen.generate_burst(t, count=1)
                for et in extra:
                    sched.enqueue(et, t)
            sched.enqueue(task, t)

        # Schedule and execute
        next_task = sched.next()
        if next_task is None:
            continue

        # Policy decision
        decision = policy_engine.decide(next_task, net_state, comp_state, prediction)

        # Compute total latency
        if decision.compute_location == ComputeLocation.EDGE:
            tx = transport.transmit(
                decision.transport,
                next_task.data_size_mb * decision.model_profile.data_size_factor,
                net_state.bandwidth_mbps,
                net_state.packet_loss,
                net_state.latency_ms,
            )
            transfer_ms = tx.transfer_latency_ms
            compute_ms = comp_sim.edge_inference_latency(
                decision.model_profile.inference_multiplier,
                net_state.latency_ms,
            )
            bandwidth_used = tx.effective_bandwidth_mbps
        else:
            transfer_ms = 0.0
            compute_ms = comp_sim.local_inference_latency(
                decision.model_profile.inference_multiplier
            )
            bandwidth_used = 0.0

        total_ms = transfer_ms + compute_ms
        if math.isnan(total_ms) or total_ms < 0:
            total_ms = next_task.deadline_ms * 2.0  # count as miss

        next_task.record_outcome(
            completed_at=t,
            latency_ms=total_ms,
            compute_location=decision.compute_location.value,
            model_size=decision.model_profile.size.value,
            transport=decision.transport.value,
        )
        sched.complete(next_task)

        if failure_injector:
            failure_injector.record_miss(next_task.deadline_met)

        # Record step
        metrics.record(StepRecord(
            timestep=t,
            task_id=next_task.task_id,
            task_class=next_task.task_class.value,
            deadline_ms=next_task.deadline_ms,
            outcome_latency_ms=total_ms,
            deadline_met=next_task.deadline_met,
            compute_location=decision.compute_location.value,
            model_size=decision.model_profile.size.value,
            transport=decision.transport.value,
            network_latency_ms=net_state.latency_ms,
            bandwidth_mbps=bandwidth_used,
            packet_loss=net_state.packet_loss,
            compute_utilization=comp_state.local_utilization,
            risk_score=decision.risk_score,
            is_failure_step=bool(active_failures),
        ))

    return metrics


# ---------------------------------------------------------------------------
# Baseline comparison runner
# ---------------------------------------------------------------------------

def run_baselines(cfg: dict, timesteps: int, seed: int) -> Dict[str, BenchmarkResult]:
    compute_cfg = {
        "local_gpu_base_ms": cfg.get("local_gpu_base_ms", 10.0),
        "edge_base_ms": cfg.get("edge_base_ms", 3.0),
    }
    baselines_map = {
        "always_local": AlwaysLocal(cfg),
        "always_offload": AlwaysOffload(cfg),
        "heuristic_threshold": HeuristicThreshold(cfg),
        "no_model_scaling": NoModelScaling(cfg, compute_cfg),
    }
    results = {}
    for name, policy in baselines_map.items():
        print(f"  Running baseline: {name} ...", end=" ", flush=True)
        t0 = time.time()
        m = run_simulation(cfg, policy, name, timesteps, seed=seed)
        results[name] = m.compute()
        print(f"{time.time() - t0:.1f}s")
    return results


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------

def build_adaptive_policy(cfg: dict) -> PolicyEngine:
    scaler = ModelScaler(cfg)
    compute_cfg = {
        "local_gpu_base_ms": cfg.get("local_gpu_base_ms", 10.0),
        "edge_base_ms": cfg.get("edge_base_ms", 3.0),
    }
    return PolicyEngine(
        cfg, scaler,
        policy_type=cfg.get("type", "rule_ml"),
        compute_cfg=compute_cfg,
    )


def run_ablation(cfg: dict, timesteps: int, seed: int) -> Dict[str, BenchmarkResult]:
    def ablation_run_fn(run_cfg, flags) -> BenchmarkResult:
        policy = build_adaptive_policy(run_cfg)
        m = run_simulation(run_cfg, policy, "ablation_tmp", timesteps,
                           ablation_flags=flags, seed=seed)
        return m.compute()

    study = AblationStudy(ablation_run_fn, cfg)
    print("  Running ablation study (5 variants)...")
    results = study.run_all()
    print(AblationStudy.report(results))
    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ev-EDGE-DRIVE simulation")
    parser.add_argument("--config", default=None,
                        help="Path to YAML config (default: configs/baseline.yaml)")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--policy", choices=["rule_ml", "heuristic", "rl"], default=None)
    parser.add_argument("--scenario",
                        choices=["normal", "congestion", "burst_loss", "degradation"],
                        default=None)
    parser.add_argument("--run-baselines", action="store_true")
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument("--run-failures", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    # Load config
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = default_config()

    # CLI overrides
    if args.timesteps:
        cfg["timesteps"] = args.timesteps
    if args.policy:
        cfg["type"] = args.policy
    if args.scenario:
        cfg["scenario"] = args.scenario
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    timesteps = cfg.get("timesteps", 10000)
    seed = cfg.get("seed", 42)
    output_dir = cfg.get("output_dir", "data/results")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Ev-EDGE-DRIVE Simulation")
    print(f"  Timesteps : {timesteps:,}")
    print(f"  Scenario  : {cfg.get('scenario', 'normal')}")
    print(f"  Policy    : {cfg.get('type', 'rule_ml')}")
    print(f"  Seed      : {seed}")
    print(f"{'='*60}\n")

    # ---- Primary adaptive policy run ----
    print("Running primary adaptive policy...")
    t0 = time.time()
    adaptive_policy = build_adaptive_policy(cfg)
    primary_metrics = run_simulation(cfg, adaptive_policy, "full_system", timesteps, seed=seed)
    primary_result = primary_metrics.compute()
    print(f"  Done in {time.time() - t0:.1f}s")
    print(primary_result.summary_str())
    primary_metrics.save(output_dir, fmt="csv")

    all_results = [primary_result]

    # ---- Baselines ----
    if args.run_baselines:
        print("\nRunning baselines...")
        baseline_results = run_baselines(cfg, timesteps, seed)
        for name, res in baseline_results.items():
            print(res.summary_str())
            all_results.append(res)

        # Comparison table
        if baseline_results:
            comparisons = compare_results(all_results, "always_local")
            print("\n--- Improvement vs always_local ---")
            for name, comp in comparisons.items():
                print(f"  {name:<25} critical miss improvement: {comp['critical_miss_improvement_pct']:+.1f}%")

    # ---- Failure scenarios ----
    failure_result = None
    if args.run_failures:
        print("\nRunning failure scenario test...")
        failure_cfg_path = Path(__file__).parent / "configs" / "failure_scenarios.yaml"
        with open(failure_cfg_path) as f:
            failure_cfg = yaml.safe_load(f)

        t0 = time.time()
        fail_policy = build_adaptive_policy(cfg)
        fail_metrics = run_simulation(
            cfg, fail_policy, "full_system_failures", timesteps,
            failure_cfg=failure_cfg, seed=seed
        )
        failure_result = fail_metrics.compute()
        print(f"  Done in {time.time() - t0:.1f}s")
        print(failure_result.summary_str())
        fail_metrics.save(output_dir, fmt="csv")
        all_results.append(failure_result)

        # Recovery analysis
        print("\n  Failure scenario summary:")
        fail_records = fail_metrics.get_records()
        fail_steps = [r for r in fail_records if r.is_failure_step]
        normal_steps = [r for r in fail_records if not r.is_failure_step]
        if fail_steps and normal_steps:
            fail_miss = sum(1 for r in fail_steps if not r.deadline_met) / len(fail_steps)
            norm_miss = sum(1 for r in normal_steps if not r.deadline_met) / len(normal_steps)
            print(f"    Normal miss rate    : {norm_miss:.4f}")
            print(f"    Failure miss rate   : {fail_miss:.4f}")
            print(f"    Degradation factor  : {fail_miss / (norm_miss + 1e-9):.2f}x")

    # ---- Ablation ----
    ablation_results = None
    if args.run_ablation:
        print("\nRunning ablation study...")
        ablation_results = run_ablation(cfg, timesteps, seed)

    # ---- Save all results ----
    summary_path = os.path.join(output_dir, "benchmark_summary.json")
    summary = {r.policy_name: r.to_dict() for r in all_results}
    if ablation_results:
        for name, res in ablation_results.items():
            summary[f"ablation_{name}"] = res.to_dict()
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBenchmark summary saved to {summary_path}")

    # ---- Plots ----
    if not args.no_plots:
        print("\nGenerating plots...")
        plots_dir = os.path.join(output_dir, "plots")
        viz = Visualizer(output_dir=plots_dir)
        saved = viz.save_all(
            main_records=primary_metrics.get_records(),
            policy_name="full_system",
            all_results=all_results,
            ablation_results=ablation_results,
        )
        if saved:
            print(f"  Saved {len(saved)} plots to {plots_dir}/")

    # ---- Final report ----
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r.policy_name:<30} miss={r.critical_deadline_miss_rate:.4f}  "
              f"latency={r.avg_latency_ms:.1f}ms")

    if len(all_results) > 1 and args.run_baselines:
        print(f"\nBest performer: {min(all_results, key=lambda r: r.critical_deadline_miss_rate).policy_name}")

    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
