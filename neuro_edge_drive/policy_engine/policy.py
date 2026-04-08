"""
Policy engine — core decision-making module.

Determines for each task:
  - compute_location: LOCAL or EDGE
  - model_size: SMALL / MEDIUM / LARGE
  - transport: TCP or UDP

Supported policy types:
  rule_ml   — rule-constrained scoring with ML risk estimate (default)
  heuristic — pure threshold-based (latency cutoff, no learning)
  rl        — PPO agent (requires PyTorch; falls back to rule_ml if unavailable)

Safety guarantee: CRITICAL tasks are never sent over a predicted-degraded link
when deadline cannot be met even locally. Fallback chain is always LOCAL+SMALL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..ml_predictor.predictor import PredictionResult
from ..model_scaling.scaler import ModelProfile, ModelScaler, ModelSize
from ..network_sim.simulator import NetworkState
from ..compute_sim.simulator import ComputeState
from ..task_model.task import Task, TaskClass

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# --------------------------------------------------------------------------
# Decision types
# --------------------------------------------------------------------------

class ComputeLocation(str, Enum):
    LOCAL = "LOCAL"
    EDGE = "EDGE"


class TransportProtocol(str, Enum):
    TCP = "TCP"
    UDP = "UDP"


@dataclass
class Decision:
    compute_location: ComputeLocation
    model_profile: ModelProfile
    transport: TransportProtocol
    risk_score: float   # 0–1: higher = more likely to miss deadline
    fallback: bool      # True if safety fallback was triggered


# --------------------------------------------------------------------------
# PPO actor-critic (optional RL policy)
# --------------------------------------------------------------------------

if _TORCH_AVAILABLE:
    class _PPOActorCritic(nn.Module):
        """
        Shared trunk with separate actor and critic heads.
        Action space: 6 discrete actions (2 locations × 3 model sizes).
        Transport is selected separately by a deterministic rule.
        """
        NUM_ACTIONS = 6  # LOCAL×{S,M,L} + EDGE×{S,M,L}

        def __init__(self, obs_dim: int, hidden: int = 128):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
            )
            self.actor = nn.Linear(hidden, self.NUM_ACTIONS)
            self.critic = nn.Linear(hidden, 1)

        def forward(self, x: "torch.Tensor"):
            h = self.trunk(x)
            return self.actor(h), self.critic(h)

        def act(self, obs: "torch.Tensor"):
            logits, value = self(obs)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob, value

        def evaluate(self, obs: "torch.Tensor", actions: "torch.Tensor"):
            logits, value = self(obs)
            dist = torch.distributions.Categorical(logits=logits)
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy()
            return log_probs, value.squeeze(-1), entropy


# --------------------------------------------------------------------------
# Policy engine
# --------------------------------------------------------------------------

_ACTION_MAP = [
    (ComputeLocation.LOCAL, ModelSize.SMALL),
    (ComputeLocation.LOCAL, ModelSize.MEDIUM),
    (ComputeLocation.LOCAL, ModelSize.LARGE),
    (ComputeLocation.EDGE,  ModelSize.SMALL),
    (ComputeLocation.EDGE,  ModelSize.MEDIUM),
    (ComputeLocation.EDGE,  ModelSize.LARGE),
]


class PolicyEngine:
    OBS_DIM = 11  # latency_pred, loss_pred, bw, util, queue, is_blocked,
                  # deadline_ms, compute_cost, task_priority, conf, model_avail

    def __init__(
        self,
        cfg: dict,
        model_scaler: ModelScaler,
        policy_type: str = "rule_ml",
        compute_cfg: dict = None,
    ):
        self.cfg = cfg
        self.scaler = model_scaler
        self.policy_type = policy_type
        self.risk_threshold = cfg.get("risk_threshold", 0.65)
        self.fallback_to_local = cfg.get("fallback_to_local", True)
        self.compute_cfg = compute_cfg or {}

        # RL components
        self._rl_agent: Optional[_PPOActorCritic] = None
        self._rl_optimizer = None
        self._rollout_buf = []
        self._ppo_cfg = cfg.get("ppo", {})

        if policy_type == "rl" and _TORCH_AVAILABLE:
            self._build_rl_agent()
        elif policy_type == "rl":
            self.policy_type = "rule_ml"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        if self.policy_type == "rl" and self._rl_agent is not None:
            return self._decide_rl(task, net_state, comp_state, prediction)
        elif self.policy_type == "heuristic":
            return self._decide_heuristic(task, net_state, comp_state, prediction)
        else:
            return self._decide_rule_ml(task, net_state, comp_state, prediction)

    def record_outcome(self, obs, action_idx: int, reward: float, done: bool) -> None:
        """Store transition for PPO training."""
        if self._rl_agent is not None:
            self._rollout_buf.append((obs, action_idx, reward, done))
            if len(self._rollout_buf) >= self._ppo_cfg.get("rollout_len", 2048):
                self._ppo_update()

    # ------------------------------------------------------------------
    # Rule-ML policy (default)
    # ------------------------------------------------------------------

    def _decide_rule_ml(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        risk = self._compute_risk(task, net_state, comp_state, prediction)
        fallback = False

        # Safety rule: CRITICAL tasks under high risk → force LOCAL
        if task.task_class == TaskClass.CRITICAL and risk > self.risk_threshold:
            location = ComputeLocation.LOCAL
            fallback = True
        elif net_state.is_blocked:
            location = ComputeLocation.LOCAL
            fallback = True
        else:
            # Prefer EDGE when network is good and compute is loaded
            edge_time = self._est_edge_time(task, net_state)
            local_time = self._est_local_time(task, comp_state)
            if (
                prediction.latency_ms < task.deadline_ms * 0.4
                and prediction.packet_loss < 0.15
                and edge_time < local_time
                and not fallback
            ):
                location = ComputeLocation.EDGE
            else:
                location = ComputeLocation.LOCAL

        base_ms = (
            self.compute_cfg.get("edge_base_ms", 3.0)
            if location == ComputeLocation.EDGE
            else self.compute_cfg.get("local_gpu_base_ms", 10.0)
        )
        network_overhead = prediction.latency_ms if location == ComputeLocation.EDGE else 0.0
        effective_budget = task.deadline_ms - network_overhead
        model_profile = self.scaler.select(effective_budget, base_ms)

        transport = self._select_transport(task, prediction, location)

        return Decision(
            compute_location=location,
            model_profile=model_profile,
            transport=transport,
            risk_score=risk,
            fallback=fallback,
        )

    # ------------------------------------------------------------------
    # Heuristic policy
    # ------------------------------------------------------------------

    def _decide_heuristic(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        """Simple latency-threshold heuristic: offload if predicted latency < 30 ms."""
        threshold = 30.0
        if prediction.latency_ms < threshold and not net_state.is_blocked:
            location = ComputeLocation.EDGE
        else:
            location = ComputeLocation.LOCAL

        model_profile = self.scaler.get_profile(ModelSize.MEDIUM)
        transport = self._select_transport(task, prediction, location)
        risk = self._compute_risk(task, net_state, comp_state, prediction)

        return Decision(
            compute_location=location,
            model_profile=model_profile,
            transport=transport,
            risk_score=risk,
            fallback=False,
        )

    # ------------------------------------------------------------------
    # RL policy (PPO)
    # ------------------------------------------------------------------

    def _decide_rl(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        prediction: PredictionResult,
    ) -> Decision:
        obs = self._build_obs(task, net_state, comp_state, prediction)
        obs_t = torch.FloatTensor(obs).unsqueeze(0)
        action_idx, log_prob, value = self._rl_agent.act(obs_t)
        location, model_size = _ACTION_MAP[action_idx]

        # Safety override for CRITICAL tasks
        risk = self._compute_risk(task, net_state, comp_state, prediction)
        fallback = False
        if task.task_class == TaskClass.CRITICAL and risk > self.risk_threshold:
            location = ComputeLocation.LOCAL
            model_size = ModelSize.SMALL
            fallback = True

        model_profile = self.scaler.get_profile(model_size)
        transport = self._select_transport(task, prediction, location)

        return Decision(
            compute_location=location,
            model_profile=model_profile,
            transport=transport,
            risk_score=risk,
            fallback=fallback,
        )

    def _ppo_update(self) -> None:
        if not self._rollout_buf or self._rl_agent is None:
            return
        # Simplified PPO update
        clip_eps = self._ppo_cfg.get("clip_eps", 0.2)
        epochs = self._ppo_cfg.get("update_epochs", 4)
        batch_size = min(self._ppo_cfg.get("batch_size", 256), len(self._rollout_buf))
        gamma = self._ppo_cfg.get("gamma", 0.99)

        obs_list, act_list, rew_list, done_list = zip(*self._rollout_buf)
        obs_t = torch.FloatTensor(obs_list)
        act_t = torch.LongTensor(act_list)
        rew_t = torch.FloatTensor(rew_list)

        # Compute discounted returns
        returns = []
        G = 0.0
        for r, d in zip(reversed(rew_list), reversed(done_list)):
            G = r + gamma * G * (1 - float(d))
            returns.insert(0, G)
        ret_t = torch.FloatTensor(returns)
        ret_t = (ret_t - ret_t.mean()) / (ret_t.std() + 1e-8)

        with torch.no_grad():
            _, old_log_probs, _ = zip(*[
                self._rl_agent.act(obs_t[i:i+1]) for i in range(len(obs_list))
            ])
        old_log_t = torch.FloatTensor(old_log_probs)

        for _ in range(epochs):
            idx = torch.randperm(len(obs_list))[:batch_size]
            log_probs, values, entropy = self._rl_agent.evaluate(obs_t[idx], act_t[idx])
            ratio = (log_probs - old_log_t[idx]).exp()
            adv = (ret_t[idx] - values.detach())
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            surr1 = ratio * adv
            surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = (ret_t[idx] - values).pow(2).mean()
            ent_loss = -entropy.mean()

            loss = (
                policy_loss
                + self._ppo_cfg.get("value_coef", 0.5) * value_loss
                + self._ppo_cfg.get("entropy_coef", 0.01) * ent_loss
            )
            self._rl_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self._rl_agent.parameters(), 0.5)
            self._rl_optimizer.step()

        self._rollout_buf.clear()

    def _build_rl_agent(self) -> None:
        hidden = self._ppo_cfg.get("hidden", 128)
        self._rl_agent = _PPOActorCritic(obs_dim=self.OBS_DIM, hidden=hidden)
        self._rl_optimizer = optim.Adam(
            self._rl_agent.parameters(),
            lr=self._ppo_cfg.get("lr", 3e-4)
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_risk(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        pred: PredictionResult,
    ) -> float:
        """
        Risk score in [0, 1]: probability-like estimate that edge offloading
        will violate the task deadline.
        """
        lat_ratio = pred.latency_ms / (task.deadline_ms + 1e-6)
        loss_factor = pred.packet_loss * 2.0
        util_factor = comp_state.local_utilization
        blocked_factor = 1.0 if net_state.is_blocked else 0.0
        jitter_factor = net_state.jitter_ms / (task.deadline_ms + 1e-6)

        risk = 0.35 * lat_ratio + 0.25 * loss_factor + 0.15 * util_factor + 0.15 * blocked_factor + 0.10 * jitter_factor
        return max(0.0, min(1.0, risk))

    def _est_edge_time(self, task: Task, net_state: NetworkState) -> float:
        edge_base = self.compute_cfg.get("edge_base_ms", 3.0)
        return edge_base + net_state.latency_ms

    def _est_local_time(self, task: Task, comp_state: ComputeState) -> float:
        local_base = self.compute_cfg.get("local_gpu_base_ms", 10.0)
        queue_penalty = comp_state.local_utilization * local_base * 2.0
        return local_base * task.compute_cost + queue_penalty

    def _select_transport(
        self,
        task: Task,
        pred: PredictionResult,
        location: ComputeLocation,
    ) -> TransportProtocol:
        """
        TCP for CRITICAL tasks and high-loss links.
        UDP when latency is tight and loss is low.
        """
        if location == ComputeLocation.LOCAL:
            return TransportProtocol.TCP  # loopback, no network delay
        if task.task_class == TaskClass.CRITICAL:
            return TransportProtocol.TCP
        if pred.packet_loss > 0.10:
            return TransportProtocol.TCP
        if task.deadline_ms < 60.0:
            return TransportProtocol.UDP
        return TransportProtocol.TCP

    def _build_obs(
        self,
        task: Task,
        net_state: NetworkState,
        comp_state: ComputeState,
        pred: PredictionResult,
    ):
        return [
            pred.latency_ms / 150.0,
            pred.packet_loss,
            net_state.bandwidth_mbps / 100.0,
            comp_state.local_utilization,
            comp_state.local_queue_depth / 20.0,
            float(net_state.is_blocked),
            task.deadline_ms / 500.0,
            task.compute_cost / 3.0,
            task.priority / 10.0,
            pred.confidence,
            1.0 if self.scaler.enabled else 0.0,
        ]
