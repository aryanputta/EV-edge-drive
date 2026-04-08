"""
Model scaling subsystem.

Defines three model variants (SMALL / MEDIUM / LARGE) with distinct
inference latency multipliers and accuracy proxies. The ModelScaler
selects a variant given a deadline budget and available compute margin.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict


class ModelSize(str, Enum):
    SMALL = "SMALL"
    MEDIUM = "MEDIUM"
    LARGE = "LARGE"


@dataclass(frozen=True)
class ModelProfile:
    size: ModelSize
    inference_multiplier: float   # relative to base local_gpu_base_ms
    accuracy_proxy: float         # 0–1 proxy (e.g. simulated mAP)
    data_size_factor: float       # multiplies task.data_size_mb for transmission


# Default profiles — overridden by config at runtime
_DEFAULT_PROFILES: Dict[ModelSize, ModelProfile] = {
    ModelSize.SMALL: ModelProfile(
        size=ModelSize.SMALL,
        inference_multiplier=1.0,
        accuracy_proxy=0.72,
        data_size_factor=0.5,
    ),
    ModelSize.MEDIUM: ModelProfile(
        size=ModelSize.MEDIUM,
        inference_multiplier=2.5,
        accuracy_proxy=0.86,
        data_size_factor=1.0,
    ),
    ModelSize.LARGE: ModelProfile(
        size=ModelSize.LARGE,
        inference_multiplier=5.0,
        accuracy_proxy=0.94,
        data_size_factor=2.0,
    ),
}


class ModelScaler:
    """
    Selects the largest model that can fit within a deadline budget given
    the expected compute latency for each size.

    When model_scaling is disabled (ablation), always returns SMALL.
    """

    def __init__(self, cfg: dict, enabled: bool = True):
        self.enabled = enabled
        self.profiles: Dict[ModelSize, ModelProfile] = {}
        scaling_cfg = cfg.get("model_scaling", {})
        for size in ModelSize:
            key = size.value.lower()
            if key in scaling_cfg:
                sc = scaling_cfg[key]
                self.profiles[size] = ModelProfile(
                    size=size,
                    inference_multiplier=sc["inference_multiplier"],
                    accuracy_proxy=sc["accuracy_proxy"],
                    data_size_factor=sc["data_size_factor"],
                )
            else:
                self.profiles[size] = _DEFAULT_PROFILES[size]

    def select(
        self,
        deadline_budget_ms: float,
        base_latency_ms: float,
    ) -> ModelProfile:
        """
        Pick the largest model whose estimated inference time fits within
        the deadline budget.

        Args:
            deadline_budget_ms: remaining time before task deadline (ms)
            base_latency_ms: base inference time (local_gpu_base_ms or edge_base_ms)

        Returns:
            ModelProfile for the selected model size
        """
        if not self.enabled:
            return self.profiles[ModelSize.SMALL]

        # Try sizes from largest to smallest
        for size in [ModelSize.LARGE, ModelSize.MEDIUM, ModelSize.SMALL]:
            profile = self.profiles[size]
            estimated_ms = base_latency_ms * profile.inference_multiplier
            if estimated_ms <= deadline_budget_ms * 0.85:  # 15% safety margin
                return profile

        # Fallback: always SMALL even if tight
        return self.profiles[ModelSize.SMALL]

    def get_profile(self, size: ModelSize) -> ModelProfile:
        return self.profiles[size]

    def all_profiles(self) -> Dict[ModelSize, ModelProfile]:
        return dict(self.profiles)
