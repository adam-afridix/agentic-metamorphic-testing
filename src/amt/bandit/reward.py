"""Reward providers for the bandit.

The bandit never computes rewards itself; it asks a `RewardProvider`. Version 1 uses
`SimulatedRewardProvider`. A provider that rewards real fault discovery (for example one built
on `ExecutionResult.violation`) can replace it without touching the bandit or the loop.

IMPORTANT: simulated rewards are a made-up model of "how likely is this MR to be informative in
this context". A bandit that learns them shows the learning machinery works; it is NOT evidence
that the favoured MRs find real faults in YOLOv8.
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from amt.core.schemas import ExecutionResult, MetamorphicRelation

from .context import ContextFeatures
from .param_policy import param_combinations


class RewardProvider(Protocol):
    def reward(
        self,
        mr: MetamorphicRelation,
        params: dict,
        context: ContextFeatures,
        step: int,
        result: ExecutionResult | None = None,
    ) -> float: ...


# transform type -> (base logit, {feature: weight}). Features: has_large_vehicles, small_object_frac,
# large_object_frac, border_density, and brightness relative to the dataset median.
# These encode plausible assumptions (blur hurts small objects, rotation pushes border objects out of
# the frame, dim images are sensitive to brightness change, ...). They are assumptions, not measurements.
PROFILES: dict[str, tuple[float, dict[str, float]]] = {
    "gaussian_blur": (-0.6, {"small_object_frac": 2.0}),
    "grayscale": (-1.4, {"brightness": -3.0}),
    "flip_horizontal": (-1.2, {"border_density": 1.0}),
    "flip_vertical": (-1.0, {"has_large_vehicles": 1.0}),
    "rotate": (-0.4, {"border_density": 2.5, "small_object_frac": 0.5}),
    "brightness": (-0.8, {"brightness": -5.0}),
    "scale_and_pad": (-0.3, {"small_object_frac": 2.0, "has_large_vehicles": -1.0}),
    "shear": (-0.5, {"border_density": 1.5, "large_object_frac": 2.0}),
}
DEFAULT_PROFILE = (-1.0, {})
MEDIAN_BRIGHTNESS = 0.33


def _magnitude(transform_type: str, params: dict) -> float | None:
    """Strength of the perturbation in [0, 1]; None for transforms without parameters."""
    try:
        if transform_type == "rotate":
            return min(1.0, abs(params["angle"]) / 45)
        if transform_type == "shear":
            return min(1.0, abs(params["degrees"]) / 30)
        if transform_type == "scale_and_pad":
            return min(1.0, (1 - params["scale"]) / 0.7)
        if transform_type == "brightness":
            return min(1.0, abs(math.log(params["factor"])) / math.log(2))
        if transform_type == "gaussian_blur":
            return min(1.0, (params["kernel"] - 1) / 14)
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _strength_term(magnitude: float | None) -> float:
    """Mid-to-strong perturbations are the most informative; extremes are less so. Peaks at 0.7."""
    if magnitude is None:
        return 0.0
    return 1.5 * (1 - ((magnitude - 0.7) / 0.7) ** 2) - 0.75


class SimulatedRewardProvider:
    def __init__(self, seed: int = 0, noise: float = 0.1):
        self.seed, self.noise = seed, noise

    def expected(self, mr: MetamorphicRelation, params: dict, context: ContextFeatures) -> float:
        """Noise-free reward in (0, 1). Used for the reward itself and for regret."""
        base, weights = PROFILES.get(mr.transform.type, DEFAULT_PROFILE)
        values = {
            "has_large_vehicles": context.has_large_vehicles,
            "small_object_frac": context.small_object_frac,
            "large_object_frac": context.large_object_frac,
            "border_density": context.border_density,
            "brightness": context.brightness - MEDIAN_BRIGHTNESS,
        }
        logit = base + sum(w * values[f] for f, w in weights.items())
        logit += _strength_term(_magnitude(mr.transform.type, {**mr.transform.params, **params}))
        return 1.0 / (1.0 + math.exp(-logit))

    def best_expected(self, mr: MetamorphicRelation, context: ContextFeatures) -> float:
        """Expected reward of the MR under its best parameters (the oracle used for regret)."""
        return max(self.expected(mr, p, context) for p in param_combinations(mr))

    def reward(self, mr, params, context, step, result=None) -> float:
        # Noise depends only on (seed, step), so two policies compared on the same run see the same noise.
        noise = float(np.random.default_rng([self.seed, step]).normal(0.0, self.noise))
        return float(min(1.0, max(0.0, self.expected(mr, params, context) + noise)))
