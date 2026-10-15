"""Discrete parameter selection for an MR (UCB1 or Thompson Sampling).

The contextual bandit decides *which MR* to run; this policy decides *with which parameters*,
by treating every combination in the MR's `param_space` as an arm. It is deliberately not
contextual and keeps separate statistics per MR. Rewards are expected to lie in [0, 1].
"""
from __future__ import annotations

import itertools
import json
import math
from typing import Literal

import numpy as np

from amt.core.schemas import MetamorphicRelation

MAX_ARMS = 64


def param_combinations(mr: MetamorphicRelation, max_arms: int = MAX_ARMS) -> list[dict]:
    """Every combination of the MR's param_space values; [{}] when the MR has none."""
    space = mr.transform.param_space
    if not space:
        return [{}]
    keys = sorted(space)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]
    if len(combos) > max_arms:
        raise ValueError(f"{mr.mr_id}: param_space has {len(combos)} combinations, more than {max_arms}")
    return combos


def arm_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


class ParamPolicy:
    def __init__(self, kind: Literal["ucb1", "thompson"] = "ucb1", seed: int = 0, c: float = 1.0):
        if kind not in ("ucb1", "thompson"):
            raise ValueError(f"unknown policy '{kind}'")
        self.kind, self.seed, self.c = kind, seed, c
        self._rng = np.random.default_rng(seed)
        # mr_id -> arm key -> [pulls, reward sum]
        self.stats: dict[str, dict[str, list[float]]] = {}

    def _stats(self, mr: MetamorphicRelation, combos: list[dict]) -> dict[str, list[float]]:
        table = self.stats.setdefault(mr.mr_id, {})
        for combo in combos:
            table.setdefault(arm_key(combo), [0, 0.0])
        return table

    def choose(self, mr: MetamorphicRelation) -> dict:
        """Parameters to run the MR with (only the param_space keys; {} if there is nothing to choose)."""
        combos = param_combinations(mr)
        if len(combos) == 1:
            return dict(combos[0])
        table = self._stats(mr, combos)
        keys = [arm_key(c) for c in combos]
        total = sum(table[k][0] for k in keys)

        if self.kind == "thompson":
            draws = [self._rng.beta(1 + table[k][1], 1 + table[k][0] - table[k][1]) for k in keys]
            return dict(combos[int(np.argmax(draws))])

        untried = [i for i, k in enumerate(keys) if table[k][0] == 0]
        if untried:  # UCB1 plays every arm once first
            return dict(combos[untried[int(self._rng.integers(len(untried)))]])
        ucb = [table[k][1] / table[k][0] + self.c * math.sqrt(2 * math.log(total) / table[k][0]) for k in keys]
        best = max(ucb)
        tied = [i for i, v in enumerate(ucb) if v >= best - 1e-12]
        return dict(combos[tied[int(self._rng.integers(len(tied)))]])

    def update(self, mr: MetamorphicRelation, params: dict, reward: float) -> None:
        if len(param_combinations(mr)) == 1:
            return
        table = self._stats(mr, param_combinations(mr))
        key = arm_key({k: params[k] for k in sorted(mr.transform.param_space)})
        if key not in table:
            raise ValueError(f"{mr.mr_id}: {params} is not a combination in param_space")
        table[key][0] += 1
        table[key][1] += min(1.0, max(0.0, float(reward)))  # the Beta posterior needs rewards in [0, 1]

    def mean_rewards(self, mr_id: str) -> dict[str, float]:
        return {k: (s / n if n else 0.0) for k, (n, s) in self.stats.get(mr_id, {}).items()}

    def state_dict(self) -> dict:
        return {"kind": self.kind, "seed": self.seed, "c": self.c, "rng": self._rng.bit_generator.state, "stats": self.stats}

    @classmethod
    def from_state(cls, state: dict) -> "ParamPolicy":
        policy = cls(state["kind"], state["seed"], state["c"])
        policy._rng.bit_generator.state = state["rng"]
        policy.stats = {mr_id: {k: list(v) for k, v in table.items()} for mr_id, table in state["stats"].items()}
        return policy
