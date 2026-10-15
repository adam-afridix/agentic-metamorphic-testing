"""Disjoint LinUCB (Li et al., 2010): one ridge-regression model per arm, one arm per MR.

For context x, arm a scores  theta_a . x + alpha * sqrt(x' A_a^-1 x)  with
A_a = ridge * I + sum x x'  and  b_a = sum reward * x,  theta_a = A_a^-1 b_a.
Arms are created the first time they are offered, so the pool of MRs may change between rounds
(for example as eligibility changes with the image). Plain NumPy: the dimension is tiny.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmScore:
    mean: float  # theta . x, the estimated reward
    bonus: float  # alpha * sqrt(x' A^-1 x), the exploration term
    pulls: int

    @property
    def ucb(self) -> float:
        return self.mean + self.bonus


class _Arm:
    def __init__(self, dim: int, ridge: float):
        self.A = ridge * np.eye(dim)
        self.b = np.zeros(dim)
        self.pulls = 0


class DisjointLinUCB:
    def __init__(self, dim: int, alpha: float = 1.0, ridge: float = 1.0, intercept: bool = True, seed: int = 0):
        self.context_dim = dim
        self.alpha = alpha
        self.ridge = ridge
        self.intercept = intercept
        self.seed = seed
        self.dim = dim + int(intercept)
        self.arms: dict[str, _Arm] = {}
        self._rng = np.random.default_rng(seed)

    def _x(self, context: np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=float).ravel()
        if x.shape[0] != self.context_dim:
            raise ValueError(f"context has {x.shape[0]} features, expected {self.context_dim}")
        return np.append(x, 1.0) if self.intercept else x

    def _arm(self, arm_id: str) -> _Arm:
        if arm_id not in self.arms:
            self.arms[arm_id] = _Arm(self.dim, self.ridge)
        return self.arms[arm_id]

    def score(self, arm_id: str, context: np.ndarray) -> ArmScore:
        x = self._x(context)
        arm = self._arm(arm_id)
        a_inv = np.linalg.inv(arm.A)
        theta = a_inv @ arm.b
        return ArmScore(float(theta @ x), float(self.alpha * np.sqrt(max(x @ a_inv @ x, 0.0))), arm.pulls)

    def scores(self, context: np.ndarray, arm_ids: list[str]) -> dict[str, ArmScore]:
        return {a: self.score(a, context) for a in arm_ids}

    def select(self, context: np.ndarray, arm_ids: list[str]) -> tuple[str, dict[str, ArmScore]]:
        """Pick the arm with the highest UCB among `arm_ids`; ties are broken at random (seeded)."""
        if not arm_ids:
            raise ValueError("no eligible arms to choose from")
        scores = self.scores(context, arm_ids)
        best = max(s.ucb for s in scores.values())
        tied = [a for a in arm_ids if scores[a].ucb >= best - 1e-12]
        return tied[int(self._rng.integers(len(tied)))], scores

    def update(self, arm_id: str, context: np.ndarray, reward: float) -> None:
        """Only the chosen arm learns; that is what makes the model 'disjoint'."""
        x = self._x(context)
        arm = self._arm(arm_id)
        arm.A += np.outer(x, x)
        arm.b += reward * x
        arm.pulls += 1

    def state_dict(self) -> dict:
        return {
            "context_dim": self.context_dim, "alpha": self.alpha, "ridge": self.ridge,
            "intercept": self.intercept, "seed": self.seed,
            "rng": self._rng.bit_generator.state,
            "arms": {k: {"A": a.A.tolist(), "b": a.b.tolist(), "pulls": a.pulls} for k, a in self.arms.items()},
        }

    @classmethod
    def from_state(cls, state: dict) -> "DisjointLinUCB":
        model = cls(state["context_dim"], state["alpha"], state["ridge"], state["intercept"], state["seed"])
        model._rng.bit_generator.state = state["rng"]
        for arm_id, s in state["arms"].items():
            arm = _Arm(model.dim, model.ridge)
            arm.A, arm.b, arm.pulls = np.array(s["A"]), np.array(s["b"]), s["pulls"]
            model.arms[arm_id] = arm
        return model
