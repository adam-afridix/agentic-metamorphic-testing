"""Evaluation of a selection run: cumulative reward, regret, selection frequency per context, convergence.

All functions take the list of step records written by the loop. Regret needs the simulator's
oracle (`regret` in each record); with a reward provider that has none, those functions raise.
These numbers describe learning against the simulated reward only.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


def _need(steps: list[dict], key: str) -> np.ndarray:
    if not steps or key not in steps[0]:
        raise ValueError(f"steps carry no '{key}'; the reward provider has no oracle to compute it")
    return np.array([s[key] for s in steps], dtype=float)


def cumulative_reward(steps: list[dict]) -> np.ndarray:
    return np.cumsum(_need(steps, "reward"))


def cumulative_regret(steps: list[dict]) -> np.ndarray:
    return np.cumsum(_need(steps, "regret"))


def selection_frequency_by_context(steps: list[dict]) -> dict[str, dict[str, float]]:
    """context bucket -> {mr_id: share of the steps in that bucket that chose it}."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for s in steps:
        counts[s["bucket"]][s["mr_id"]] += 1
    return {
        bucket: {mr: n / sum(c.values()) for mr, n in c.most_common()}
        for bucket, c in sorted(counts.items())
    }


def optimal_choice_rate(steps: list[dict], window: int | None = None) -> float:
    """Share of steps (the last `window`, if given) that chose the oracle's best MR."""
    chosen = steps[-window:] if window else steps
    return float(np.mean([s["mr_id"] == s["best_mr_id"] for s in chosen])) if chosen else float("nan")


def convergence_step(steps: list[dict], window: int = 50, tolerance: float = 0.1) -> int | None:
    """First step from which the average regret per step, over every `window`-step stretch, stays at or below tolerance.

    Returns the step number (as recorded) at the end of the first such stretch, or None if the run never settles.
    """
    regret = _need(steps, "regret")
    if len(regret) < window:
        return None
    rolling = np.convolve(regret, np.ones(window) / window, mode="valid")  # rolling[i] ends at index i + window - 1
    above = np.nonzero(rolling > tolerance)[0]
    first = 0 if len(above) == 0 else int(above[-1]) + 1
    if first >= len(rolling):
        return None
    return int(steps[first + window - 1]["step"])


def summarize(steps: list[dict], window: int = 50, tolerance: float = 0.1) -> dict:
    out = {
        "steps": len(steps),
        "total_reward": float(cumulative_reward(steps)[-1]) if steps else 0.0,
        "mean_reward": float(np.mean([s["reward"] for s in steps])) if steps else 0.0,
        "selection_frequency_by_context": selection_frequency_by_context(steps),
    }
    if steps and "regret" in steps[0]:
        out.update(
            total_regret=float(cumulative_regret(steps)[-1]),
            mean_regret=float(np.mean([s["regret"] for s in steps])),
            mean_regret_last_window=float(np.mean([s["regret"] for s in steps[-window:]])),
            optimal_choice_rate_last_window=optimal_choice_rate(steps, window),
            convergence_step=convergence_step(steps, window, tolerance),
            convergence_rule=f"average regret per step <= {tolerance} over every {window}-step window from then on",
        )
    return out
