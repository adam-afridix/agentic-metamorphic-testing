"""The selection loop: context -> eligible MRs -> choose MR and parameters -> execute -> reward -> learn.

Modes:
  bandit  LinUCB picks the MR, the parameter policy picks its parameters, both learn from the reward.
  hybrid  LinUCB shortlists, Qwen (with RAG) picks from the shortlist; both policies still learn.
  random  uniform over eligible MRs and parameter values, nothing learns. A baseline to compare against.

Execution is optional: with the simulated reward the MR need not run, but when `execute` is given
the real MR is run on the image and its ExecutionResult is stored with the step.
"""
from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from amt.bandit.context import FEATURE_NAMES, ContextFeatures
from amt.bandit.eligibility import eligible_mrs
from amt.bandit.linucb import DisjointLinUCB
from amt.bandit.param_policy import ParamPolicy, param_combinations
from amt.bandit.reward import RewardProvider
from amt.core.schemas import ExecutionResult, MetamorphicRelation

Mode = Literal["bandit", "hybrid", "random"]
ExecuteFn = Callable[[MetamorphicRelation, dict, str], ExecutionResult]


class NoEligibleMR(ValueError):
    pass


class SelectionLoop:
    def __init__(
        self,
        mrs: list[MetamorphicRelation],
        reward: RewardProvider,
        mode: Mode = "bandit",
        seed: int = 0,
        bandit: DisjointLinUCB | None = None,
        param_policy: ParamPolicy | None = None,
        selector=None,
        execute: ExecuteFn | None = None,
    ):
        if mode not in ("bandit", "hybrid", "random"):
            raise ValueError(f"unknown mode '{mode}'")
        if mode == "hybrid" and selector is None:
            raise ValueError("hybrid mode needs a selector")
        self.mrs = {m.mr_id: m for m in mrs}
        self.reward, self.mode, self.seed, self.selector, self.execute = reward, mode, seed, selector, execute
        self.bandit = bandit or DisjointLinUCB(dim=len(FEATURE_NAMES), seed=seed)
        self.params = param_policy or ParamPolicy(seed=seed)
        self._random = np.random.default_rng([seed, 99])

    def pick_image(self, step: int, image_ids: list[str]) -> str:
        """Image for a step; depends only on (seed, step), so a resumed run continues the same sequence."""
        return image_ids[int(np.random.default_rng([self.seed, 7, step]).integers(len(image_ids)))]

    def step(self, step: int, image_id: str, ctx: ContextFeatures) -> dict:
        eligible = eligible_mrs(list(self.mrs.values()), ctx)
        if not eligible:
            raise NoEligibleMR(f"no eligible MR for image {image_id}")
        ids = [m.mr_id for m in eligible]
        x = ctx.vector()
        selection = scores = None

        if self.mode == "random":
            mr = eligible[int(self._random.integers(len(eligible)))]
            combos = param_combinations(mr)
            params = dict(combos[int(self._random.integers(len(combos)))])
        else:
            if self.mode == "bandit":
                arm, scores = self.bandit.select(x, ids)
            else:
                scores = self.bandit.scores(x, ids)
                selection = self.selector.select(ctx, eligible, scores, seed=self.seed + step)
                arm = selection.mr_id
            mr = self.mrs[arm]
            params = self.params.choose(mr)

        result = self.execute(mr, params, image_id) if self.execute else None
        reward = self.reward.reward(mr, params, ctx, step, result)
        if self.mode != "random":
            self.bandit.update(mr.mr_id, x, reward)
            self.params.update(mr, params, reward)

        record = {
            "step": step, "image_id": image_id, "mode": self.mode, "seed": self.seed,
            "bucket": ctx.bucket(), "context": ctx.to_dict(), "eligible": ids,
            "mr_id": mr.mr_id, "params": params,
            "selection": selection.to_dict() if selection else None,
            "score": ({"mean": scores[mr.mr_id].mean, "bonus": scores[mr.mr_id].bonus, "pulls": scores[mr.mr_id].pulls}
                      if scores else None),
            "reward": reward,
            "execution": result.model_dump() if result else None,
        }
        if hasattr(self.reward, "best_expected"):  # the simulator can say what the best choice would have been
            best_id = max(ids, key=lambda i: self.reward.best_expected(self.mrs[i], ctx))
            best = self.reward.best_expected(self.mrs[best_id], ctx)
            expected = self.reward.expected(mr, params, ctx)
            record.update(expected=expected, best_mr_id=best_id, best_expected=best, regret=best - expected)
        return record

    def run(self, n_steps, image_ids, contexts, store=None, start_step=0, log=None, save_every=50) -> list[dict]:
        records, skipped = [], 0
        for t in range(start_step, start_step + n_steps):
            image_id = self.pick_image(t, image_ids)
            try:
                rec = self.step(t, image_id, contexts[image_id])
            except NoEligibleMR:
                skipped += 1
                continue
            records.append(rec)
            if store:
                store.append_step(rec)
                if (t + 1 - start_step) % save_every == 0:
                    store.save_state(self.bandit, self.params)
            if log and (t + 1 - start_step) % max(1, n_steps // 10) == 0:
                log(f"[{self.mode}] step {t + 1}/{start_step + n_steps}")
        if store:
            store.save_state(self.bandit, self.params)
        if skipped and log:
            log(f"[{self.mode}] skipped {skipped} steps with no eligible MR")
        return records
