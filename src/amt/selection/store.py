"""Persistence for a selection run.

A run directory holds:
  run.json      what the run was started with (mode, seed, arguments)
  steps.jsonl   one line per step: MR, context, parameters, reward, seed, selector decision, execution result
  state.json    the learned policy state (LinUCB matrices, parameter statistics, RNG states)
  summary.json  evaluation metrics
"""
from __future__ import annotations

import json
from pathlib import Path

from amt.bandit.linucb import DisjointLinUCB
from amt.bandit.param_policy import ParamPolicy


class RunStore:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def steps_path(self) -> Path:
        return self.dir / "steps.jsonl"

    def write_run(self, info: dict) -> None:
        (self.dir / "run.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    def append_step(self, record: dict) -> None:
        with open(self.steps_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def read_steps(self) -> list[dict]:
        if not self.steps_path.exists():
            return []
        with open(self.steps_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def reset(self) -> None:
        """Start a fresh run in this directory (drops steps and state)."""
        for name in ("steps.jsonl", "state.json", "summary.json"):
            (self.dir / name).unlink(missing_ok=True)

    def save_state(self, bandit: DisjointLinUCB, params: ParamPolicy) -> None:
        state = {"bandit": bandit.state_dict(), "params": params.state_dict()}
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.dir / "state.json")  # never leave a half-written state behind

    def load_state(self) -> tuple[DisjointLinUCB, ParamPolicy] | None:
        path = self.dir / "state.json"
        if not path.exists():
            return None
        state = json.loads(path.read_text(encoding="utf-8"))
        return DisjointLinUCB.from_state(state["bandit"]), ParamPolicy.from_state(state["params"])

    def write_summary(self, summary: dict) -> None:
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
