"""Observers that turn pipeline callbacks into report events, in the order the callbacks fire."""
from __future__ import annotations

import json
from typing import Callable

from amt.generation.validator import validate_raw

from . import helpers as rh
from .events import Badge, Table


def _check_rows(report) -> list[list]:
    def row(label: str, errors: list[str]) -> list:
        return [label, Badge("ok", "good") if not errors else Badge(f"{len(errors)} problem(s)", "bad"), "; ".join(errors)]

    return [
        row("Well formed (syntax)", report.syntax_errors),
        row("Image change runs (executable)", report.executable_errors),
        row("Honest about moving objects (frame condition)", report.frame_errors),
    ]


def generation_observer(run) -> Callable[..., None]:
    """Observer for amt.generation.pipeline.run_pipeline: logs rounds, candidates, repairs and outcomes."""

    def observe(event: str, **d) -> None:
        if event == "round_start":
            run.group(f"Round {d['round']} of {d['rounds']}")
            run.info(
                f"Asking Qwen for {d['per_call']} new MRs",
                "The prompt contains the VisDrone facts, the list of image changes the code can really perform, the rules for each relation type, "
                "and a few existing MRs as examples. The full prompt and Qwen's answer are in the next card.",
                facts={"names already used (avoided)": ", ".join(d["existing"]) or "none yet"},
            )
        elif event == "batch":
            batch = d["batch"]
            if batch.parse_error:
                run.error("Qwen's answer could not be read", f"The reply was not usable JSON: {batch.parse_error}")
            else:
                run.info(f"Qwen proposed {len(batch.candidates)} candidate MRs", "Names: " + ", ".join(c.raw.get("name", "?") for c in batch.candidates))
        elif event == "candidate":
            raw = d["raw"]
            _, report = validate_raw(raw)
            tr = raw.get("transform") or {}
            facts = {"MR id": raw.get("mr_id"), "image change": tr.get("type"), "allowed values": json.dumps(tr.get("param_space")),
                     "relation": (raw.get("relation") or {}).get("type")}
            table = Table(["Check", "Result", "Details"], _check_rows(report))
            name = raw.get("name")
            if report.ok:
                run.success(f"Checking “{name}”: passes first time", "No problems found, so no repair is needed.", facts=facts, tables=[table])
            else:
                run.info(f"Checking “{name}”: {report.rank} problem(s) found", "These problems are sent back to Qwen for repair (next card).", facts=facts, tables=[table])
        elif event == "outcome":
            out = d["outcome"]
            facts = {"problems at each attempt": " → ".join(str(r) for r in out.rank_history), "repair attempts": out.fix_iterations, "why it stopped": out.stop_reason}
            if out.accepted:
                run.success(
                    f"“{out.mr.name}” accepted" + (f" after {out.fix_iterations} repair(s)" if out.fix_iterations else ""),
                    "It passes every check and joins the candidate pool.", facts=facts, tables=[rh.mr_table([out.mr])],
                )
            else:
                run.warn(
                    f"“{out.raw.get('name')}” rejected", "Qwen could not repair it, so it is discarded. The problems that remained are listed below.",
                    facts=facts, tables=[Table(["Remaining problems"], [[e] for e in out.report.errors])],
                )
        elif event == "dedupe":
            run.group("")
            if d["redundant"]:
                run.warn(
                    f"{len(d['redundant'])} near-duplicate(s) dropped", "A new MR that is almost identical to an existing one adds nothing. These were removed.",
                    tables=[Table(["Dropped", "Too similar to", "Similarity"], [[f"{m.mr_id} {m.name}", r.duplicate_of, round(r.similarity, 2)] for m, r in d["redundant"]])],
                )
            else:
                run.success("No duplicates", "None of the accepted MRs is a near-copy of an existing one (similarity stays under 0.90).")

    return observe
