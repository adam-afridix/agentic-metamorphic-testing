"""Quality-aware improvement loop: validate, ask the LLM to fix, re-validate.

Stops when the MR passes (rank 0), the iteration limit is reached, or a fix does not improve the
quality rank (as in Canizares et al.). A candidate that still fails is marked "rejected".
"""
from __future__ import annotations

from dataclasses import dataclass, field

from amt.core.schemas import MetamorphicRelation

from .generator import RawCandidate, entries_from_payload, extract_json, stamp
from .llm_client import LLMError
from .prompts import FIX_TEMPLATE_ID, build_fix_messages
from .validator import QualityReport, to_validation_report, validate_raw


@dataclass
class FixOutcome:
    raw: dict
    mr: MetamorphicRelation | None  # set only when the final MR passes every check
    report: QualityReport
    fix_iterations: int
    rank_history: list[int] = field(default_factory=list)
    stop_reason: str = ""

    @property
    def accepted(self) -> bool:
        return self.mr is not None


def _finalize(raw: dict, report: QualityReport, iterations: int, history: list[int], reason: str) -> FixOutcome:
    final = {**raw, "validation": to_validation_report(report, iterations).model_dump()}
    if report.ok:
        final["status"] = "validated"
        return FixOutcome(final, MetamorphicRelation.model_validate(final), report, iterations, history, reason)
    final["status"] = "rejected"
    return FixOutcome(final, None, report, iterations, history, reason)


def improve(raw: dict, client, max_iterations: int = 3, seed: int | None = None) -> FixOutcome:
    """Validate `raw` and, while it fails, let the LLM repair it."""
    _, report = validate_raw(raw)
    history = [report.rank]
    iterations = 0
    reason = "passed validation" if report.ok else ""
    while not report.ok:
        if iterations >= max_iterations:
            reason = f"reached max_iterations={max_iterations}"
            break
        iterations += 1
        try:
            reply = client.chat(build_fix_messages(raw, report.errors), json_mode=True, temperature=0.2, seed=seed)
            entries = entries_from_payload(extract_json(reply))
            if not entries:
                raise ValueError("reply contained no MR")
        except (LLMError, ValueError) as e:
            reason = f"fixer failed: {e}"
            break
        generator = raw.get("generator") or {}
        candidate = stamp(
            entries[0],
            raw["mr_id"],
            generator.get("model", getattr(client, "model", "unknown")),
            generator.get("prompt_template", FIX_TEMPLATE_ID),
            iteration=generator.get("iteration", 1) + 1,
        )
        _, new_report = validate_raw(candidate)
        history.append(new_report.rank)
        if new_report.rank >= report.rank:
            reason = "fix did not improve quality"
            break
        raw, report = candidate, new_report
        if report.ok:
            reason = "fixed"
    return _finalize(raw, report, iterations, history, reason)


def process_candidate(cand: RawCandidate, client, max_iterations: int = 3, seed: int | None = None) -> FixOutcome:
    return improve(cand.raw, client, max_iterations, seed)
