"""End-to-end MR generation: generate -> validate/fix -> drop duplicates -> signatures."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from amt.clustering.cluster import DEFAULT_DUPLICATE_THRESHOLD, Redundancy, find_redundant
from amt.clustering.signature import with_signature
from amt.core.schemas import MetamorphicRelation

from .fixer import improve
from .generator import MRGenerator


@dataclass
class PipelineResult:
    accepted: list[MetamorphicRelation]
    rejected: list[dict]  # raw dicts with status="rejected" and validation.errors
    redundant: list[tuple[MetamorphicRelation, Redundancy]]
    stats: dict = field(default_factory=dict)


def run_pipeline(
    client,
    knowledge: dict,
    seed_mrs: list[MetamorphicRelation],
    n_total: int = 6,
    per_call: int = 3,
    n_examples: int = 3,
    max_fix_iterations: int = 3,
    seed: int = 0,
    include_knowledge: bool = True,
    include_examples: bool = True,
    focus: str | None = None,
    duplicate_threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
    log: Callable[[str], None] = lambda msg: None,
    observer: Callable[..., None] | None = None,
) -> PipelineResult:
    """`observer(event_name, **data)` is called at each stage, in order, for run reports."""
    emit = observer or (lambda event, **data: None)
    started = time.time()
    generator = MRGenerator(client, knowledge, seed_mrs)
    stats = dict(
        generation_calls=0, generated=0, parse_errors=0, schema_invalid=0,
        valid_first_try=0, fixed=0, rejected=0, redundant=0, accepted=0, fix_calls=0,
    )
    validated: list[MetamorphicRelation] = []
    rejected: list[dict] = []
    rounds = -(-n_total // per_call)
    for r in range(rounds):
        names = [m.name for m in validated]
        emit("round_start", round=r + 1, rounds=rounds, per_call=per_call, existing=names)
        batch = generator.generate(
            n=per_call, n_examples=n_examples, existing_names=names,
            include_knowledge=include_knowledge, include_examples=include_examples,
            focus=focus, seed=seed + r,
        )
        stats["generation_calls"] += 1
        emit("batch", round=r + 1, batch=batch)
        if batch.parse_error:
            stats["parse_errors"] += 1
            log(f"round {r + 1}: unusable reply ({batch.parse_error})")
            continue
        log(f"round {r + 1}: {len(batch.candidates)} candidates")
        for cand in batch.candidates:
            stats["generated"] += 1
            stats["schema_invalid"] += cand.mr is None
            emit("candidate", raw=cand.raw, schema_valid=cand.mr is not None)
            out = improve(cand.raw, client, max_fix_iterations, seed=seed + r)
            emit("outcome", original=cand.raw, outcome=out)
            stats["fix_calls"] += out.fix_iterations
            if out.accepted:
                stats["valid_first_try" if out.fix_iterations == 0 else "fixed"] += 1
                validated.append(with_signature(out.mr))
                log(f"  {out.mr.mr_id} {out.mr.name}: accepted after {out.fix_iterations} fix(es)")
            else:
                stats["rejected"] += 1
                rejected.append(out.raw)
                log(f"  {out.raw.get('mr_id')}: rejected ({out.stop_reason})")

    dups = {d.candidate_id: d for d in find_redundant(validated, seed_mrs, duplicate_threshold)}
    accepted = [m for m in validated if m.mr_id not in dups]
    redundant = [(m, dups[m.mr_id]) for m in validated if m.mr_id in dups]
    stats.update(redundant=len(redundant), accepted=len(accepted), seconds=round(time.time() - started, 1))
    for m, d in redundant:
        log(f"  {m.mr_id} dropped: {d.similarity:.2f} similar to {d.duplicate_of}")
    emit("dedupe", accepted=accepted, redundant=redundant)
    return PipelineResult(accepted, rejected, redundant, stats)
