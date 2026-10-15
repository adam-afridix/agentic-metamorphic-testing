"""Assemble the pool of MRs the bandit chooses from."""
from __future__ import annotations

import json
from pathlib import Path

from amt.core.schemas import MetamorphicRelation
from amt.generation.validator import validate_mr


def load_pool(
    predefined: list[MetamorphicRelation], generated_path: str | Path | None = None
) -> tuple[list[MetamorphicRelation], list[dict]]:
    """Predefined MRs plus generated ones that still pass today's validator.

    Generated MRs are re-validated because a file written by an older run may predate newer checks.
    Returns (pool, dropped) where dropped lists {mr_id, errors} for generated MRs that were left out.
    """
    pool = [m for m in predefined if m.status == "validated"]
    dropped: list[dict] = []
    if generated_path:
        for raw in json.loads(Path(generated_path).read_text(encoding="utf-8")):
            mr = MetamorphicRelation.model_validate(raw)
            report = validate_mr(mr)
            if mr.status == "validated" and report.ok:
                pool.append(mr)
            else:
                dropped.append({"mr_id": mr.mr_id, "errors": report.errors or [f"status is '{mr.status}'"]})
    ids = [m.mr_id for m in pool]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate mr_id in the MR pool")
    return pool, dropped
