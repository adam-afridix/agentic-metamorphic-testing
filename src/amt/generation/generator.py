"""Generate MR candidates with Qwen and parse the reply into schema objects.

Entries that fail schema parsing are kept as raw dicts with their errors, so the quality loop
(validator + fixer) can still try to repair them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from amt.core.schemas import GeneratorInfo, MetamorphicRelation

from .llm_client import OllamaClient
from .prompts import TEMPLATE_ID, build_generation_messages

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str):
    """Parse the first JSON value in an LLM reply (handles code fences and surrounding prose)."""
    text = text.strip()
    for candidate in [text] + _FENCE.findall(text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found in the LLM reply")


def next_mr_id(counter: int) -> str:
    return f"MR-GEN-{counter:04d}"


def entries_from_payload(payload) -> list[dict]:
    """Accept {"mrs": [...]}, a bare list, or a single MR object."""
    if isinstance(payload, dict) and isinstance(payload.get("mrs"), list):
        entries = payload["mrs"]
    elif isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = [payload]
    else:
        raise ValueError("JSON reply is not an object or a list")
    return [e for e in entries if isinstance(e, dict)]


def stamp(raw: dict, mr_id: str, model: str, template: str, iteration: int = 1) -> dict:
    """Overwrite pipeline-owned fields, whatever the LLM wrote there."""
    out = dict(raw)
    out.update(
        mr_id=mr_id,
        source="llm_generated",
        status="candidate",
        generator=GeneratorInfo(model=model, prompt_template=template, iteration=iteration).model_dump(),
    )
    for k in ("validation", "signature", "origin"):
        out.pop(k, None)
    return out


@dataclass
class RawCandidate:
    raw: dict
    mr: MetamorphicRelation | None
    schema_errors: list[str] = field(default_factory=list)


@dataclass
class GenerationBatch:
    candidates: list[RawCandidate]
    reply: str
    parse_error: str | None = None


def schema_error_messages(e: ValidationError) -> list[str]:
    return [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]


def parse_reply(reply: str, model: str, start_counter: int = 1, template: str = TEMPLATE_ID) -> GenerationBatch:
    try:
        entries = entries_from_payload(extract_json(reply))
    except ValueError as e:
        return GenerationBatch([], reply, parse_error=str(e))
    candidates = []
    for i, entry in enumerate(entries):
        raw = stamp(entry, next_mr_id(start_counter + i), model, template)
        try:
            candidates.append(RawCandidate(raw, MetamorphicRelation.model_validate(raw)))
        except ValidationError as e:
            candidates.append(RawCandidate(raw, None, schema_error_messages(e)))
    return GenerationBatch(candidates, reply)


class MRGenerator:
    def __init__(self, client: OllamaClient, knowledge: dict, seed_mrs: list[MetamorphicRelation]):
        self.client = client
        self.knowledge = knowledge
        self.seed_mrs = seed_mrs
        self.counter = 1

    def generate(
        self,
        n: int = 3,
        n_examples: int = 3,
        existing_names: list[str] | None = None,
        include_knowledge: bool = True,
        include_examples: bool = True,
        focus: str | None = None,
        seed: int = 0,
    ) -> GenerationBatch:
        names = list(existing_names or []) + [m.name for m in self.seed_mrs]
        messages = build_generation_messages(
            self.knowledge, self.seed_mrs, n, n_examples, names, include_knowledge, include_examples, focus, seed
        )
        reply = self.client.chat(messages, json_mode=True, seed=seed)
        batch = parse_reply(reply, self.client.model, self.counter)
        self.counter += len(batch.candidates)
        return batch
