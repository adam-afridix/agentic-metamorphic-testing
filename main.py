#!/usr/bin/env python3
"""Generate and select VisDrone MRs, and optionally execute the selected image edits."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import TextIO
from sqlite3 import Error as SQLiteError

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amt.mr_generation.model_io import trace_image, trace_models, trace_progress, trace_result
from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.attempt_memory import AttemptMemory, scene_features
from amt.mr_generation.prompt_builder import GENERATOR_GOALS, image_context
from amt.mr_generation.records import GenerationResult, SelectionDecision
from amt.mr_generation.reference_documents import MRReferences, load_references
from amt.mr_generation.selection import build_selection_messages, prepare_candidates, selection_record
from amt.mr_generation.visdrone_test_loader import TestImage, iter_test_images


ARTIFACT_PATH_FIELDS = {"source_path", "follow_up_path", "image_path", "label_path", "mask_path"}
DETECTOR_BATCH_SIZE = 3


@dataclass(frozen=True)
class ImageBatch:
    images: tuple[TestImage, ...]
    reset_outputs: bool
    prior_image_ids: frozenset[str] = frozenset()
    goal_offset: int = 0

    @property
    def image_ids(self) -> set[str]:
        return {image.image_id for image in self.images}


def unverified_status(settings: dict) -> str:
    return "unverified" if settings.get("automatic_recovery", {}).get("enabled") else "needs_review"


def saved_artifact_path(value: str) -> Path:
    """Resolve repo-relative records and recognize old paths from another mount."""
    path = Path(value)
    windows_path = PureWindowsPath(value)
    posix_path = PurePosixPath(value)
    if not (windows_path.is_absolute() or posix_path.is_absolute()):
        return PROJECT_ROOT.joinpath(*windows_path.parts)
    parts = windows_path.parts if windows_path.is_absolute() else posix_path.parts
    for index in range(len(parts) - 2, -1, -1):
        if parts[index].casefold() == PROJECT_ROOT.name.casefold():
            relative_parts = parts[index + 1:]
            if ".." not in relative_parts:
                relocated = PROJECT_ROOT.joinpath(*relative_parts)
                if relocated.exists() or not (path.is_absolute() and path.exists()):
                    return relocated
                break
    return path


def portable_artifact_path(value: str) -> str:
    path = saved_artifact_path(value)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return value


def read_completed(path: Path, statuses: set[str]) -> dict[str, dict]:
    if "needs_review" in statuses:
        statuses = statuses | {"unverified"}
    completed = {}
    if path.exists():
        with path.open(encoding="utf-8") as previous:
            for line in previous:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(record, dict) and isinstance(record.get("status"), str)
                        and record["status"] in statuses and isinstance(record.get("image_id"), str)):
                    completed[record["image_id"]] = record
    return completed


def write_record(output: TextIO, record: dict, *, trace_stage: str | None = None) -> None:
    record = {key: portable_artifact_path(value) if key in ARTIFACT_PATH_FIELDS and isinstance(value, str) else value
              for key, value in record.items()}
    output.write(json.dumps(record, ensure_ascii=False) + "\n")
    output.flush()
    if trace_stage:
        artifacts = {field: saved_artifact_path(record[field]) for field in ("image_path", "label_path", "mask_path")
                     if record.get(field) and record.get("status") in {"edited", "executed", "ready"}}
        trace_result(trace_stage, record, artifacts=artifacts)


def retain_other_batches(path: Path, batch: ImageBatch | None, statuses: set[str]) -> dict[str, dict]:
    if batch is None or batch.reset_outputs:
        return {}
    ids = batch.image_ids
    return {key: record for key, record in read_completed(path, statuses).items() if key not in ids}


def publish_records(path: Path, records) -> None:
    with TemporaryDirectory(prefix=".snapshot-", dir=path.parent) as temp:
        staged = Path(temp) / "records.tmp"
        with staged.open("w", encoding="utf-8") as output:
            for record in records:
                write_record(output, record)
        staged.replace(path)


def pool_digest(record: dict) -> str:
    canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def mask_input_digest(image: TestImage, mr: dict, settings: dict) -> str:
    return pool_digest({"mask_strategy": 2, "base": image_edit_input_digest(image, mr, settings)})


def mask_is_current(image: TestImage, mr: dict, settings: dict, record: dict | None) -> bool:
    return (record is not None and isinstance(record.get("mask_path"), str)
            and saved_artifact_path(record["mask_path"]).is_file()
            and record.get("input_sha256") == mask_input_digest(image, mr, settings))


def flux_input_digest(image: TestImage, mr: dict, mask_path: Path, settings: dict) -> str:
    return pool_digest({"source_sha256": hashlib.sha256(image.image_path.read_bytes()).hexdigest(),
                        "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
                        "mr": mr, "settings": settings, "prompt_strategy": 2})


def image_edit_input_digest(image: TestImage, mr: dict, settings: dict) -> str:
    return pool_digest({"source_sha256": hashlib.sha256(image.image_path.read_bytes()).hexdigest(),
                        "instances": image.instances, "mr": mr, "settings": settings})


def artifacts_are_current(record: dict | None, digest: str | None, *path_fields: str) -> bool:
    return (digest is not None and record is not None and record.get("input_sha256") == digest
            and all(isinstance(record.get(field), str) and saved_artifact_path(record[field]).is_file()
                    for field in path_fields))


def detector_pair_digest(image: TestImage, edit: dict, edit_digest: str, follow_up_digest: str) -> str:
    evidence = {"edit_input_sha256": edit_digest, "follow_up_sha256": follow_up_digest,
                "source_instances": image.instances}
    if "label_path" in edit:
        evidence.update(label_sha256=hashlib.sha256(saved_artifact_path(edit["label_path"]).read_bytes()).hexdigest(),
                        annotations=edit.get("annotations"), review_status=edit.get("review_status"),
                        review_reasons=edit.get("review_reasons"))
    return pool_digest(evidence)


def memory_edit_path(memory: AttemptMemory | None, image: TestImage, mr: dict, record: dict,
                     path: Path) -> Path:
    if memory is None:
        return path
    record["memory_attempt_id"] = memory.start_edit(
        image.image_id, record["iteration"], mr, portable_artifact_path(str(image.image_path)), scene_features(image, mr),
    )
    return path.with_stem(f"{path.stem}-A{record['memory_attempt_id']}")


def finish_memory_edit(memory: AttemptMemory | None, image: TestImage, record: dict) -> None:
    if memory is None or "memory_attempt_id" not in record:
        return
    follow_up_path, pair_digest = None, None
    if record["status"] in {"edited", "executed"}:
        follow_up = saved_artifact_path(record["image_path"])
        follow_up_path = portable_artifact_path(str(follow_up))
        pair_digest = detector_pair_digest(
            image, record, record["input_sha256"], hashlib.sha256(follow_up.read_bytes()).hexdigest(),
        )
    memory.finish_edit(record["memory_attempt_id"], record, follow_up_path, pair_digest)


def observe_memory_edit(memory: AttemptMemory, image: TestImage, mr: dict, edit: dict,
                        iteration: int, pair_digest: str) -> int:
    return memory.observe_edit(image, iteration, mr, edit, portable_artifact_path(str(image.image_path)),
                               portable_artifact_path(edit["image_path"]), pair_digest)


def validate_saved_edits(dataset_root: Path, selection_path: Path, settings: dict, *,
                         check: str, iteration: int, limit: int | None, overwrite: bool,
                         verdicts: dict[str, str], memory: AttemptMemory | None = None,
                         only_image: TestImage | None = None, retry_uncertain: bool = False,
                         batch: ImageBatch | None = None) -> int:
    from amt.mr_generation.scenario_alignment import encode_image, mask_bounds_normalized, scenario_messages

    configuration = settings[check]
    manipulation = check == "manipulation_verification"
    if manipulation:
        from amt.mr_generation.manipulation_verification import (
            COHERENCE_PROMPT, DIFFERENCE_PROMPT, edit_context, focus_edit_region, verify_manipulation,
        )

    clip = None
    if check == "clip_validation":
        from amt.mr_generation.clip_validation import ClipVerifier

        clip = ClipVerifier(configuration, PROJECT_ROOT)
    else:
        edge = configuration["max_image_edge_px"]
        if type(edge) is not int or edge <= 0:
            raise ValueError(f"{check}.max_image_edge_px must be a positive integer")
        validator = OllamaStages(host=settings["ollama_host"], timeout_s=settings["timeout_s"],
                                 model=configuration["model"], num_ctx=configuration["num_ctx"],
                                 show_model_output=settings.get("show_model_output", False))
    if not selection_path.is_file():
        raise FileNotFoundError(f"No saved selection file at {selection_path}")
    selections = read_completed(selection_path, {"selected", "no_selection"})
    edits = {
        "flux_masked_edit": read_completed(selection_path.with_suffix(".flux.jsonl"), {"edited"}),
    }
    if check == "scenario_alignment":
        edits["code_image"] = read_completed(selection_path.with_suffix(".code.jsonl"), {"executed"})
    if "instruct" in settings:
        edits["instruct_edit"] = read_completed(selection_path.with_suffix(".instruct.jsonl"), {"edited"})
    path = selection_path.with_suffix(f".{check.replace('_', '-')}.jsonl")
    previous = {} if overwrite else read_completed(path, {"pass", "fail", "needs_review"})
    uncertain_status = unverified_status(settings) if retry_uncertain else "needs_review"
    counts = dict.fromkeys(("pass", "fail", uncertain_status, "error", "cached", "missing_or_stale_edit"), 0)
    attempted = 0
    images = batch.images if batch else ((only_image,) if only_image is not None else iter_test_images(dataset_root))
    with path.open("w" if overwrite else "a", encoding="utf-8") as output:
        for image in images:
            if limit is not None and attempted >= limit:
                break
            selection = selections.get(image.image_id, {})
            mr = selection.get("selected_mr") or {}
            mr_type = mr.get("type")
            if mr_type not in edits:
                if mr:
                    trace_result(check.replace("_", " ") + " result",
                                 {"image_id": image.image_id, "mr_id": mr["mr_id"], "status": "not_applicable",
                                  "mr_type": mr_type})
                continue
            edit = edits[mr_type].get(image.image_id)
            if edit is None or edit.get("mr_id") != mr["mr_id"]:
                trace_result(check.replace("_", " ") + " result",
                             {"image_id": image.image_id, "mr_id": mr["mr_id"], "status": "skipped",
                              "reason": "Missing saved edit for the selected MR"})
                counts["missing_or_stale_edit"] += 1
                continue
            record = {"image_id": image.image_id, "mr_id": mr["mr_id"], "iteration": iteration,
                      "source_path": str(image.image_path), "follow_up_path": edit.get("image_path"),
                      "model": configuration["model"], "settings": configuration}
            attempt_id = None
            try:
                mask = None
                if mr_type == "flux_masked_edit":
                    mask = saved_artifact_path(edit["mask_path"])
                    if not mask.is_file():
                        counts["missing_or_stale_edit"] += 1
                        continue
                    edit_digest = flux_input_digest(image, mr, mask, settings["flux"])
                else:
                    edit_settings = settings["code_image" if mr_type == "code_image" else "instruct"]
                    edit_digest = image_edit_input_digest(image, mr, edit_settings)
                fields = ("image_path", "label_path") if mr_type == "code_image" else ("image_path",)
                if not artifacts_are_current(edit, edit_digest, *fields):
                    counts["missing_or_stale_edit"] += 1
                    continue
                follow_up = saved_artifact_path(edit["image_path"])
                messages = None
                if clip is None:
                    mask_bounds = mask_bounds_normalized(mask, (image.width, image.height)) if mask else None
                    if manipulation:
                        context = edit_context(image, mr, mask_bounds)
                        messages = {"context": context, "prompts": [DIFFERENCE_PROMPT, COHERENCE_PROMPT]}
                    else:
                        messages = scenario_messages(mr, mask_bounds)
                follow_up_digest = hashlib.sha256(follow_up.read_bytes()).hexdigest()
                evidence = {"edit_input_sha256": edit_digest, "follow_up_sha256": follow_up_digest,
                            "messages": messages, "settings": configuration}
                if retry_uncertain and clip is None:
                    evidence["uncertainty_retry"] = "focus_local_edit" if manipulation else True
                if memory is not None or check in {"scenario_alignment", "manipulation_verification"}:
                    pair_digest = detector_pair_digest(image, edit, edit_digest, follow_up_digest)
                if memory is not None:
                    attempt_id = observe_memory_edit(memory, image, mr, edit, iteration, pair_digest)
                if check in {"scenario_alignment", "manipulation_verification"}:
                    evidence["detector_pair_sha256"] = pair_digest
                    record["detector_pair_sha256"] = pair_digest
                digest = pool_digest(evidence)
                if previous.get(image.image_id, {}).get("input_sha256") == digest:
                    cached = {**previous[image.image_id], "trace_source": "cache"}
                    if cached["status"] in {"needs_review", "unverified"}:
                        cached["status"] = uncertain_status
                    trace_result(check.replace("_", " ") + " result", cached)
                    counts["cached"] += 1
                    verdicts[image.image_id] = cached["status"]
                    if attempt_id is not None:
                        memory.validation(attempt_id, check, cached)
                    continue
                record["input_sha256"] = digest
                trace_image(image.image_id, image.image_path)
                if settings.get("show_model_output"):
                    print(f"\n=== {image.image_id} · {check.replace('_', ' ')} ===", flush=True)
                if clip is not None:
                    record.update(clip.assess(image.image_path, follow_up, mr, mask))
                    if settings.get("show_model_output"):
                        print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
                else:
                    source_encoded = encode_image(image.image_path, edge)
                    follow_up_encoded = encode_image(follow_up, edge)
                    if manipulation:
                        record["requested_edit"] = context
                        record.update(verify_manipulation(validator, source_encoded, follow_up_encoded, context))
                        uncertain = record["status"] == "needs_review"
                        missed_local_change = mask and record.get("requested_effect") == "missing" and not record.get("changes")
                        if retry_uncertain and (uncertain or missed_local_change):
                            reason = record["reason"]
                            focused = {**context, "verification_focus": reason}
                            if mask:
                                crop, focused = focus_edit_region(image, mask, focused)
                                source_encoded = encode_image(image.image_path, edge, crop)
                                follow_up_encoded = encode_image(follow_up, edge, crop)
                                record["verification_crop_xyxy"] = crop
                            record.update(verify_manipulation(validator, source_encoded, follow_up_encoded, focused))
                            record["initial_uncertainty"] = reason
                    else:
                        decision = validator.assess_scenario_alignment(
                            messages, source_image=source_encoded, follow_up_image=follow_up_encoded,
                        )
                        if retry_uncertain and decision.scenario_alignment == "needs_review":
                            record["initial_uncertainty"] = decision.reason
                            decision = validator.assess_scenario_alignment([
                                *messages,
                                {"role": "user", "content": "Reassess with particular attention to persistent "
                                 "features that resolve this uncertainty: " + decision.reason},
                            ], source_image=source_encoded, follow_up_image=follow_up_encoded)
                        record.update(status=decision.scenario_alignment, **decision.model_dump())
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                record.update(status="error", error_type=type(exc).__name__, reason=str(exc))
                # A service failure affects subsequent pairs too. Leave those pairs for a retry.
                if isinstance(exc, RuntimeError):
                    counts["error"] += 1
                    write_record(output, record, trace_stage=check.replace("_", " ") + " result")
                    if attempt_id is not None:
                        memory.validation(attempt_id, check, record)
                    break
            if record["status"] == "needs_review":
                record["status"] = uncertain_status
            counts[record["status"]] += 1
            attempted += 1
            write_record(output, record, trace_stage=check.replace("_", " ") + " result")
            if attempt_id is not None:
                memory.validation(attempt_id, check, record)
            if record["status"] != "error":
                verdicts[image.image_id] = record["status"]
    print({check: counts, "output": str(path)})
    return 1 if counts["error"] else 0


def validate_saved_logic(selection_path: Path, settings: dict, *, iteration: int, limit: int | None,
                         overwrite: bool, verdicts: dict[str, str], memory: AttemptMemory | None = None,
                         retry_uncertain: bool = False, require_edit: bool = False,
                         batch: ImageBatch | None = None) -> int:
    from amt.mr_generation.logical_alignment import (
        JUDGE_PROMPT, SAMPLE_PROMPT, assess_logical_alignment, validate_sampling_settings,
    )

    configuration = settings["logical_alignment"]
    validate_sampling_settings(configuration)
    validator = OllamaStages(host=settings["ollama_host"], timeout_s=settings["timeout_s"],
                             model=configuration["model"], num_ctx=configuration["num_ctx"],
                             show_model_output=settings.get("show_model_output", False))
    if not selection_path.is_file():
        raise FileNotFoundError(f"No saved selection file at {selection_path}")
    selections = read_completed(selection_path, {"selected", "no_selection"})
    if batch:
        ids = batch.image_ids
        selections = {key: record for key, record in selections.items() if key in ids}
    path = selection_path.with_suffix(".logical-alignment.jsonl")
    previous = {} if overwrite else read_completed(path, {"pass", "fail", "needs_review"})
    counts = dict.fromkeys(("pass", "fail", unverified_status(settings), "error", "cached"), 0)
    edits = {kind: read_completed(selection_path.with_suffix(f".{stage}.jsonl"), {status})
             for kind, stage, status in (("code_image", "code", "executed"),
                                         ("flux_masked_edit", "flux", "edited"),
                                         ("instruct_edit", "instruct", "edited"))} if require_edit else {}
    attempted = 0
    with path.open("w" if overwrite else "a", encoding="utf-8") as output:
        for image_id, selection in selections.items():
            if limit is not None and attempted >= limit:
                break
            mr = selection.get("selected_mr")
            if not mr:
                continue
            if require_edit:
                edit = edits.get(mr["type"], {}).get(image_id, {})
                if (edit.get("mr_id") != mr["mr_id"] or not edit.get("image_path")
                        or not saved_artifact_path(edit["image_path"]).is_file()):
                    trace_result("Logical alignment result", {"image_id": image_id, "mr_id": mr["mr_id"],
                                 "status": "skipped", "reason": "No edited pair was produced for this MR"})
                    continue
            evidence = {"mr": mr, "settings": configuration, "prompts": [SAMPLE_PROMPT, JUDGE_PROMPT]}
            if retry_uncertain:
                evidence["uncertainty_retry"] = True
            digest = pool_digest(evidence)
            cached = previous.get(image_id, {})
            if cached.get("input_sha256") == digest:
                if cached["status"] in {"needs_review", "unverified"}:
                    cached = {**cached, "status": unverified_status(settings)}
                trace_result("Logical alignment result", {**cached, "trace_source": "cache"})
                counts["cached"] += 1
                verdicts[image_id] = cached["status"]
                if memory is not None:
                    memory.logical(image_id, iteration, mr, selection.get("source_path"), cached)
                continue
            record = {"image_id": image_id, "mr_id": mr["mr_id"], "iteration": iteration,
                      "input_sha256": digest, "model": validator.model, "settings": configuration}
            attempted += 1
            trace_image(image_id)
            if settings.get("show_model_output"):
                print(f"\n=== {image_id} · logical alignment ===", flush=True)
            try:
                record.update(assess_logical_alignment(validator, mr, configuration))
                if retry_uncertain and record["status"] == "needs_review":
                    initial = record["reason"]
                    retry_config = {**configuration, "seed": configuration["seed"] + configuration["samples"]}
                    record.update(assess_logical_alignment(validator, mr, retry_config))
                    record["initial_uncertainty"] = initial
                if record["status"] == "needs_review":
                    record["status"] = unverified_status(settings)
                verdicts[image_id] = record["status"]
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                record.update(status="error", reason=str(exc), error_type=type(exc).__name__)
                if isinstance(exc, RuntimeError):
                    counts["error"] += 1
                    write_record(output, record, trace_stage="Logical alignment result")
                    if memory is not None:
                        memory.logical(image_id, iteration, mr, selection.get("source_path"), record)
                    break
            counts[record["status"]] += 1
            write_record(output, record, trace_stage="Logical alignment result")
            if memory is not None:
                memory.logical(image_id, iteration, mr, selection.get("source_path"), record)
    print({"logical_alignment": counts, "output": str(path)})
    return 1 if counts["error"] else 0


def write_validation_summary(selection_path: Path, iteration: int, results: dict[str, dict[str, str]], *,
                             uncertain_status: str = "needs_review", batch: ImageBatch | None = None) -> None:
    selections = read_completed(selection_path, {"selected", "no_selection"})
    code_edits = read_completed(selection_path.with_suffix(".code.jsonl"), {"executed"})
    scenarios = read_completed(selection_path.with_suffix(".scenario-alignment.jsonl"),
                               {"pass", "fail", "needs_review", "error"})
    manipulations = read_completed(selection_path.with_suffix(".manipulation-verification.jsonl"),
                                    {"pass", "fail", "needs_review", "error"})
    path = selection_path.with_suffix(".validation-summary.jsonl")
    image_ids = set().union(*(verdicts.keys() for verdicts in results.values()))
    counts = dict.fromkeys(("pass", "fail", uncertain_status), 0)
    snapshot = retain_other_batches(path, batch, {"pass", "fail", "needs_review"})
    for image_id in sorted(image_ids):
        mr = selections.get(image_id, {}).get("selected_mr")
        if not mr:
            continue
        required = ["logical_alignment", "scenario_alignment"]
        if mr["type"] != "code_image":
            required.append("manipulation_verification")
        paper_checks = {check: results[check].get(image_id, "pending") for check in required}
        values = set(paper_checks.values())
        annotations = {}
        if mr["type"] == "code_image":
            edit = code_edits.get(image_id, {})
            review_status = edit.get("review_status") if edit.get("mr_id") == mr["mr_id"] else None
            if review_status in ("pending", "unverified", "not_required"):
                review_reasons = edit.get("review_reasons", [])
            else:
                review_status = "unknown"
                review_reasons = ["No annotation review result for the selected code edit"]
            annotations["code_annotation_review"] = {"status": review_status, "reasons": review_reasons}
            if review_status != "not_required":
                values.add(uncertain_status)
        if "fail" in values:
            status = "fail"
        elif values == {"pass"}:
            status = "pass"
        else:
            status = uncertain_status
        scenario = scenarios.get(image_id, {})
        pair_digest = scenario.get("detector_pair_sha256")
        manipulation = manipulations.get(image_id, {})
        manipulation_matches = (mr["type"] == "code_image" or
                                (manipulation.get("status") == "pass"
                                 and manipulation.get("mr_id") == mr["mr_id"]
                                 and manipulation.get("iteration") == iteration
                                 and manipulation.get("detector_pair_sha256") == pair_digest))
        if (status == "pass" and scenario.get("status") == "pass" and scenario.get("mr_id") == mr["mr_id"]
                and scenario.get("iteration") == iteration and pair_digest and manipulation_matches):
            annotations["detector_pair_sha256"] = pair_digest
        counts[status] += 1
        record = {"image_id": image_id, "mr_id": mr["mr_id"], "iteration": iteration,
                  "status": status, "required_checks": paper_checks,
                  "clip_validation": results["clip_validation"].get(image_id, "pending"), **annotations}
        trace_result("Combined validation verdict", record)
        snapshot[image_id] = record
    publish_records(path, snapshot.values())
    print({"validation_summary": counts, "output": str(path)})


def automatic_reviewer(settings):
    if settings.get("automatic_recovery", {}).get("enabled"):
        from amt.mr_generation.automatic_review import AutomaticReview
        return AutomaticReview(PROJECT_ROOT, settings)
    return None


def evaluate_saved_edit(image, mr, edit, gate, review, settings, record, predict_pair, reviewer,
                        review_path, memory=None):
    from amt.mr_generation.detector_test import compare_pair

    attempt_id = None
    try:
        pair_digest = current_detector_pair(image, mr, edit, gate, settings)
        if pair_digest is None:
            record.update(status="stale_validation", reason="Run --validate-all for the current image pair")
        else:
            record["detector_pair_sha256"] = pair_digest
            if memory is not None:
                attempt_id = observe_memory_edit(memory, image, mr, edit, record["iteration"], pair_digest)
            trace_image(image.image_id, image.image_path)
            follow_up = saved_artifact_path(edit["image_path"])
            if (review.get("status") != "approved" or review.get("mr_id") != mr["mr_id"]
                    or review.get("detector_pair_sha256") != pair_digest):
                review = None
            if review is None and reviewer is not None and mr["type"] != "code_image":
                mask = saved_artifact_path(edit["mask_path"]) if mr["type"] == "flux_masked_edit" else None
                try:
                    review = reviewer.derive(image, mr, follow_up, mask, pair_digest)
                except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    record["automatic_review_reason"] = str(exc)
                    trace_result("Follow-up label verification", {"status": "inconclusive", "reason": str(exc)})
                else:
                    with review_path.open("a", encoding="utf-8") as output:
                        write_record(output, review, trace_stage="Automatically verified follow-up labels")
            evidence, names = predict_pair(image, follow_up)
            record.update(evidence)
            record.update(compare_pair(evidence["source_predictions"], evidence["follow_up_predictions"],
                                       names, image, mr, edit, review, settings["detector_test"]))
            if record["status"] == "inconclusive" and record.get("automatic_review_reason"):
                record["reason"] = record["automatic_review_reason"]
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        record.update(status="error", reason=str(exc))
    record_lost_classes(image, record)
    if attempt_id is not None:
        memory.detector(attempt_id, record, gate)
    return record


def test_saved_pairs(dataset_root: Path, selection_path: Path, settings: dict, *,
                     iteration: int, limit: int | None, memory: AttemptMemory | None = None,
                     recovery_args=None, batch: ImageBatch | None = None) -> int:
    from amt.mr_generation.detector_test import LocalDetector

    config = settings["detector_test"]
    coverage = config.get("horizontal_flip_fallback", False)
    summary_path = selection_path.with_suffix(".validation-summary.jsonl")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Run --validate-all before detector testing: {summary_path}")
    gates = {key: gate for key, gate in read_completed(summary_path, {"pass", "fail", "needs_review"}).items()
             if gate.get("iteration") == iteration}
    if batch:
        ids = batch.image_ids
        gates = {key: gate for key, gate in gates.items() if key in ids}
    eligible = {key for key, gate in gates.items() if gate["status"] == "pass"}
    if not coverage:
        for image_id, gate in gates.items():
            if image_id not in eligible:
                trace_result("YOLO comparison result", {"image_id": image_id, "mr_id": gate["mr_id"],
                             "status": "skipped", "reason": "Combined validation did not pass",
                             "validation_status": gate["status"]})
    selections = read_completed(selection_path, {"selected", "no_selection", "error"})
    edits = {kind: read_completed(selection_path.with_suffix(f".{stage}.jsonl"),
                                 {"executed", "edited", "needs_review", "error"})
             for kind, stage in (("code_image", "code"), ("flux_masked_edit", "flux"), ("instruct_edit", "instruct"))}
    masks = read_completed(selection_path.with_suffix(".segmentation.jsonl"), {"ready", "needs_review", "error"})
    review_path = selection_path.with_suffix(".reviewed-follow-up.jsonl")
    reviews = read_completed(review_path, {"approved", "needs_review"})
    reviewer = automatic_reviewer(settings) if coverage else None
    path = selection_path.with_suffix(".detector-tests.jsonl")
    if not 0 < config["match_iou"] <= 1:
        raise ValueError("detector_test.match_iou must be in (0, 1]")
    checkpoint = saved_artifact_path(config["checkpoint"])
    detector = None
    model_sha256 = None
    counts = dict.fromkeys(("satisfied", "potential_violation", "inconclusive", "stale_validation", "error"), 0)
    attempted = fallback_count = 0

    def predict_pair(image: TestImage, follow_up: Path) -> tuple[dict, set]:
        nonlocal detector, model_sha256
        if detector is None:
            detector = LocalDetector(checkpoint, config)
            model_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        trace_image(image.image_id, image.image_path)
        original, edited, names = detector.predict(image.image_path, follow_up)
        return {"follow_up_path": str(follow_up), "checkpoint_sha256": model_sha256,
                "detector_settings": config, "source_predictions": original, "follow_up_predictions": edited}, names

    images = (batch.images if batch else iter_test_images(dataset_root)) if coverage or eligible else ()
    if coverage:
        images = islice(images, limit)
    snapshot = retain_other_batches(path, batch, set(counts))
    publish_records(path, snapshot.values())
    for image in images:
        if not coverage and limit is not None and attempted >= limit:
            break
        if not coverage and image.image_id not in eligible:
            continue
        gate = gates.get(image.image_id, {})
        selection = selections.get(image.image_id, {})
        mr = selection.get("selected_mr") or {}
        kind = mr.get("type")
        edit = edits.get(kind, {}).get(image.image_id, {})
        base = {"image_id": image.image_id, "iteration": iteration, "source_path": str(image.image_path)}
        record = {**base, "mr_id": mr.get("mr_id", gate.get("mr_id")), "mr_type": kind,
                  "test_route": "selected_mr"}
        if image.image_id in eligible:
            evaluate_saved_edit(image, mr, edit, gate, reviews.get(image.image_id, {}), settings,
                                record, predict_pair, reviewer, review_path, memory)
            attempted += "detector_pair_sha256" in record
        elif gate:
            record.update(status="skipped", reason="The selected edit did not pass combined validation",
                          validation_status=gate["status"])
        else:
            mask = masks.get(image.image_id, {}) if kind == "flux_masked_edit" else {}
            record.update(status="skipped", reason=edit.get("reason") or edit.get("error")
                          or mask.get("reason") or mask.get("error") or selection.get("error")
                          or "No validated edit was available")
        if coverage and record["status"] not in {"satisfied", "potential_violation"}:
            primary = {key: record[key] for key in
                       ("mr_id", "mr_type", "status", "reason", "validation_status", "detector_pair_sha256",
                        "source_predictions", "follow_up_predictions")
                       if key in record}
            if record.get("status") == "skipped" and gate:
                failed_checks = []
                for name, status in gate.get("required_checks", {}).items():
                    if status in {"pass", "not_applicable"}:
                        continue
                    validation_path = selection_path.with_suffix(f".{name.replace('_', '-')}.jsonl")
                    validation_record = read_completed(
                        validation_path, {"pass", "fail", "needs_review", "unverified", "error"}
                    ).get(image.image_id, {})
                    detail = validation_record.get("reason") or status
                    failed_checks.append(f"{name.replace('_', ' ')}: {detail}")
                primary["status"] = "edit_failed"
                primary["reason"] = ("Selected edit failed validation" +
                                      (f": {', '.join(failed_checks)}" if failed_checks else
                                       f" ({gate.get('status', 'validation failed')})"))
            if record.get("follow_up_path"):
                primary["follow_up_path"] = portable_artifact_path(record["follow_up_path"])
            trace_result("Selected MR detector result", record)
            attempts = []
            recovered = None
            if reviewer is not None and recovery_args is not None and record["status"] != "error":
                recovered, attempts = recover_selected_edit(
                    image, dataset_root, selection_path, settings, recovery_args, base,
                    selection, edit_can_be_retried(edit),
                    predict_pair, reviewer, memory=memory,
                    prior_images=batch.prior_image_ids if batch else None,
                )
            record = {**base, "primary_test": primary, "recovery_attempts": attempts}
            if recovered:
                record.update(recovered)
            else:
                record["test_route"] = "horizontal_flip_fallback"
                fallback_count += 1
                try:
                    record.update(test_flip_fallback(image, iteration, selection_path, settings, predict_pair))
                except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError, OverflowError) as exc:
                    record.update(status="error", reason=str(exc))
        counts[record["status"]] += 1
        if record["test_route"] != "selected_mr":
            record_lost_classes(image, record)
            remember_test_route(memory, image, record)
        snapshot[image.image_id] = record
        publish_records(path, snapshot.values())
        trace_result("YOLO comparison result", record)
        if batch is None and record["status"] == "error" and detector is None:
            break
    print({"detector_tests": counts, "quality_pass_cases": len(eligible), "flip_fallbacks": fallback_count,
           "output": str(path)})
    return int(bool(counts["error"] or (coverage and (counts["inconclusive"] or counts["stale_validation"]))))


def record_lost_classes(image: TestImage, record: dict) -> None:
    lost = set(record.get("lost_instances", ()))
    if lost:
        record["lost_classes"] = dict(Counter(item["class_name"] for item in image.instances
                                               if item["instance_ref"] in lost))


def remember_test_route(memory: AttemptMemory | None, image: TestImage, record: dict) -> None:
    if memory is None or record["status"] not in {"satisfied", "potential_violation"}:
        return
    mr = record["evaluated_mr"]
    edit = {"status": "executed", "review_status": "not_required"} if mr["type"] == "code_image" else {"status": "edited"}
    attempt = memory.observe_edit(image, record["iteration"], mr, edit, portable_artifact_path(record["source_path"]),
                                  portable_artifact_path(record["follow_up_path"]), record["detector_pair_sha256"])
    memory.detector(attempt, record, record.get("recovery_validation", {}))


def test_flip_fallback(image: TestImage, iteration: int, selection_path: Path, settings: dict,
                       predict_pair) -> dict:
    from amt.mr_generation.code_image_edit import execute_code_image
    from amt.mr_generation.detector_test import compare_horizontal_flip

    mr = {"mr_id": f"MR-{image.image_id}-I{iteration}-flip", "type": "code_image",
          "gherkin": "Given a labeled image, when it is flipped horizontally, then YOLO detects at least one "
                     "eligible labeled object in each view and retains every eligible source detection.",
          "parameters": {"operation": "horizontal_flip"},
          "expected": {"class_change": "preserve", "annotation_rule": "Mirror visible labeled boxes horizontally."}}
    code_settings = settings["code_image"]
    digest = image_edit_input_digest(image, mr, code_settings)
    follow_up = selection_path.with_suffix(".fallback-edits").resolve() / mr["mr_id"] / f"{digest[:16]}.png"
    trace_image(image.image_id, image.image_path)
    trace_progress("Horizontal flip fallback")
    edit = execute_code_image(image, mr, code_settings, digest, follow_up)
    trace_result("Horizontal flip fallback", {"image_id": image.image_id, "mr_id": mr["mr_id"], **edit},
                 artifacts={"image_path": follow_up, "label_path": saved_artifact_path(edit["label_path"])})
    if edit["review_status"] != "not_required":
        raise ValueError("Horizontal flip labels require review: " + "; ".join(edit["review_reasons"]))
    evidence, names = predict_pair(image, follow_up)
    result = compare_horizontal_flip(evidence["source_predictions"], evidence["follow_up_predictions"],
                                     names, image, mr, edit, settings["detector_test"])
    pair_digest = detector_pair_digest(image, edit, digest, hashlib.sha256(follow_up.read_bytes()).hexdigest())
    return {"mr_id": mr["mr_id"], "mr_type": mr["type"], "evaluated_mr": mr, "label_path": edit["label_path"],
            "detector_pair_sha256": pair_digest, **evidence, **result}


def edit_can_be_retried(edit: dict) -> bool:
    return edit.get("status") in {"edited", "executed"} or "did not change" in (edit.get("reason") or "")


def recover_selected_edit(image, dataset_root, selection_path, settings, args, base, original, retry_edit,
                          predict_pair, reviewer, *, memory=None, prior_images=None):
    """Test alternative validated pairs in isolated artifacts before using the flip."""
    options = reviewer.options
    candidate_path = selection_path.with_name(selection_path.name.rsplit(".selection-I", 1)[0] + ".jsonl")
    generation = read_completed(candidate_path, {"accepted"}).get(image.image_id)
    if not generation:
        return None, []
    attempts = []
    iteration = base["iteration"]
    stage_paths = {"code_image": "code", "flux_masked_edit": "flux", "instruct_edit": "instruct"}
    seeded_settings = {"flux_masked_edit": "flux", "instruct_edit": "instruct"}

    def seed_section(mr):
        if mr.get("type") == "code_image" and mr.get("parameters", {}).get("operation") == "gaussian_noise":
            return "code_image"
        return seeded_settings.get(mr.get("type"))

    def run_attempt(selection, number):
        mr = selection["selected_mr"]
        kind = mr["type"]
        folder = (selection_path.with_suffix(".retry-edits") / image.image_id
                  / f"{pool_digest(mr)[:12]}-{number}")
        folder.mkdir(parents=True, exist_ok=True)
        candidate_file = folder / candidate_path.name
        staged_selection = folder / selection_path.name
        candidate_file.write_text(json.dumps(generation) + "\n", encoding="utf-8")
        trace_image(image.image_id, image.image_path)
        with staged_selection.open("w", encoding="utf-8") as output:
            write_record(output, {**selection, "candidate_pool_sha256": pool_digest(generation),
                                  "edit_attempt": number, "edit_attempt_limit": options["max_edit_attempts"],
                                  "source_path": str(image.image_path)}, trace_stage="MR recovery attempt")
        retry_settings = {**settings, "memory": {"enabled": False}}
        name = seed_section(mr)
        seed = None
        if name is not None:
            seed = settings[name]["seed"] + number - 1
        if number > 1 and name is not None:
            retry_settings[name] = {**settings[name], "seed": seed}
            if kind == "flux_masked_edit":
                previous = selection_path if selection.get("candidate_index") == original.get("candidate_index") else (
                    folder.with_name(f"{pool_digest(mr)[:12]}-1") / selection_path.name
                )
                previous_mask = read_completed(previous.with_suffix(".segmentation.jsonl"), {"ready"}).get(image.image_id)
                if previous_mask:
                    with staged_selection.with_suffix(".segmentation.jsonl").open("a", encoding="utf-8") as output:
                        write_record(output, previous_mask)
        retry_args = argparse.Namespace(**vars(args))
        retry_args.limit, retry_args.overwrite = 1, False
        retry_args.test_detector = retry_args.propose_flux_boxes = False
        retry_args.execute_code = kind == "code_image"
        retry_args.segment = retry_args.flux = kind == "flux_masked_edit"
        retry_args.instruct = kind == "instruct_edit"
        run_pipeline(retry_args, retry_settings, dataset_root, candidate_file, staged_selection,
                     ensemble=True, postprocess=True, parser=argparse.ArgumentParser(), only_image=image)
        verdicts = {"pass", "needs_review", "fail"}
        gate = read_completed(staged_selection.with_suffix(".validation-summary.jsonl"), verdicts).get(image.image_id)
        edit_path = staged_selection.with_suffix(f".{stage_paths[kind]}.jsonl")
        edit = read_completed(edit_path, {"executed", "edited", "needs_review", "error"}).get(image.image_id, {})
        record = {**base, "mr_id": mr["mr_id"], "mr_type": kind, "evaluated_mr": mr, "test_route": "recovered_mr"}
        if gate and gate["status"] == "pass":
            record["recovery_validation"] = gate
            if edit.get("mask_path"):
                record["mask_path"] = edit["mask_path"]
            review_path = staged_selection.with_suffix(".reviewed-follow-up.jsonl")
            review = read_completed(review_path, {"approved"}).get(image.image_id, {})
            evaluate_saved_edit(image, mr, edit, gate, review, retry_settings, record,
                                predict_pair, reviewer, review_path)
            if record.get("status") in {"satisfied", "potential_violation"} and review_path.is_file():
                approved = read_completed(review_path, {"approved"}).get(image.image_id)
                if approved:
                    record["follow_up_annotations"] = approved["annotations"]
            if kind == "code_image" and record.get("follow_up_path"):
                record["follow_up_annotations"] = edit["annotations"]
        else:
            mask = read_completed(staged_selection.with_suffix(".segmentation.jsonl"),
                                  {"needs_review", "error"}).get(image.image_id, {})
            failed = edit if edit.get("reason") or edit.get("error") else mask
            record.update(status="unverified_edit", reason=failed.get("reason") or failed.get("error")
                          or f"Combined validation: {gate['status'] if gate else 'missing'}")
        trace_image(image.image_id, image.image_path)
        attempts.append({"candidate_id": selection.get("candidate_index"), "edit_attempt": number,
                         "mr_type": kind, "status": record["status"], "reason": record.get("reason"),
                         **({"seed": seed} if seed is not None else {})})
        trace_result("MR recovery result", {**base, **attempts[-1]})
        return record, edit_can_be_retried(edit)

    def retry_same_candidate(selection):
        if seed_section(selection["selected_mr"]) is None:
            return None
        for number in range(2, options["max_edit_attempts"] + 1):
            record, _ = run_attempt(selection, number)
            if record["status"] in {"satisfied", "potential_violation"}:
                return record
        return None

    try:
        result = GenerationResult.model_validate({key: value for key, value in generation.items() if key != "status"})
        selector_settings = settings["selector"]
        selector = OllamaStages(host=settings["ollama_host"], timeout_s=settings["timeout_s"],
                                num_ctx=selector_settings["num_ctx"], model=selector_settings["model"])
        pool, rejected = prepare_candidates(image, result.candidates, iteration)
        selected_id = original.get("candidate_index")
        available = {"code_image": args.execute_code, "flux_masked_edit": args.flux, "instruct_edit": args.instruct}
        remaining = {key: candidate for key, candidate in pool.items()
                     if candidate.mr_id != selected_id and available.get(candidate.type)}
        if retry_edit and original.get("selected_mr"):
            record = retry_same_candidate(original)
            if record is not None:
                return record, attempts
        for _ in range(options["max_candidates"] - bool(selected_id)):
            if not remaining:
                break
            try:
                evidence = memory.candidate_evidence(image, remaining, prior_images=prior_images) if memory else None
                messages = build_selection_messages(image, result.scene_description, remaining, candidate_evidence=evidence)
                trace_image(image.image_id, image.image_path)
                decision = selector.select_candidate(messages, list(remaining), stage="MR selection · recovery")
            except (RuntimeError, ValueError) as exc:
                decision = SelectionDecision(selected_candidate_id=None, reason=f"Selector unavailable: {exc}"[:500])
            if decision.selected_candidate_id is None:
                decision = SelectionDecision(selected_candidate_id=next(iter(remaining)),
                                             reason=f"Trying the next eligible candidate. {decision.reason}"[:500])
            selection = selection_record(image, result, iteration, selector.model, remaining, rejected, decision)
            remaining.pop(decision.selected_candidate_id)
            record, can_retry = run_attempt(selection, 1)
            if record["status"] in {"satisfied", "potential_violation"}:
                return record, attempts
            if can_retry:
                record = retry_same_candidate(selection)
                if record is not None:
                    return record, attempts
    except (ImportError, OSError, RuntimeError, SQLiteError, ValueError, KeyError, TypeError) as exc:
        attempts.append({"status": "error", "reason": str(exc)})
        trace_result("MR recovery result", {**base, **attempts[-1]})
    return None, attempts


def current_detector_pair(image: TestImage, mr: dict, edit: dict, gate: dict, settings: dict) -> str | None:
    expected = gate.get("detector_pair_sha256")
    if not expected or mr.get("mr_id") != gate["mr_id"] or edit.get("mr_id") != mr["mr_id"]:
        return None
    kind = mr["type"]
    if edit.get("status") != ("executed" if kind == "code_image" else "edited"):
        return None
    fields = ("image_path",)
    if kind == "flux_masked_edit":
        mask = saved_artifact_path(edit["mask_path"])
        if not mask.is_file():
            return None
        edit_digest = flux_input_digest(image, mr, mask, settings["flux"])
    else:
        edit_digest = image_edit_input_digest(image, mr, settings["code_image" if kind == "code_image" else "instruct"])
        if kind == "code_image":
            if edit.get("review_status") != "not_required":
                return None
            fields = ("image_path", "label_path")
    if not artifacts_are_current(edit, edit_digest, *fields):
        return None
    follow_up_digest = hashlib.sha256(saved_artifact_path(edit["image_path"]).read_bytes()).hexdigest()
    actual = detector_pair_digest(image, edit, edit_digest, follow_up_digest)
    return actual if expected == actual else None


def propose_saved_flux_boxes(dataset_root: Path, selection_path: Path, settings: dict, *,
                             iteration: int, limit: int | None, batch: ImageBatch | None = None) -> int:
    from amt.mr_generation.grounding_dino import GroundingDino, propose_flux_boxes

    summary_path = selection_path.with_suffix(".validation-summary.jsonl")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Run --validate-all before proposing FLUX boxes: {summary_path}")
    gates = read_completed(summary_path, {"pass", "fail", "needs_review"})
    selections = read_completed(selection_path, {"selected", "no_selection"})
    edits = read_completed(selection_path.with_suffix(".flux.jsonl"), {"edited"})
    eligible = {key for key, gate in gates.items()
                if gate["status"] == "pass" and gate.get("iteration") == iteration
                and (selections.get(key, {}).get("selected_mr") or {}).get("type") == "flux_masked_edit"}
    if batch:
        eligible &= batch.image_ids
    config = settings["grounding_dino"]
    for field in ("box_threshold", "text_threshold", "min_mask_coverage"):
        if not 0 < config[field] <= 1:
            raise ValueError(f"grounding_dino.{field} must be in (0, 1]")
    if type(config["crop_padding_px"]) is not int or config["crop_padding_px"] < 0:
        raise ValueError("grounding_dino.crop_padding_px must be a nonnegative integer")

    path = selection_path.with_suffix(".flux-box-proposals.jsonl")
    checkpoint = saved_artifact_path(config["checkpoint"])
    predictor = None
    checkpoint_sha256 = None
    counts = dict.fromkeys(("approved", "stale_validation", "error"), 0)
    attempted = 0
    with TemporaryDirectory(prefix=".snapshot-", dir=path.parent) as temp:
        staged = Path(temp) / "records.tmp"
        with staged.open("w", encoding="utf-8") as output:
            for record in retain_other_batches(path, batch, set(counts)).values():
                write_record(output, record)
            images = (batch.images if batch else iter_test_images(dataset_root)) if eligible else ()
            for image in images:
                if limit is not None and attempted >= limit:
                    break
                if image.image_id not in eligible:
                    continue
                mr = selections[image.image_id]["selected_mr"]
                edit = edits.get(image.image_id, {})
                gate = gates[image.image_id]
                record = {"image_id": image.image_id, "mr_id": mr["mr_id"], "iteration": iteration}
                try:
                    pair_digest = current_detector_pair(image, mr, edit, gate, settings)
                    if pair_digest is None:
                        record.update(status="stale_validation", reason="Run --validate-all for the current image pair")
                    else:
                        if predictor is None:
                            digest = hashlib.sha256()
                            weights_path = checkpoint / "model.safetensors"
                            if not weights_path.is_file():
                                raise FileNotFoundError(f"Download Grounding DINO Base into {checkpoint}")
                            with weights_path.open("rb") as weights:
                                for block in iter(lambda: weights.read(1024 * 1024), b""):
                                    digest.update(block)
                            checkpoint_sha256 = digest.hexdigest()
                            predictor = GroundingDino(checkpoint, config)
                        attempted += 1
                        follow_up = saved_artifact_path(edit["image_path"])
                        mask = saved_artifact_path(edit["mask_path"])
                        record.update(source_path=str(image.image_path), follow_up_path=str(follow_up), mask_path=str(mask),
                                      detector_pair_sha256=pair_digest, checkpoint_sha256=checkpoint_sha256,
                                      grounding_dino_settings=config)
                        trace_image(image.image_id, image.image_path)
                        record.update(propose_flux_boxes(predictor, image, follow_up, mask, mr, config))
                except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    record.update(status="error", reason=str(exc))
                counts[record["status"]] += 1
                write_record(output, record, trace_stage="FLUX box proposals")
                if record["status"] == "error" and predictor is None:
                    print(record["reason"], file=sys.stderr)
                    break
        staged.replace(path)
    print({"flux_box_proposals": counts, "quality_pass_cases": len(eligible), "output": str(path)})
    return int(bool(counts["error"]))


def run_saved_validations(args: argparse.Namespace, dataset_root: Path, selection_path: Path, settings: dict,
                          memory: AttemptMemory | None = None, only_image: TestImage | None = None,
                          batch: ImageBatch | None = None) -> int:
    outcome = 0
    automated = unverified_status(settings) == "unverified"
    coverage = args.test_detector and settings.get("detector_test", {}).get("horizontal_flip_fallback", False)
    checks = ((args.validate_logical, "logical_alignment"), (args.validate_scenario, "scenario_alignment"),
              (args.validate_clip, "clip_validation"),
              (args.verify_manipulation, "manipulation_verification"))
    results = {check: {} for _, check in checks}
    for requested, check in checks:
        if requested:
            try:
                options = {"iteration": args.iteration, "limit": args.limit, "overwrite": args.overwrite,
                           "verdicts": results[check], "memory": memory}
                if batch:
                    options["batch"] = batch
                if args.validate_all and automated:
                    options["retry_uncertain"] = True
                if check == "logical_alignment":
                    result = validate_saved_logic(selection_path, settings, require_edit=args.validate_all and automated,
                                                  **options)
                else:
                    if only_image is not None:
                        options["only_image"] = only_image
                    result = validate_saved_edits(dataset_root, selection_path, settings, check=check, **options)
                outcome |= result
            except (OSError, SQLiteError, ValueError, KeyError, TypeError) as exc:
                print(exc, file=sys.stderr)
                outcome = 1
    if args.validate_all and selection_path.is_file():
        try:
            write_validation_summary(selection_path, args.iteration, results,
                                     uncertain_status=unverified_status(settings), batch=batch)
        except OSError as exc:
            print(exc, file=sys.stderr)
            return 1
    recovery_args = args if args.select and args.validate_all and (args.execute_code or args.flux or args.instruct) else None
    for requested, stage, options in ((args.propose_flux_boxes, propose_saved_flux_boxes, {}),
                                      (args.test_detector, test_saved_pairs, {"memory": memory,
                                                                             "recovery_args": recovery_args})):
        if requested:
            try:
                result = stage(dataset_root, selection_path, settings, iteration=args.iteration, limit=args.limit,
                               batch=batch, **options)
            except (OSError, SQLiteError, ValueError, KeyError, TypeError) as exc:
                print(exc, file=sys.stderr)
                result = 1
            if coverage and stage is test_saved_pairs:
                return result
            outcome |= result
    return outcome


def generate_pool(image: TestImage, refs: MRReferences, analysis: OllamaStages,
                  generators: list[OllamaStages], *, include_image: bool, ensemble: bool,
                  history: list[dict] | None = None, detector_coverage: bool = False,
                  coverage_summary: dict | None = None, goal_offset: int = 0) -> GenerationResult:
    context = image_context(image)
    scene = None
    encoded_image = None
    if include_image:
        encoded_image = base64.b64encode(image.image_path.read_bytes()).decode("ascii")
        scene = analysis.describe_scene(image, context, encoded_image)
        context = f"{context}\n\nVLM SCENE DESCRIPTION:\n{scene.model_dump_json()}"

    selected_entries = analysis.retrieve_mrs(context, refs, encoded_image, release_model=ensemble)
    candidates = []
    candidate_models = {} if ensemble else None
    generation_errors = {}
    goals = tuple(GENERATOR_GOALS) if ensemble and coverage_summary is not None else ()
    for index, generator in enumerate(generators):
        goal = goals[(goal_offset + index) % len(goals)] if goals else None
        try:
            proposals = generator.generate_candidates(
                image, context, refs, selected_entries, single_candidate=ensemble, release_model=ensemble,
                history=history, coverage_summary=coverage_summary, goal=goal,
                prefer_automatic_oracle=detector_coverage,
            )
        except (RuntimeError, ValueError) as exc:
            if not detector_coverage and not analysis.show_model_output:
                raise
            print(f"[{image.image_id}] {exc}", flush=True)
            generation_errors[generator.model] = str(exc)
            continue
        for candidate in proposals:
            if candidate_models is not None:
                candidate_id = str(len(candidates) + 1)
                candidate = candidate.model_copy(update={"mr_id": candidate_id})
                candidate_models[candidate_id] = generator.model
            candidates.append(candidate)
    if not candidates or (generation_errors and not detector_coverage):
        raise ValueError("\n".join(generation_errors.values()) or "No generator returned an MR proposal")
    return GenerationResult(
        image_id=image.image_id, candidates=candidates, candidate_models=candidate_models,
        scene_description=scene, retrieved_mr_ids=list(selected_entries),
        generator_errors=generation_errors or None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("text", "vision"), default="vision",
                        help="vision describes images before retrieval; text uses annotations only")
    parser.add_argument("--strategy", choices=("single", "ensemble"),
                        help="generate with one model or three independent models")
    parser.add_argument("--model", help="text-only Ollama model tag for single-model generation")
    parser.add_argument("--select", action="store_true", help="select one MR from each three-model pool")
    parser.add_argument("--execute-code", action="store_true", help="execute selected code_image MRs on the CPU")
    parser.add_argument("--segment", action="store_true", help="prepare OneFormer masks for selected FLUX edits")
    parser.add_argument("--flux", action="store_true", help="apply FLUX Fill to ready masks for selected edits")
    parser.add_argument("--instruct", action="store_true", help="apply InstructPix2Pix to selected whole-image edits")
    parser.add_argument("--validate-scenario", action="store_true", help="check scene alignment of saved follow-up edits")
    parser.add_argument("--validate-clip", action="store_true", help="score saved diffusion edits against before and after text")
    parser.add_argument("--verify-manipulation", action="store_true", help="verify requested visual changes in saved diffusion edits")
    parser.add_argument("--validate-logical", action="store_true", help="check whether the selected MR's expected outcome follows")
    parser.add_argument("--validate-all", action="store_true", help="run all validation checks and write a case summary")
    parser.add_argument("--test-detector", action="store_true",
                        help="test validated image pairs and use the configured horizontal-flip fallback")
    parser.add_argument("--propose-flux-boxes", action="store_true",
                        help="propose reviewable Grounding DINO boxes for validated FLUX edits")
    parser.add_argument("--iteration", type=int, help="positive iteration number used in selected MR IDs")
    parser.add_argument("--limit", type=int, help="process at most this many images")
    parser.add_argument("--output", type=Path, help="override the JSONL candidate output path")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml",
                        help="load pipeline configuration from this YAML file")
    parser.add_argument("--show-model-io", "--show-model-output", dest="show_model_output", action="store_true",
                        help="write a browser report and per-call model inputs and outputs beside the candidate file")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the candidate output and the requested outputs for this iteration")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")

    import yaml
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["mr_generation"]
    recovery = settings.get("automatic_recovery", {})
    if recovery.get("enabled"):
        scales = recovery.get("mask_crop_scales")
        if (type(recovery.get("max_candidates")) is not int or not 1 <= recovery["max_candidates"] <= 3
                or type(recovery.get("max_edit_attempts")) is not int or not 1 <= recovery["max_edit_attempts"] <= 3
                or not isinstance(scales, list) or len(scales) > 2
                or any(type(scale) not in {int, float} or not 0 < scale <= 10 for scale in scales)
                or any(type(recovery.get(key)) not in {int, float} or not 0 < recovery[key] <= 1
                       for key in ("relaxed_mask_iou", "label_min_confidence"))):
            parser.error("Configure automatic recovery with up to 3 candidates, 3 edits, 2 crop scales, "
                         "and mask IoU and confidence thresholds between 0 and 1")
    settings["ollama_host"] = os.environ.get("REPOFYP_OLLAMA_HOST", settings["ollama_host"])
    settings["show_model_output"] = args.show_model_output
    strategy = args.strategy or ("single" if args.model or args.mode == "text" else settings["strategy"])
    ensemble = strategy == "ensemble"
    if ensemble and (args.mode != "vision" or args.model):
        parser.error("ensemble requires vision mode and uses the model list in config.yaml")
    if args.select and not ensemble:
        parser.error("--select requires the three-model ensemble")
    if args.validate_all:
        args.validate_scenario = args.validate_clip = args.verify_manipulation = args.validate_logical = True
    validate_edits = args.validate_scenario or args.validate_clip or args.verify_manipulation or args.validate_logical
    postprocess = validate_edits or args.propose_flux_boxes or args.test_detector
    if (args.select or postprocess) and (args.iteration is None or args.iteration <= 0):
        parser.error("MR selection and post-edit checks require a positive --iteration number")
    if args.execute_code and not args.select:
        parser.error("--execute-code requires --select and a positive --iteration")
    if args.instruct and not args.select:
        parser.error("--instruct requires --select and a positive --iteration")
    if args.segment and not args.select:
        parser.error("--segment requires --select and a positive --iteration")
    if args.flux and not args.segment:
        parser.error("--flux requires --select and --segment")
    generation_settings = settings["ensemble"] if ensemble else settings
    dataset_root = PROJECT_ROOT / settings["dataset_root"]
    output_path = args.output or (PROJECT_ROOT / generation_settings["output_jsonl"])
    selection_path = (output_path.with_name(f"{output_path.stem}.selection-I{args.iteration}.jsonl")
                      if args.select or postprocess else None)
    with trace_models(output_path) if args.show_model_output else nullcontext():
        if args.limit != 0 and args.select and args.validate_all and args.test_detector:
            return run_detector_batches(args, settings, dataset_root, output_path, selection_path,
                                        ensemble=ensemble, parser=parser)
        return run_pipeline(args, settings, dataset_root, output_path, selection_path,
                            ensemble=ensemble, postprocess=postprocess, parser=parser)


def run_detector_batches(args, settings, dataset_root, output_path, selection_path, *, ensemble, parser):
    """Finish and publish each cohort before exposing its evidence to the next one."""
    images = islice(iter_test_images(dataset_root), args.limit)
    prior_image_ids = set()
    outcome = 0
    for number, group in enumerate(iter(lambda: tuple(islice(images, DETECTOR_BATCH_SIZE)), ()), start=1):
        print(f"Detector batch {number}: {', '.join(image.image_id for image in group)}", flush=True)
        reset = args.overwrite and number == 1
        batch_args = argparse.Namespace(**{**vars(args), "limit": len(group), "overwrite": reset})
        batch = ImageBatch(group, reset, prior_image_ids=frozenset(prior_image_ids), goal_offset=number - 1)
        outcome |= run_pipeline(batch_args, settings, dataset_root, output_path, selection_path,
                                ensemble=ensemble, postprocess=True, parser=parser, batch=batch)
        prior_image_ids.update(batch.image_ids)
    return outcome


def run_pipeline(args: argparse.Namespace, settings: dict, dataset_root: Path, output_path: Path,
                 selection_path: Path | None, *, ensemble: bool, postprocess: bool,
                 parser: argparse.ArgumentParser, only_image: TestImage | None = None,
                 batch: ImageBatch | None = None) -> int:
    memory = None
    prior_images = batch.prior_image_ids if batch else None
    memory_config = settings.get("memory", {})
    if memory_config.get("enabled", False):
        history_limit = memory_config.get("history_limit", 4)
        if type(history_limit) is not int or not 1 <= history_limit <= 10:
            parser.error("memory.history_limit must be an integer from 1 to 10")
        try:
            memory = AttemptMemory(output_path, history_limit)
        except (OSError, SQLiteError) as exc:
            print(f"Cannot open MR memory: {exc}", file=sys.stderr)
            return 1
    if postprocess and not (args.execute_code or args.segment or args.instruct):
        return run_saved_validations(args, dataset_root, selection_path, settings, memory)
    text_model = args.model or settings["model_modes"]["text"]["model"]
    vision_model = settings["model_modes"]["vision"]["model"]
    code_path = None
    completed_code = {}
    if args.execute_code:
        from amt.mr_generation.code_image_edit import execute_code_image

        code_settings = settings["code_image"]
        if type(code_settings["seed"]) is not int or code_settings["seed"] < 0:
            parser.error("code_image.seed must be a nonnegative integer")
        if type(code_settings["max_output_pixels"]) is not int or code_settings["max_output_pixels"] <= 0:
            parser.error("code_image.max_output_pixels must be a positive integer")
        code_path = selection_path.with_suffix(".code.jsonl")
        code_directory = selection_path.with_suffix(".code-edits").resolve()
        if not args.overwrite:
            completed_code = read_completed(code_path, {"executed"})
    segmentation_path = None
    mask_directory = None
    segmenter = None
    completed_masks = {}
    if args.segment:
        from amt.mr_generation.segmentation import MaskNeedsReview, OneFormerMasks

        segmentation_path = selection_path.with_suffix(".segmentation.jsonl")
        mask_directory = selection_path.with_suffix(".masks").resolve()
        mask_reviewer = automatic_reviewer(settings)
        segmentation_settings = settings["segmentation"]
        if mask_reviewer is not None:
            segmentation_settings = {**segmentation_settings, "automatic_mask_policy": 2,
                                     "recovery_settings": mask_reviewer.options}
        segmenter = OneFormerMasks(segmentation_settings, PROJECT_ROOT, mask_reviewer)
        if not args.overwrite:
            completed_masks = read_completed(segmentation_path, {"ready"})
    flux_editor = None
    flux_path = None
    completed_edits = {}
    if args.flux:
        from amt.mr_generation.flux_edit import EditNeedsReview, FluxEditor

        flux_settings = settings["flux"]
        try:
            flux_editor = FluxEditor(flux_settings, PROJECT_ROOT)
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid FLUX configuration: {exc}")
        flux_path = selection_path.with_suffix(".flux.jsonl")
        flux_directory = selection_path.with_suffix(".edits").resolve()
        if not args.overwrite:
            completed_edits = read_completed(flux_path, {"edited"})
    instruct_editor = None
    instruct_path = None
    completed_instruct = {}
    if args.instruct:
        from amt.mr_generation.instruct_edit import InstructEditor, InstructNeedsReview

        try:
            instruct_settings = settings["instruct"]
            instruct_editor = InstructEditor(instruct_settings, PROJECT_ROOT)
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid InstructPix2Pix configuration: {exc}")
        instruct_path = selection_path.with_suffix(".instruct.jsonl")
        instruct_directory = selection_path.with_suffix(".instruct-edits").resolve()
        if not args.overwrite:
            completed_instruct = read_completed(instruct_path, {"edited"})
    refs = load_references(PROJECT_ROOT)
    include_image = args.mode == "vision"
    generator_tags = settings["ensemble"]["models"] if ensemble else [text_model]
    if ensemble and (len(generator_tags) != 3 or len(set(generator_tags)) != 3):
        parser.error("configure exactly three distinct models for the ensemble")
    if vision_model in generator_tags:
        parser.error("configure text-only models for MR generation; the vision model handles image analysis")
    connection = {"host": settings["ollama_host"], "timeout_s": settings["timeout_s"],
                  "num_ctx": settings["num_ctx"], "show_model_output": args.show_model_output}
    try:
        analysis = OllamaStages(model=vision_model if include_image else text_model, **connection)
        generators = [OllamaStages(model=tag, generation_max_attempts=settings.get("generation_max_attempts", 5),
                                   **connection) for tag in generator_tags]
        selector = None
        if args.select:
            selection_settings = settings["selector"]
            selector = OllamaStages(model=selection_settings["model"],
                                    **{**connection, "num_ctx": selection_settings["num_ctx"]})
    except ValueError as exc:
        parser.error(str(exc))

    models_checked = False
    execution_enabled = args.execute_code or args.segment or args.instruct
    coverage = args.test_detector and settings["detector_test"].get("horizontal_flip_fallback", False)
    if args.limit != 0 and not execution_enabled:
        try:
            required_models = [analysis.model, *generator_tags]
            if selector is not None:
                required_models.append(selector.model)
            analysis.check_models_available(required_models)
            models_checked = True
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {} if args.overwrite else read_completed(output_path, {"accepted"})
    completed_selection = {}
    if selection_path is not None and not args.overwrite:
        completed_selection = read_completed(selection_path, {"selected", "no_selection"})
    file_mode = "w" if args.overwrite else "a"
    selection_file = selection_path.open(file_mode, encoding="utf-8") if selection_path else nullcontext()
    code_file = code_path.open(file_mode, encoding="utf-8") if code_path else nullcontext()
    segmentation_file = segmentation_path.open(file_mode, encoding="utf-8") if segmentation_path else nullcontext()
    flux_file = flux_path.open(file_mode, encoding="utf-8") if flux_path else nullcontext()
    instruct_file = instruct_path.open(file_mode, encoding="utf-8") if instruct_path else nullcontext()
    attempted = accepted = errors = skipped = 0
    selected = no_selection = 0
    uncertain_status = unverified_status(settings)
    code_executed = code_unverified = 0
    masks_ready = masks_unverified = 0
    flux_edited = flux_unverified = 0
    instruct_edited = instruct_unverified = 0
    with (ExitStack() as cleanup, selection_file as selection_output, code_file as code_output,
          segmentation_file as segmentation_output, flux_file as flux_output, instruct_file as instruct_output,
          output_path.open(file_mode, encoding="utf-8") as output):
        if flux_editor is not None:
            cleanup.callback(flux_editor.release)
        if instruct_editor is not None:
            cleanup.callback(instruct_editor.release)
        images = batch.images if batch else ((only_image,) if only_image is not None else iter_test_images(dataset_root))
        if coverage:
            images = islice(images, args.limit)
        for image_index, image in enumerate(images):
            cached = existing.get(image.image_id)
            previous_selection = completed_selection.get(image.image_id)
            selection_is_current = (cached is not None and previous_selection is not None
                                    and previous_selection.get("candidate_pool_sha256") == pool_digest(cached))
            previous_mr = (previous_selection.get("selected_mr") or {}) if selection_is_current else {}
            code_digest = None
            code_pending = args.execute_code and previous_mr.get("type") == "code_image"
            if code_pending:
                try:
                    code_digest = image_edit_input_digest(image, previous_mr, code_settings)
                except OSError:
                    pass  # The execution stage records unreadable inputs per image.
                code_pending = not artifacts_are_current(completed_code.get(image.image_id), code_digest,
                                                        "image_path", "label_path")
            instruct_digest = None
            instruct_pending = instruct_editor is not None and previous_mr.get("type") == "instruct_edit"
            if instruct_pending:
                try:
                    instruct_digest = image_edit_input_digest(image, previous_mr, instruct_settings)
                except OSError:
                    pass  # The execution stage records unreadable inputs per image.
                instruct_pending = not artifacts_are_current(
                    completed_instruct.get(image.image_id), instruct_digest, "image_path")
            previous_mask = completed_masks.get(image.image_id)
            needs_mask = segmenter is not None and previous_mr.get("type") == "flux_masked_edit"
            mask_current = needs_mask and mask_is_current(image, previous_mr, segmentation_settings, previous_mask)
            mask_pending = needs_mask and not mask_current
            flux_digest = None
            flux_pending = flux_editor is not None and mask_current
            if flux_pending:
                try:
                    flux_digest = flux_input_digest(
                        image, previous_mr, saved_artifact_path(previous_mask["mask_path"]), flux_settings)
                except OSError:
                    pass  # Report unreadable inputs through the normal per-image error path below.
                flux_pending = not artifacts_are_current(completed_edits.get(image.image_id), flux_digest, "image_path")
            if cached is not None and (selector is None or (
                selection_is_current and not code_pending and not instruct_pending and not mask_pending and not flux_pending
            )):
                trace_result("Generation and editing reuse", {"image_id": image.image_id, "status": "skipped",
                             "trace_source": "cache", "reason": "Saved candidate pool and requested artifacts are current"})
                skipped += 1
                continue
            if args.limit is not None and attempted >= args.limit:
                break
            if flux_editor is not None and (not selection_is_current or mask_pending):
                flux_editor.release()
            if instruct_editor is not None and (not selection_is_current or mask_pending or flux_pending):
                instruct_editor.release()
            if execution_enabled and not selection_is_current and not models_checked:
                try:
                    analysis.check_models_available([analysis.model, *generator_tags, selector.model])
                except RuntimeError as exc:
                    print(exc, file=sys.stderr)
                    return 1
                models_checked = True
            attempted += 1
            trace_image(image.image_id, image.image_path)
            if args.show_model_output:
                print(f"\n=== {image.image_id} ===", flush=True)

            trace_result("VisDrone input", {"image_id": image.image_id, "status": "loaded",
                         "source_path": str(image.image_path), "width": image.width, "height": image.height,
                         "annotations": image.instances})
            generation_record = cached
            if generation_record is not None:
                trace_result("Candidate generation result", {**generation_record, "trace_source": "cache"})
            if generation_record is None:
                try:
                    history = memory.history(image, prior_images=prior_images) if memory else None
                    summary = memory.coverage_summary(image, prior_images=prior_images) if memory and ensemble else None
                    result = generate_pool(image, refs, analysis, generators, include_image=include_image,
                                           ensemble=ensemble, history=history,
                                           detector_coverage=coverage, coverage_summary=summary,
                                           goal_offset=image_index + (batch.goal_offset if batch else 0))
                except (RuntimeError, SQLiteError, ValueError, OSError, KeyError, TypeError) as exc:
                    write_record(output, {"status": "error", "image_id": image.image_id,
                                          "error_type": type(exc).__name__, "error": str(exc)}, trace_stage="Candidate generation result")
                    errors += 1
                    continue
                generation_record = {"status": "accepted", **result.model_dump(exclude_none=True)}
                write_record(output, generation_record, trace_stage="Candidate generation result")
                accepted += 1

            if selector is None or selection_output is None:
                continue
            if selection_is_current:
                record = previous_selection
                trace_result("Selected MR record", {**record, "trace_source": "cache"})
            else:
                try:
                    if cached is not None:
                        result = GenerationResult.model_validate({key: value for key, value in cached.items() if key != "status"})
                    count = len(result.candidates)
                    if count > 3 or (not coverage and count != 3) or len({mr.mr_id for mr in result.candidates}) != count:
                        requirement = "one to three" if coverage else "exactly three"
                        raise ValueError(f"Selection needs {requirement} proposals with distinct candidate IDs")
                    pool, ineligible = prepare_candidates(image, result.candidates, args.iteration)
                    if pool:
                        evidence = memory.candidate_evidence(image, pool, prior_images=prior_images) if memory else None
                        messages = build_selection_messages(image, result.scene_description, pool, candidate_evidence=evidence)
                        decision = selector.select_candidate(messages, list(pool))
                    else:
                        decision = SelectionDecision(selected_candidate_id=None, reason="No candidate passed eligibility checks.")
                    record = selection_record(image, result, args.iteration, selector.model, pool, ineligible, decision)
                    selected += record["status"] == "selected"
                    no_selection += record["status"] == "no_selection"
                except (RuntimeError, SQLiteError, ValueError, OSError, KeyError, TypeError) as exc:
                    record = {"status": "error", "image_id": image.image_id, "iteration": args.iteration,
                              "selector_model": selector.model, "error_type": type(exc).__name__, "error": str(exc)}
                    errors += 1
                record["candidate_pool_sha256"] = pool_digest(generation_record)
                record["source_path"] = str(image.image_path)
                write_record(selection_output, record, trace_stage="Selected MR record")

            mr = record.get("selected_mr") or {}
            if memory is not None and mr:
                memory.selection(image.image_id, args.iteration, mr, portable_artifact_path(str(image.image_path)),
                                 scene_features(image, mr))
            if args.execute_code and mr.get("type") == "code_image":
                trace_progress("Code transform")
                expected_id = f"MR-{image.image_path.stem}-I{args.iteration}"
                code_record = {
                    "image_id": image.image_id, "mr_id": mr.get("mr_id"), "iteration": args.iteration,
                    "source_path": str(image.image_path), "parameters": mr.get("parameters"),
                    "expected": mr.get("expected"), "settings": code_settings,
                }
                try:
                    if mr.get("mr_id") != expected_id:
                        raise ValueError("Selected MR ID does not match the image and iteration")
                    code_digest = code_digest or image_edit_input_digest(image, mr, code_settings)
                    code_record["input_sha256"] = code_digest
                    code_output_path = memory_edit_path(memory, image, mr, code_record,
                                                        code_directory / expected_id / f"{code_digest[:16]}.png")
                    code_record.update(execute_code_image(image, mr, code_settings, code_digest, code_output_path))
                    code_executed += 1
                    if code_record["review_status"] == "pending":
                        code_unverified += 1
                        if args.validate_all and uncertain_status == "unverified":
                            code_record["review_status"] = uncertain_status
                except (RuntimeError, OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                    code_record.update(status="error", error_type=type(exc).__name__, error=str(exc))
                    errors += 1
                write_record(code_output, code_record, trace_stage="Code transform result")
                finish_memory_edit(memory, image, code_record)
                continue
            if instruct_editor is not None and mr.get("type") == "instruct_edit":
                if flux_editor is not None:
                    flux_editor.release()
                expected_id = f"MR-{image.image_path.stem}-I{args.iteration}"
                instruct_record = {
                    "image_id": image.image_id, "mr_id": mr.get("mr_id"), "iteration": args.iteration,
                    "source_path": str(image.image_path), "parameters": mr.get("parameters"),
                    "expected": mr.get("expected"), "settings": instruct_settings,
                }
                try:
                    if mr.get("mr_id") != expected_id:
                        raise ValueError("Selected MR ID does not match the image and iteration")
                    instruct_digest = instruct_digest or image_edit_input_digest(image, mr, instruct_settings)
                    instruct_record["input_sha256"] = instruct_digest
                    edit_path = memory_edit_path(memory, image, mr, instruct_record,
                                                 instruct_directory / expected_id / f"{instruct_digest[:16]}.png")
                    instruct_record.update(instruct_editor.edit(image, mr, edit_path))
                    if args.validate_all and uncertain_status == "unverified":
                        instruct_record["review_status"] = "automatic_verification"
                    instruct_edited += 1
                except InstructNeedsReview as exc:
                    instruct_record.update(status=uncertain_status, reason=str(exc))
                    instruct_unverified += 1
                except (ImportError, RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
                    instruct_record.update(status="error", error_type=type(exc).__name__, error=str(exc))
                    errors += 1
                if instruct_record["status"] == "error":
                    instruct_editor.release()
                write_record(instruct_output, instruct_record, trace_stage="InstructPix2Pix edit result")
                finish_memory_edit(memory, image, instruct_record)
                continue
            if segmenter is None or mr.get("type") != "flux_masked_edit":
                continue
            if mask_current:
                segmentation_record = previous_mask
            else:
                segmentation_record = {
                    "image_id": image.image_id, "mr_id": mr["mr_id"], "iteration": args.iteration,
                    "model": segmentation_settings["model"], "operation": mr["parameters"]["operation"],
                    "input_sha256": mask_input_digest(image, mr, segmentation_settings),
                }
                try:
                    segmentation_record.update(segmenter.prepare(image, mr, mask_directory))
                    masks_ready += 1
                except MaskNeedsReview as exc:
                    segmentation_record.update(status=uncertain_status, reason=str(exc))
                    masks_unverified += 1
                except (RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
                    segmentation_record.update(status="error", error_type=type(exc).__name__, error=str(exc))
                    errors += 1
                write_record(segmentation_output, segmentation_record, trace_stage="OneFormer edit mask result")
                if memory is not None and segmentation_record["status"] != "ready":
                    attempt_id = memory.start_edit(image.image_id, args.iteration, mr,
                                                   portable_artifact_path(str(image.image_path)), scene_features(image, mr))
                    memory.finish_edit(attempt_id, {**segmentation_record,
                                       "status": f"mask_{segmentation_record['status']}"}, None, None)

            if flux_editor is None or segmentation_record["status"] != "ready":
                continue
            parameters = mr["parameters"]
            edit_record = {
                "image_id": image.image_id, "mr_id": mr["mr_id"], "iteration": args.iteration,
                "operation": parameters["operation"], "prompt": parameters.get("prompt"),
                "source_path": str(image.image_path), "mask_path": segmentation_record["mask_path"],
                "settings": flux_settings,
            }
            try:
                mask_path = saved_artifact_path(segmentation_record["mask_path"])
                flux_digest = flux_digest or flux_input_digest(image, mr, mask_path, flux_settings)
                if artifacts_are_current(completed_edits.get(image.image_id), flux_digest, "image_path"):
                    continue
                edit_record["input_sha256"] = flux_digest
                edit_path = memory_edit_path(memory, image, mr, edit_record,
                                             flux_directory / mr["mr_id"] / f"{flux_digest[:16]}.png")
                edit_record.update(flux_editor.edit(image, mask_path, parameters.get("prompt"), edit_path,
                                                    operation=parameters.get("operation"),
                                                    class_name=parameters.get("class_name")))
                if args.validate_all and uncertain_status == "unverified":
                    edit_record["review_status"] = "automatic_verification"
                flux_edited += 1
            except EditNeedsReview as exc:
                edit_record.update(status=uncertain_status, reason=str(exc))
                flux_unverified += 1
            except (ImportError, RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
                edit_record.update(status="error", error_type=type(exc).__name__, error=str(exc))
                errors += 1
            if edit_record["status"] == "error":
                flux_editor.release()
            write_record(flux_output, edit_record, trace_stage="FLUX edit result")
            finish_memory_edit(memory, image, edit_record)

    summary = {"attempted": attempted, "accepted": accepted, "errors": errors,
               "skipped_existing": skipped, "output": str(output_path)}
    if selection_path is not None:
        summary.update(selected=selected, no_selection=no_selection, selection_output=str(selection_path))
    if code_path is not None:
        summary.update(code_executed=code_executed, code_unverified=code_unverified, code_output=str(code_path))
    if segmentation_path is not None:
        summary.update(masks_ready=masks_ready, masks_unverified=masks_unverified,
                       segmentation_output=str(segmentation_path))
    if flux_path is not None:
        summary.update(flux_edited=flux_edited, flux_unverified=flux_unverified, flux_output=str(flux_path))
    if instruct_path is not None:
        summary.update(instruct_edited=instruct_edited, instruct_unverified=instruct_unverified,
                       instruct_output=str(instruct_path))
    print(summary)
    validation_status = 0
    if postprocess:
        for editor in (flux_editor, instruct_editor):
            if editor is not None:
                editor.release()
        segmenter = None
        validation_status = run_saved_validations(args, dataset_root, selection_path, settings, memory, only_image,
                                                  batch=batch)
    return 1 if validation_status or (errors and not coverage) else 0


if __name__ == "__main__":
    raise SystemExit(main())
