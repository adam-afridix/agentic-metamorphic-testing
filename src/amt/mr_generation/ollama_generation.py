"""Individual Ollama stages for VisDrone MR generation."""

import base64
import json
import re
import urllib.error
import urllib.request
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel

from .generation_schema import generation_schema
from .model_io import model_call, trace_result
from .prompt_builder import (
    SCENE_SCHEMA,
    build_messages,
    build_retrieval_messages,
    build_scene_messages,
)
from .records import (
    CandidateMR, ImageCandidateSet, ScenarioAlignmentDecision, SceneDescription, SelectionDecision,
    SingleCandidateProposal, validate_generated_candidate,
)
from .reference_documents import MRReferences
from .visdrone_test_loader import TestImage


StructuredDecision = TypeVar("StructuredDecision", bound=BaseModel)


class OllamaStages:
    def __init__(self, *, host: str, model: str, timeout_s: int, num_ctx: int,
                 show_model_output: bool = False, generation_max_attempts: int = 5):
        endpoint = urlsplit(host)
        if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Configure a loopback Ollama address for local inference")
        tag = model.rpartition(":")[2].lower()
        if tag == "cloud" or tag.endswith("-cloud"):
            raise ValueError(f"Configure a local Ollama model instead of {model}")
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self.show_model_output = show_model_output
        if type(generation_max_attempts) is not int or generation_max_attempts < 1:
            raise ValueError("generation_max_attempts must be a positive integer")
        self.generation_max_attempts = generation_max_attempts

    def check_models_available(self, models: list[str]) -> None:
        """Check the local model registry before starting a dataset run."""
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=min(self.timeout_s, 10)) as response:
                payload = json.load(response)
            available = {
                self._normalize_model_tag(entry["model"] if "model" in entry else entry["name"])
                for entry in payload["models"]
            }
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Cannot reach local Ollama at {self.host}: {exc}") from exc
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise RuntimeError(f"Invalid model list from local Ollama at {self.host}") from exc

        missing = [model for model in dict.fromkeys(models) if self._normalize_model_tag(model) not in available]
        if missing:
            commands = "\n".join(f"  ollama pull {model}" for model in missing)
            raise RuntimeError(f"Missing local Ollama models. Pull them before running:\n{commands}")

    @staticmethod
    def _normalize_model_tag(model: str) -> str:
        tag = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
        return tag.casefold()

    def describe_scene(self, image: TestImage, context: str, encoded_image: str) -> SceneDescription:
        response = self._chat(
            build_scene_messages(context), SCENE_SCHEMA, encoded_image=encoded_image,
            temperature=0.0, stage="scene description",
        )
        try:
            scene = SceneDescription.model_validate_json(response)
        except ValueError as exc:
            raise ValueError(f"Invalid scene description for {image.image_id}: {exc}") from exc
        if scene.image_id != image.image_id:
            raise ValueError(f"Scene described image_id {scene.image_id!r}, expected {image.image_id!r}")
        return scene

    def retrieve_mrs(self, context: str, refs: MRReferences, encoded_image: str | None, *,
                     release_model: bool = False) -> dict[str, str]:
        selection = self._chat(
            build_retrieval_messages(context, refs), refs.predefined.selection_schema(),
            encoded_image=encoded_image, temperature=0.0, stage="MR retrieval", release_model=release_model,
        )
        try:
            return refs.predefined.resolve_selection(json.loads(selection))
        except json.JSONDecodeError as exc:
            raise ValueError("Ollama MR retrieval returned invalid JSON") from exc

    def generate_candidates(self, image: TestImage, context: str, refs: MRReferences,
                            selected_entries: dict[str, str], *,
                            single_candidate: bool = False, release_model: bool = False,
                            history: list[dict] | None = None,
                            coverage_summary: dict | None = None, goal: str | None = None,
                            prefer_automatic_oracle: bool = False) -> list[CandidateMR]:
        examples = "\n\n".join(selected_entries.values())
        messages = build_messages(image, context, refs, examples, single_candidate=single_candidate, history=history,
                                  coverage_summary=coverage_summary, goal=goal)
        if prefer_automatic_oracle:
            messages[0]["content"] += (
                "\nFor this detector run, use constant borders for rotations and translations to avoid copying "
                "objects. Use clip_and_keep for crops to label all visible parts of annotated objects."
            )
        schema = generation_schema(image, single_candidate=single_candidate,
                                   prefer_automatic_oracle=prefer_automatic_oracle)
        base_messages = messages
        rejections = []
        for attempt in range(1, self.generation_max_attempts + 1):
            response = self._chat(
                messages, schema, temperature=0.4, release_model=release_model,
                stage=f"MR generation for {image.image_id} (attempt {attempt}/{self.generation_max_attempts})",
            )
            try:
                proposal = json.loads(response)
                if single_candidate and isinstance(proposal, dict) and "candidates" not in proposal:
                    candidates = [CandidateMR.model_validate(proposal)]
                else:
                    response_type = SingleCandidateProposal if single_candidate else ImageCandidateSet
                    result = response_type.model_validate(proposal)
                    if result.image_id != image.image_id:
                        raise ValueError(f"Returned image_id {result.image_id!r}, expected {image.image_id!r}")
                    candidates = result.candidates
                for number, candidate in enumerate(candidates, start=1):
                    validate_generated_candidate(candidate, image, number)
                trace_result("MR proposal parsing", {"status": "accepted", "attempt": attempt,
                             "model": self.model, "goal": goal, "candidates": [item.model_dump() for item in candidates]})
                return candidates
            except ValueError as exc:
                trace_result("MR proposal parsing", {"status": "rejected", "attempt": attempt,
                             "model": self.model, "reason": str(exc)})
                if attempt == self.generation_max_attempts:
                    raise ValueError(f"Invalid MR candidates from {self.model} after {attempt} attempts: {exc}") from exc
                reason = str(exc)[:800]
                if reason not in rejections:
                    rejections.append(reason)
                issues = "\n".join(f"- {issue}" for issue in rejections)
                messages = [
                    *base_messages,
                    {"role": "assistant", "content": response[:4000]},
                    {"role": "user", "content": (
                        f"Validation issues to correct:\n{issues}\n"
                        "Return corrected JSON in the requested schema. For a targeted edit, copy an exact instance_ref "
                        "from this image. Use the fields for the chosen operation and omit class_id."
                    )},
                ]

    def select_candidate(self, messages: list[dict], candidate_ids: list[str], *,
                         stage: str = "MR selection") -> SelectionDecision:
        schema = SelectionDecision.model_json_schema()
        null_choice = {"type": "null"}
        schema["properties"]["selected_candidate_id"] = {"anyOf": [
            {"type": "string", "enum": candidate_ids}, null_choice,
        ]} if candidate_ids else null_choice
        response = self._chat(
            messages, schema, encoded_image=None, temperature=0.0, stage=stage,
            release_model=True, think=False,
        )
        try:
            decision = SelectionDecision.model_validate_json(response)
            if decision.selected_candidate_id is not None and decision.selected_candidate_id not in candidate_ids:
                raise ValueError(f"Unknown candidate ID {decision.selected_candidate_id!r}")
        except ValueError as exc:
            raise ValueError(f"Invalid MR selection from {self.model}: {exc}") from exc
        return decision

    def assess_scenario_alignment(self, messages: list[dict], *, source_image: str,
                                  follow_up_image: str) -> ScenarioAlignmentDecision:
        return self.compare_images(
            messages, ScenarioAlignmentDecision, source_image=source_image,
            follow_up_image=follow_up_image, stage="scenario alignment",
        )

    def compare_images(self, messages: list[dict], response_type: type[StructuredDecision], *,
                       source_image: str, follow_up_image: str, stage: str,
                       release_model: bool = True, max_tokens: int | None = None) -> StructuredDecision:
        response = self._chat(
            messages, response_type.model_json_schema(),
            encoded_images=[source_image, follow_up_image], temperature=0.0,
            stage=stage, release_model=release_model, think=False, max_tokens=max_tokens,
        )
        try:
            return response_type.model_validate_json(response)
        except ValueError as exc:
            raise ValueError(f"Invalid {stage} from {self.model}: {exc}") from exc

    def assess_text(self, messages: list[dict], response_type: type[StructuredDecision], *,
                    stage: str, temperature: float, seed: int, release_model: bool = True) -> StructuredDecision:
        response = self._chat(messages, response_type.model_json_schema(), stage=stage,
                              temperature=temperature, seed=seed, release_model=release_model, think=False)
        try:
            return response_type.model_validate_json(response)
        except ValueError as exc:
            raise ValueError(f"Invalid {stage} from {self.model}: {exc}") from exc

    def _chat(self, messages: list[dict], schema: dict, *, encoded_image: str | None = None,
              encoded_images: list[str] | None = None,
              temperature: float, stage: str, release_model: bool = False, think: bool | None = None,
              seed: int | None = None, max_tokens: int | None = None) -> str:
        if encoded_image is not None:
            encoded_images = [encoded_image]
        if encoded_images:
            messages = [*messages[:-1], {**messages[-1], "images": encoded_images}]
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
        }
        if release_model:
            body["keep_alive"] = 0
        if think is not None:
            body["think"] = think
        if seed is not None:
            body["options"]["seed"] = seed
        if max_tokens is not None:
            body["options"]["num_predict"] = max_tokens
        with model_call(stage, self.model) as call:
            if call is not None:
                logged_messages = []
                for message in messages:
                    logged_message = dict(message)
                    if "images" in message:
                        files = []
                        for index, encoded in enumerate(message["images"], start=1):
                            data = base64.b64decode(encoded)
                            extension = "png" if data.startswith(b"\x89PNG\r\n\x1a\n") else "jpg"
                            path = call.artifact(f"input-{len(logged_messages) + 1}-{index}.{extension}")
                            path.write_bytes(data)
                            files.append(path.name)
                        logged_message["images"] = files
                    logged_messages.append(logged_message)
                call.inputs.update(body, messages=logged_messages)
                prompt = call.artifact("prompt.txt")
                prompt.write_text("\n\n".join(f"[{message['role']}]\n{message['content']}"
                                             for message in logged_messages) + "\n", encoding="utf-8")
                call.inputs["prompt_file"] = prompt.name
            raw = self._request_chat(body, stage)
            content = raw.strip()
            fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", content, re.IGNORECASE | re.DOTALL)
            if fenced:
                content = fenced.group(1)
            if call is not None:
                call.record["response_text"] = raw
            if call is None and not self.show_model_output:
                return content
            try:
                output = json.loads(content)
            except json.JSONDecodeError:
                output = content
            if call is not None:
                call.output = output
        if self.show_model_output:
            formatted = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2)
            print(f"\n[{stage}] {self.model}\n{formatted or '(empty response)'}", flush=True)
        return content

    def _request_chat(self, body: dict, stage: str) -> str:
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Ollama {stage} request failed for {self.model}: {exc}. {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama {stage} request failed for {self.model}: {exc}") from exc
        return payload.get("message", {}).get("content", "")
