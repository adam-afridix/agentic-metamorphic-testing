"""Individual Ollama stages for VisDrone MR generation."""

import json
import urllib.error
import urllib.request
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel

from .prompt_builder import (
    OUTPUT_SCHEMA,
    SCENE_SCHEMA,
    build_messages,
    build_retrieval_messages,
    build_scene_messages,
)
from .records import (
    CandidateMR, ImageCandidateSet, ScenarioAlignmentDecision, SceneDescription, SelectionDecision,
    SingleCandidateProposal, validate_candidate,
)
from .reference_documents import MRReferences
from .visdrone_test_loader import TestImage


StructuredDecision = TypeVar("StructuredDecision", bound=BaseModel)


class OllamaStages:
    def __init__(self, *, host: str, model: str, timeout_s: int, num_ctx: int):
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
                            history: list[dict] | None = None) -> list[CandidateMR]:
        examples = "\n\n".join(selected_entries.values())
        response_type = SingleCandidateProposal if single_candidate else ImageCandidateSet
        response = self._chat(
            build_messages(image, context, refs, examples, single_candidate=single_candidate, history=history),
            SingleCandidateProposal.model_json_schema() if single_candidate else OUTPUT_SCHEMA,
            encoded_image=None, temperature=0.4, stage="MR generation", release_model=release_model,
        )
        try:
            result = response_type.model_validate_json(response)
            if result.image_id != image.image_id:
                raise ValueError(f"Returned image_id {result.image_id!r}, expected {image.image_id!r}")
            for candidate in result.candidates:
                validate_candidate(candidate, image_width=image.width, image_height=image.height)
        except ValueError as exc:
            raise ValueError(f"Invalid MR candidates from {self.model}: {exc}") from exc
        return result.candidates

    def select_candidate(self, messages: list[dict], candidate_ids: list[str]) -> SelectionDecision:
        schema = SelectionDecision.model_json_schema()
        schema["properties"]["selected_candidate_id"]["enum"] = [*candidate_ids, None]
        response = self._chat(
            messages, schema, encoded_image=None, temperature=0.0, stage="MR selection",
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
                       release_model: bool = True) -> StructuredDecision:
        response = self._chat(
            messages, response_type.model_json_schema(),
            encoded_images=[source_image, follow_up_image], temperature=0.0,
            stage=stage, release_model=release_model, think=False,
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
              seed: int | None = None) -> str:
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
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama {stage} request failed for {self.model}: {exc}") from exc
        return payload.get("message", {}).get("content", "")
