"""Run scene description, catalog retrieval, and candidate generation through Ollama."""

import base64
import json
import urllib.error
import urllib.request

from .prompt_builder import (
    OUTPUT_SCHEMA,
    SCENE_SCHEMA,
    build_messages,
    build_retrieval_messages,
    build_scene_messages,
    image_context,
)
from .records import GenerationResult, ImageCandidateSet, SceneDescription, validate_candidate
from .reference_documents import MRReferences
from .visdrone_test_loader import TestImage


def generate_with_ollama(image: TestImage, refs: MRReferences, *, host: str, model: str,
                         timeout_s: int, num_ctx: int, include_image: bool) -> GenerationResult:
    context = image_context(image)
    encoded_image = base64.b64encode(image.image_path.read_bytes()).decode("ascii") if include_image else None

    def chat(messages: list[dict], schema: dict, *, temperature: float, stage: str) -> str:
        if encoded_image is not None:
            messages[-1]["images"] = [encoded_image]
        body = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        request = urllib.request.Request(
            f"{host}/api/chat", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama {stage} request failed: {exc}") from exc
        return payload.get("message", {}).get("content", "")

    scene = None
    if include_image:
        scene_response = chat(build_scene_messages(context), SCENE_SCHEMA,
                              temperature=0.0, stage="scene description")
        try:
            scene = SceneDescription.model_validate_json(scene_response)
        except ValueError as exc:
            raise ValueError(f"Invalid scene description for {image.image_id}: {exc}") from exc
        if scene.image_id != image.image_id:
            raise ValueError(f"Scene described image_id {scene.image_id!r}, expected {image.image_id!r}")
        context = f"{context}\n\nVLM SCENE DESCRIPTION:\n{scene.model_dump_json()}"

    selection = chat(build_retrieval_messages(context, refs), refs.predefined.selection_schema(),
                     temperature=0.0, stage="MR retrieval")
    try:
        selected_entries = refs.predefined.resolve_selection(json.loads(selection))
    except json.JSONDecodeError as exc:
        raise ValueError("Ollama MR retrieval returned invalid JSON") from exc

    examples = "\n\n".join(selected_entries.values())
    result = ImageCandidateSet.model_validate_json(
        chat(build_messages(image, context, refs, examples), OUTPUT_SCHEMA,
             temperature=0.4, stage="MR generation")
    )
    if result.image_id != image.image_id:
        raise ValueError(f"Model returned image_id {result.image_id!r}, expected {image.image_id!r}")
    for candidate in result.candidates:
        validate_candidate(candidate, image_width=image.width, image_height=image.height)
    return GenerationResult(image_id=result.image_id, candidates=result.candidates,
                            scene_description=scene, retrieved_mr_ids=list(selected_entries))
