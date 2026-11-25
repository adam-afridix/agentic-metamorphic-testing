"""Text-only Ollama adapter for Qwen3:8B; consumes labels, not image pixels."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .prompt_builder import OUTPUT_SCHEMA
from .records import ImageCandidateSet, validate_candidate
from .visdrone_test_loader import TestImage
from .reference_documents import MRReferences
from .prompt_builder import build_messages


class OllamaQwen3TextGenerator:
    def __init__(self, host: str, model: str, timeout_s: int = 300, num_ctx: int = 16384):
        self.host, self.model = host.rstrip("/"), model
        self.timeout_s, self.num_ctx = timeout_s, num_ctx

    def generate(self, image: TestImage, refs: MRReferences) -> ImageCandidateSet:
        messages = build_messages(image, refs, include_image=False)
        request_body = {
            "model": self.model,
            "messages": [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else m["content"][0]["text"]} for m in messages],
            "stream": False,
            "format": OUTPUT_SCHEMA,
            "options": {"temperature": 0.4, "num_ctx": self.num_ctx},
        }
        return self._call(request_body, image.image_id)

    def _call(self, body: dict, image_id: str) -> ImageCandidateSet:
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        text = payload.get("message", {}).get("content", "")
        candidates = ImageCandidateSet.model_validate_json(text)
        if candidates.image_id != image_id:
            raise ValueError(f"Model returned image_id {candidates.image_id!r}, expected {image_id!r}")
        for candidate in candidates.candidates:
            validate_candidate(candidate, image_width=image.width, image_height=image.height)
        return candidates

