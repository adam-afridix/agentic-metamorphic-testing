"""Image-capable Ollama adapter; requires an installed Qwen3-VL model tag."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

from .prompt_builder import OUTPUT_SCHEMA, build_messages
from .records import ImageCandidateSet, validate_candidate
from .reference_documents import MRReferences
from .visdrone_test_loader import TestImage


class OllamaQwen3VLGenerator:
    def __init__(self, host: str, model: str, timeout_s: int = 300, num_ctx: int = 16384):
        self.host, self.model = host.rstrip("/"), model
        self.timeout_s, self.num_ctx = timeout_s, num_ctx

    def generate(self, image: TestImage, refs: MRReferences) -> ImageCandidateSet:
        messages = build_messages(image, refs, include_image=True)
        user_text = messages[1]["content"][0]["text"]
        encoded_image = base64.b64encode(image.image_path.read_bytes()).decode("ascii")
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": messages[0]["content"]},
                {"role": "user", "content": user_text, "images": [encoded_image]},
            ],
            "stream": False,
            "format": OUTPUT_SCHEMA,
            "options": {"temperature": 0.4, "num_ctx": self.num_ctx},
        }
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        result = ImageCandidateSet.model_validate_json(payload.get("message", {}).get("content", ""))
        if result.image_id != image.image_id:
            raise ValueError(f"Model returned image_id {result.image_id!r}, expected {image.image_id!r}")
        for candidate in result.candidates:
            validate_candidate(candidate, image_width=image.width, image_height=image.height)
        return result

