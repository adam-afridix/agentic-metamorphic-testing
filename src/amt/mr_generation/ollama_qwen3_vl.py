"""Image-capable Ollama adapter for Qwen3-VL."""

from .ollama_generation import generate_with_ollama
from .records import GenerationResult
from .reference_documents import MRReferences
from .visdrone_test_loader import TestImage


class OllamaQwen3VLGenerator:
    def __init__(self, host: str, model: str, timeout_s: int = 300, num_ctx: int = 16384):
        self.host, self.model = host.rstrip("/"), model
        self.timeout_s, self.num_ctx = timeout_s, num_ctx

    def generate(self, image: TestImage, refs: MRReferences) -> GenerationResult:
        return generate_with_ollama(
            image, refs, host=self.host, model=self.model, timeout_s=self.timeout_s,
            num_ctx=self.num_ctx, include_image=True,
        )

