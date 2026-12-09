"""Apply a scene-wide instruction with a local InstructPix2Pix checkpoint."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageChops

from .local_checkpoint import require_diffusers_snapshot
from .model_io import model_call
from .records import CandidateMR, validate_candidate
from .visdrone_test_loader import TestImage


class InstructNeedsReview(ValueError):
    """The attempted edit needs review before it can be used."""


class InstructEditor:
    def __init__(self, settings: dict, project_root: Path):
        self.settings = settings
        self.checkpoint = project_root / settings["checkpoint_dir"]
        self.pipeline = None
        self.torch = None
        if settings["precision"] not in {"fp16", "fp32"}:
            raise ValueError("precision must be fp16 or fp32")
        for field in ("max_long_edge_px", "num_inference_steps", "seed"):
            if type(settings[field]) is not int:
                raise ValueError(f"{field} must be an integer")
        if settings["max_long_edge_px"] < 8 or settings["max_long_edge_px"] % 8:
            raise ValueError("max_long_edge_px must be a positive multiple of 8")
        if settings["num_inference_steps"] < 1 or not 0 <= settings["seed"] < 2**64:
            raise ValueError("Use a positive number of inference steps and an unsigned 64-bit seed")
        for field in ("guidance_scale", "image_guidance_scale"):
            if not math.isfinite(settings[field]) or settings[field] < 1:
                raise ValueError(f"{field} must be finite and at least 1")

    def load(self) -> None:
        require_diffusers_snapshot(self.checkpoint, "InstructPix2Pix", variant=self.settings["variant"],
                                   components={"unet": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model",
                                               "text_encoder": "model", "safety_checker": "model"})
        try:
            import torch
            from diffusers import StableDiffusionInstructPix2PixPipeline
        except ImportError as exc:
            raise RuntimeError("Install the InstructPix2Pix dependencies described in README.md") from exc
        device = torch.device(self.settings["device"])
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("InstructPix2Pix is configured for CUDA but PyTorch cannot access it")
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type != "cpu" or self.settings["precision"] != "fp32":
            raise ValueError("Use CUDA, or configure CPU with fp32 precision")
        self.torch, self.device = torch, device
        dtype = torch.float16 if self.settings["precision"] == "fp16" else torch.float32
        self.pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            self.checkpoint, torch_dtype=dtype, variant=self.settings["variant"],
            local_files_only=True, use_safetensors=True,
        ).to(device)
        self.peak_load_vram_bytes = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None

    def release(self) -> None:
        self.pipeline = None
        if self.torch is not None and self.device.type == "cuda":
            with self.torch.cuda.device(self.device):
                self.torch.cuda.empty_cache()

    def infer(self, image: Image.Image, instruction: str) -> tuple[Image.Image, dict]:
        if self.pipeline is None:
            self.load()
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(self.device)
        generator = self.torch.Generator(device="cpu").manual_seed(self.settings["seed"])
        with self.torch.inference_mode():
            result = self.pipeline(
                prompt=instruction, image=image, generator=generator,
                guidance_scale=self.settings["guidance_scale"],
                image_guidance_scale=self.settings["image_guidance_scale"],
                num_inference_steps=self.settings["num_inference_steps"],
            )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            raise InstructNeedsReview("The checkpoint safety checker flagged the generated image")
        metrics = {}
        if self.device.type == "cuda":
            metrics = {
                "torch_peak_load_reserved_vram_bytes": self.peak_load_vram_bytes,
                "torch_peak_reserved_vram_bytes": self.torch.cuda.max_memory_reserved(self.device),
            }
        return result.images[0], metrics

    def edit(self, source: TestImage, selected_mr: dict, output_path: Path) -> dict:
        mr = CandidateMR.model_validate(selected_mr)
        if mr.type != "instruct_edit":
            raise ValueError("InstructPix2Pix requires an instruct_edit MR")
        validate_candidate(mr)
        with Image.open(source.image_path) as image_file:
            original = image_file.convert("RGB")
        if original.size != (source.width, source.height):
            raise ValueError("Source image dimensions changed after loading its labels")
        image = original.copy()
        max_edge = self.settings["max_long_edge_px"]
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        width, height = image.size
        pad_x, pad_y = -width % 8, -height % 8
        padded = Image.fromarray(np.pad(np.asarray(image), ((0, pad_y), (0, pad_x), (0, 0)), mode="edge"))
        instruction = mr.parameters["instruction"]
        with model_call("InstructPix2Pix", self.settings.get("model", str(self.checkpoint)), instruction=instruction,
                        settings=self.settings) as call:
            if call is not None:
                call.inputs["image"] = call.image("input", padded)
            generated, metrics = self.infer(padded, instruction)
            if call is not None:
                call.output = {"image": call.image("output", generated, output=True), **metrics}
        if generated.size != padded.size:
            raise RuntimeError("InstructPix2Pix returned an unexpected image size")
        edited = generated.convert("RGB").crop((0, 0, width, height))
        if ImageChops.difference(edited, image).getbbox() is None:
            raise InstructNeedsReview("InstructPix2Pix did not change the image")
        if edited.size != original.size:
            edited = edited.resize(original.size, Image.Resampling.LANCZOS)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output_path.parent, suffix=".png", delete=False) as file:
            temporary = Path(file.name)
        try:
            edited.save(temporary)
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"status": "edited", "review_status": "pending", "image_path": str(output_path),
                "image_size_wh": list(original.size), "inference_size_wh": list(padded.size),
                "resized_for_inference": image.size != original.size, **metrics}
