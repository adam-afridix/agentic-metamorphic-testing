"""Apply local FLUX Fill edits while preserving the rest of the source frame."""

from __future__ import annotations

from ctypes import CDLL
import gc
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageChops, ImageOps

from .local_checkpoint import require_diffusers_snapshot
from .model_io import model_call
from .visdrone_test_loader import TestImage


class EditNeedsReview(ValueError):
    """The input or result needs review before the edit can be used."""


def crop_axis(start: int, stop: int, extent: int, margin: int, minimum: int) -> tuple[int, int]:
    start, stop = max(0, start - margin), min(extent, stop + margin)
    length = min(extent, max(minimum, stop - start))
    start = max(0, min(start - (length - (stop - start)) // 2, extent - length))
    return start, start + length


class FluxEditor:
    def __init__(self, settings: dict, project_root: Path):
        self.settings = settings
        self.checkpoint = project_root / settings["checkpoint_dir"]
        self.pipeline = None
        self.torch = None
        if settings["quantization_bits"] not in (4, 8):
            raise ValueError("FLUX quantization_bits must be 4 or 8")
        minimum, maximum = settings["min_crop_side_px"], settings["max_crop_side_px"]
        if not 0 < minimum <= maximum or maximum % 16 or settings["context_padding_px"] < 0:
            raise ValueError("FLUX crop bounds must be positive with a maximum divisible by 16 and non-negative context")
        if settings["num_inference_steps"] < 1 or not 1 <= settings["max_sequence_length"] <= 512:
            raise ValueError("FLUX requires at least one inference step and a sequence length from 1 to 512")

    def load(self) -> None:
        require_diffusers_snapshot(self.checkpoint, "FLUX", components={
            "transformer": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model",
            "text_encoder": "model", "text_encoder_2": "model",
        })
        try:
            import torch
            from diffusers import BitsAndBytesConfig, FluxFillPipeline, FluxTransformer2DModel
            from transformers import BitsAndBytesConfig as TextQuantizationConfig
            from transformers import T5EncoderModel
        except ImportError as exc:
            raise RuntimeError("Install the optional FLUX dependencies described in README.md") from exc

        device = torch.device(self.settings["device"])
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The configured quantized FLUX pipeline requires NVIDIA CUDA")
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        self.torch, self.device = torch, device
        torch.cuda.reset_peak_memory_stats(device)
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if self.settings["quantization_bits"] == 8:
            options = {"load_in_8bit": True}
        else:
            options = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": dtype}

        quantized_loading = {"local_files_only": True, "torch_dtype": dtype,
                             "device_map": {"": str(device)}, "use_safetensors": True}
        transformer = FluxTransformer2DModel.from_pretrained(
            self.checkpoint, subfolder="transformer",
            quantization_config=BitsAndBytesConfig(**options), **quantized_loading,
        )
        text_encoder = T5EncoderModel.from_pretrained(
            self.checkpoint, subfolder="text_encoder_2",
            quantization_config=TextQuantizationConfig(**options), **quantized_loading,
        )
        pipeline = FluxFillPipeline.from_pretrained(
            self.checkpoint, transformer=transformer, text_encoder_2=text_encoder,
            torch_dtype=dtype, local_files_only=True, use_safetensors=True,
        )
        pipeline.enable_model_cpu_offload(device=device)
        self.dtype = str(dtype)
        self.peak_load_vram_bytes = torch.cuda.max_memory_reserved(device)
        self.pipeline = pipeline

    def release(self) -> None:
        had_pipeline = self.pipeline is not None
        if had_pipeline:
            # The bitsandbytes 8-bit components remain on the GPU under model offload.
            self.pipeline.remove_all_hooks()
            self.pipeline = None
            gc.collect()
        if self.torch is not None:
            with self.torch.cuda.device(self.device):
                self.torch.cuda.empty_cache()
        if had_pipeline:
            # FLUX's repeated checkpoint loads can leave large free CPU arenas resident on glibc.
            trim = getattr(CDLL(None), "malloc_trim", None)
            if trim is not None:
                trim(0)

    def inpaint(self, image: Image.Image, mask: Image.Image, prompt: str) -> tuple[Image.Image, dict]:
        if self.pipeline is None:
            self.load()
        settings = self.settings
        self.torch.cuda.reset_peak_memory_stats(self.device)
        generator = self.torch.Generator(device="cpu").manual_seed(settings["seed"])
        with self.torch.inference_mode():
            result = self.pipeline(
                image=image, mask_image=mask, prompt=prompt, generator=generator,
                width=image.width, height=image.height, guidance_scale=settings["guidance_scale"],
                num_inference_steps=settings["num_inference_steps"],
                max_sequence_length=settings["max_sequence_length"],
            ).images[0]
        return result, {
            "dtype": self.dtype,
            "torch_peak_load_reserved_vram_bytes": self.peak_load_vram_bytes,
            "torch_peak_reserved_vram_bytes": self.torch.cuda.max_memory_reserved(self.device),
        }

    @staticmethod
    def focused_prompt(prompt: str, operation: str | None, class_name: str | None) -> str:
        if operation != "remove":
            return prompt.strip()
        target = (class_name or "object").strip()
        return (
            f"Remove only the {target} inside the white masked region. Fill the region with the background "
            "that continues from immediately around it, matching the local ground, surface texture, color, "
            "and lighting. Preserve every unmasked pixel and every nearby vehicle, object, road marking, "
            "and shadow exactly as shown; do not alter, replace, move, or restyle any other object. "
            f"Requested edit details: {prompt.strip()}"
        )

    def edit(self, source: TestImage, mask_path: Path, prompt: str, output_path: Path,
             *, operation: str | None = None, class_name: str | None = None) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise EditNeedsReview("The selected MR has no FLUX prompt")
        prompt = self.focused_prompt(prompt, operation, class_name)
        with Image.open(source.image_path) as image_file, Image.open(mask_path) as mask_file:
            image, mask = image_file.convert("RGB"), mask_file.convert("L")
        if image.size != (source.width, source.height) or mask.size != image.size:
            raise EditNeedsReview("The FLUX mask and source image dimensions must match")
        histogram = mask.histogram()
        bounds = mask.getbbox()
        if not bounds or sum(histogram[1:255]) or not histogram[0]:
            raise EditNeedsReview("FLUX requires a binary mask with both editable and protected pixels")

        x0, y0, x1, y1 = bounds
        margin, minimum = self.settings["context_padding_px"], self.settings["min_crop_side_px"]
        left, right = crop_axis(x0, x1, image.width, margin, minimum)
        top, bottom = crop_axis(y0, y1, image.height, margin, minimum)
        crop = (left, top, right, bottom)
        width, height = right - left, bottom - top
        pad_x, pad_y = ceil(width / 16) * 16 - width, ceil(height / 16) * 16 - height
        if max(width + pad_x, height + pad_y) > self.settings["max_crop_side_px"]:
            raise EditNeedsReview("Masked region with context exceeds the configured FLUX crop limit")

        context, crop_mask = image.crop(crop), mask.crop(crop)
        padded_image = Image.fromarray(np.pad(np.asarray(context), ((0, pad_y), (0, pad_x), (0, 0)), mode="edge"))
        padded_mask = ImageOps.expand(crop_mask, (0, 0, pad_x, pad_y), fill=0)
        with model_call("FLUX Fill", self.settings.get("model", str(self.checkpoint)), prompt=prompt, settings=self.settings,
                        crop_xyxy=crop) as call:
            if call is not None:
                call.inputs.update(image=call.image("input", padded_image),
                                   mask=call.image("input-mask", padded_mask))
            generated, metrics = self.inpaint(padded_image, padded_mask, prompt)
            if call is not None:
                call.output = {"image": call.image("output", generated, output=True), **metrics}
        if generated.size != padded_image.size:
            raise RuntimeError("FLUX returned an unexpected image size")
        edited_crop = Image.composite(generated.convert("RGB").crop((0, 0, width, height)), context, crop_mask)
        if ImageChops.difference(edited_crop, context).getbbox() is None:
            raise EditNeedsReview("FLUX did not change any editable pixels")
        image.paste(edited_crop, (left, top))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output_path.parent, suffix=".png", delete=False) as file:
            temporary = Path(file.name)
        try:
            image.save(temporary)
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"status": "edited", "review_status": "pending", "image_path": str(output_path),
                "crop_xyxy": list(crop), "inference_size_wh": list(padded_image.size), **metrics}
