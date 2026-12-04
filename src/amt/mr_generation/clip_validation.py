"""Compare two images against their expected visual states using local CLIP."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .model_io import model_call


def similarity_matrix(image_embeds: np.ndarray, text_embeds: np.ndarray) -> np.ndarray:
    image_norms = np.linalg.norm(image_embeds, axis=1, keepdims=True)
    text_norms = np.linalg.norm(text_embeds, axis=1, keepdims=True)
    if (not np.isfinite(image_norms).all() or not np.isfinite(text_norms).all()
            or np.any(image_norms == 0) or np.any(text_norms == 0)):
        raise ValueError("CLIP returned invalid embeddings")
    return np.clip((image_embeds / image_norms) @ (text_embeds / text_norms).T, -1, 1)


class ClipVerifier:
    def __init__(self, settings: dict, project_root: Path):
        self.settings = settings
        self.model = None
        self.checkpoint = project_root / settings["checkpoint_dir"]
        padding = settings["mask_context_px"]
        if type(padding) is not int or padding < 0:
            raise ValueError("clip_validation.mask_context_px must be a nonnegative integer")
        for field, upper_bound in (("min_after_gain", 2), ("min_margin_gain", 4)):
            value = settings[field]
            if value is not None and (type(value) not in {int, float} or not 0 < value <= upper_bound):
                raise ValueError(f"clip_validation.{field} must be null or positive and at most {upper_bound}")

    def load(self) -> None:
        if not (self.checkpoint / "config.json").is_file() or not any(
            (self.checkpoint / file).is_file() for file in ("model.safetensors", "pytorch_model.bin")
        ):
            raise RuntimeError(f"CLIP requires a complete local checkpoint in {self.checkpoint}")
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError("CLIP requires PyTorch and Transformers") from exc
        self.device = torch.device(self.settings["device"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CLIP is configured for CUDA but PyTorch cannot access it")
        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(self.checkpoint, local_files_only=True)
        model = CLIPModel.from_pretrained(self.checkpoint, local_files_only=True)
        self.model = model.to(self.device).eval()

    def infer(self, images: list[Image.Image], descriptions: list[str]) -> tuple[np.ndarray, int]:
        if self.model is None:
            self.load()
        side = self.model.config.vision_config.image_size
        # Preserve the full frame or crop before CLIP's square preprocessing.
        padded = [ImageOps.pad(image, (side, side), method=Image.Resampling.BICUBIC, color=(123, 117, 104))
                  for image in images]
        with model_call("CLIP similarity", self.settings.get("model", str(self.checkpoint)), descriptions=descriptions,
                        image_order=["source", "follow_up"], device=str(self.device)) as call:
            if call is not None:
                call.inputs["images"] = [call.image("source", padded[0]), call.image("follow-up", padded[1])]
            batch = self.processor(images=padded, text=descriptions, return_tensors="pt",
                                   padding=True, truncation=True).to(self.device)
            with self.torch.inference_mode():
                output = self.model(**batch)
            image_embeds = output.image_embeds.float().cpu().numpy()
            text_embeds = output.text_embeds.float().cpu().numpy()
            scores = similarity_matrix(image_embeds, text_embeds)
            dimensions = image_embeds.shape[1]
            if call is not None:
                call.output = {"cosine_similarity": scores.tolist(), "embedding_dimensions": dimensions}
        return scores, dimensions

    def assess(self, source_path: Path, follow_up_path: Path, mr: dict,
               mask_path: Path | None) -> dict:
        parameters = mr["parameters"]
        descriptions = [parameters.get("clip_before"), parameters.get("clip_after")]
        if any(not isinstance(text, str) or not text.strip() for text in descriptions):
            return {"status": "needs_review", "reason": "The selected MR needs both CLIP state descriptions"}
        descriptions = [text.strip() for text in descriptions]
        if descriptions[0].casefold() == descriptions[1].casefold():
            return {"status": "needs_review", "reason": "The two CLIP state descriptions must be distinct"}
        with Image.open(source_path) as source, Image.open(follow_up_path) as follow_up:
            images = [source.convert("RGB"), follow_up.convert("RGB")]
        crop = None
        if mask_path is not None:
            with Image.open(mask_path) as mask:
                if not (images[0].size == images[1].size == mask.size):
                    raise ValueError("CLIP requires matching source, edit, and mask dimensions")
                bounds = mask.convert("L").getbbox()
            if bounds is None:
                raise ValueError("CLIP mask has no edit region")
            width, height = images[0].size
            pad = self.settings["mask_context_px"]
            x0, y0, x1, y1 = bounds
            crop = [max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)]
            images = [image.crop(crop) for image in images]

        matrix, feature_count = self.infer(images, descriptions)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            raise ValueError("CLIP must return a finite 2 by 2 score matrix")
        original_before, original_after = matrix[0]
        edited_before, edited_after = matrix[1]
        after_gain = float(edited_after - original_after)
        margin_gain = float((edited_after - edited_before) - (original_after - original_before))
        after_threshold, margin_threshold = self.settings["min_after_gain"], self.settings["min_margin_gain"]
        status = "needs_review"
        if after_threshold is None or margin_threshold is None:
            reason = "CLIP thresholds have not been calibrated"
        elif after_gain >= after_threshold and margin_gain >= margin_threshold:
            status, reason = "pass", "Both CLIP similarity gains meet the configured thresholds"
        else:
            reason = "At least one CLIP similarity gain is below its threshold"
        return {
            "status": status, "reason": reason, "image_order": ["source", "follow_up"],
            "text_order": ["before", "after"], "descriptions": descriptions,
            "embedding_dimensions": feature_count, "cosine_similarity": matrix.tolist(),
            "after_similarity_gain": after_gain, "after_vs_before_margin_gain": margin_gain,
            "crop_xyxy": crop,
        }
