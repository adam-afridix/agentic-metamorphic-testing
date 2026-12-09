"""Propose post-edit FLUX boxes for independent annotation verification."""

from inspect import signature
from math import ceil, floor, isfinite
from pathlib import Path

from PIL import Image

from .detector_test import corners, overlap
from .model_io import model_call
from .visdrone_test_loader import CLASS_NAMES


CLASS_QUERIES = {
    "people": "person",
    "motor": "motorcycle",
    "awning-tricycle": "auto rickshaw",
}


class GroundingDino:
    def __init__(self, checkpoint: Path, settings: dict):
        if not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"Download the Grounding DINO snapshot into {checkpoint}")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = settings["device"]
        if self.device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True,
        ).to(self.device).eval()
        self.postprocess = self.processor.post_process_grounded_object_detection
        self.threshold_key = "threshold" if "threshold" in signature(self.postprocess).parameters else "box_threshold"
        self.thresholds = {self.threshold_key: settings["box_threshold"], "text_threshold": settings["text_threshold"]}

    def predict(self, crop: Image.Image, query: str) -> list[tuple]:
        self.model.to(self.device)
        inputs = self.processor(images=crop, text=query, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            result = self.postprocess(outputs, inputs["input_ids"],
                                      target_sizes=[(crop.height, crop.width)], **self.thresholds)[0]
        phrases = result["text_labels"] if "text_labels" in result else result["labels"]
        return list(zip(result["boxes"].cpu().tolist(), result["scores"].cpu().tolist(), phrases))


def propose_flux_boxes(predictor: GroundingDino, image, follow_up: Path, mask_path: Path,
                       mr: dict, settings: dict) -> dict:
    params = mr["parameters"]
    operation = params["operation"]
    class_name = params["class_name"]
    if class_name not in CLASS_NAMES:
        raise ValueError(f"Unsupported VisDrone class: {class_name}")
    query = CLASS_QUERIES.get(class_name, class_name) + "."

    with Image.open(follow_up) as edited, Image.open(mask_path) as mask_file:
        expected_size = (image.width, image.height)
        if edited.size != expected_size or mask_file.size != expected_size:
            raise ValueError("Follow-up, source, and mask dimensions must match")
        mask = mask_file.convert("L")
        bounds = mask.getbbox()
        if bounds is None:
            raise ValueError("The FLUX mask is empty")
        left, top, right, bottom = bounds
        pad = settings["crop_padding_px"]
        crop_box = (max(0, left - pad), max(0, top - pad),
                    min(image.width, right + pad), min(image.height, bottom + pad))
        crop = edited.crop(crop_box).convert("RGB")
        with model_call("Grounding DINO", str(settings.get("checkpoint", "Grounding DINO")), query=query,
                        settings=settings, crop_xyxy=crop_box) as call:
            if call is not None:
                call.inputs["image"] = call.image("input", crop)
            detections = predictor.predict(crop, query)
            if call is not None:
                call.output = [{"box_xyxy_crop_pixels": box, "confidence": score, "phrase": phrase}
                               for box, score, phrase in detections]

    proposals = []
    for box, score, phrase in detections:
        if not all(isfinite(value) for value in (*box, score)) or not phrase:
            continue
        x0, y0, x1, y1 = box
        x0, x1 = max(0, x0), min(crop.width, x1)
        y0, y1 = max(0, y0), min(crop.height, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        x0, x1 = x0 + crop_box[0], x1 + crop_box[0]
        y0, y1 = y0 + crop_box[1], y1 + crop_box[1]
        region = mask.crop((floor(x0), floor(y0), ceil(x1), ceil(y1)))
        coverage = 1 - region.histogram()[0] / (region.width * region.height)
        if coverage < settings["min_mask_coverage"]:
            continue
        normalized = [(x0 + x1) / (2 * image.width), (y0 + y1) / (2 * image.height),
                      (x1 - x0) / image.width, (y1 - y0) / image.height]
        original_refs = [item["instance_ref"] for item in image.instances
                         if overlap(corners(item["box_xywh_norm"]), corners(normalized)) >= 0.5]
        proposals.append({"class_name": class_name, "box_xywh_norm": normalized,
                          "box_xyxy_pixels": [x0, y0, x1, y1], "confidence": score, "matched_phrase": phrase,
                          "mask_coverage": coverage, "overlapping_source_refs": original_refs})

    proposals.sort(key=lambda item: item["confidence"], reverse=True)
    for index, proposal in enumerate(proposals, start=1):
        proposal["instance_ref"] = f"flux-proposal:{index}"
    return {"status": "approved", "operation": operation, "class_query": query, "target_ref": params.get("target_ref"),
            "expected_new_count": int(params["count"]) if operation in {"insert", "replace"} else 0,
            "crop_xyxy_pixels": crop_box, "mask_xyxy_pixels": bounds, "proposals": proposals}
