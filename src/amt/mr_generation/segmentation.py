"""Prepare FLUX edit masks from the selected MR and the source annotations."""

from __future__ import annotations

import json
from math import ceil, floor
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from .model_io import model_call
from .visdrone_test_loader import TestImage


COCO_ALIASES = {"pedestrian": "person", "people": "person", "motor": "motorcycle"}


class MaskNeedsReview(ValueError):
    """The source evidence is insufficient to produce a reliable edit mask."""


def pixel_box(instance: dict, image: TestImage) -> tuple[int, int, int, int]:
    cx, cy, w, h = instance["box_xywh_norm"]
    return (
        max(0, min(image.width, floor((cx - w / 2) * image.width))),
        max(0, min(image.height, floor((cy - h / 2) * image.height))),
        max(0, min(image.width, ceil((cx + w / 2) * image.width))),
        max(0, min(image.height, ceil((cy + h / 2) * image.height))),
    )


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - intersection
    return intersection / union if union > 0 else 0.0


def resolve_target(image: TestImage, parameters: dict) -> dict:
    target_ref = parameters.get("target_ref")
    for instance in image.instances:
        if instance["instance_ref"] == target_ref:
            if parameters["operation"] == "replace":
                if type(parameters.get("count")) is not int or parameters["count"] != 1:
                    raise MaskNeedsReview("One replacement must specify count=1 for its target_ref")
            elif instance["class_name"] != parameters["class_name"]:
                raise MaskNeedsReview("target_ref and class_name identify different object classes")
            return instance
    raise MaskNeedsReview("target_ref must identify an existing VisDrone annotation")


def write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as file:
        temporary = Path(file.name)
    try:
        Image.fromarray(mask.astype(np.uint8) * 255).save(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def configure_dinat_attention() -> None:
    from natten import functional

    if hasattr(functional, "natten2dqkrpb") and hasattr(functional, "natten2dav"):
        return
    from natten.functional import na2d_av, na2d_qk

    # Transformers 4.x uses the names that NATTEN 0.17.5 replaced.
    def qk_with_bias(query, key, bias, kernel_size, dilation):
        return na2d_qk(query, key, kernel_size, dilation=dilation, rpb=bias)

    functional.natten2dqkrpb = qk_with_bias
    functional.natten2dav = na2d_av


class OneFormerMasks:
    def __init__(self, settings: dict, project_root: Path, recovery=None):
        self.settings = settings
        self.checkpoint = project_root / settings["checkpoint_dir"]
        self.model = None
        self.peak_vram_bytes = None
        self.recovery = recovery

    def load(self) -> None:
        if not (self.checkpoint / "config.json").is_file():
            raise RuntimeError(f"Download {self.settings['model']} to {self.checkpoint} before running segmentation")
        if not (self.checkpoint / "coco_panoptic.json").is_file():
            raise RuntimeError(f"Place the OneFormer COCO class metadata in {self.checkpoint / 'coco_panoptic.json'}")
        try:
            import torch
            if "dinat" in self.settings["model"].lower():
                configure_dinat_attention()
            from transformers import (
                CLIPTokenizerFast,
                OneFormerForUniversalSegmentation,
                OneFormerImageProcessor,
                OneFormerProcessor,
            )
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"Cannot load OneFormer dependencies for {self.settings['model']}. "
                f"See the OneFormer setup in README.md for the supported PyTorch and NATTEN versions. Details: {exc}"
            ) from exc
        device = torch.device(self.settings["device"])
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"OneFormer is configured for {device} but PyTorch cannot access CUDA")
        processor_config = json.loads((self.checkpoint / "preprocessor_config.json").read_text(encoding="utf-8"))
        # OneFormer loads class metadata during image processor construction.
        processor_config["repo_path"] = str(self.checkpoint)
        self.processor = OneFormerProcessor(
            image_processor=OneFormerImageProcessor.from_dict(processor_config),
            tokenizer=CLIPTokenizerFast.from_pretrained(self.checkpoint, local_files_only=True),
        )
        model = OneFormerForUniversalSegmentation.from_pretrained(
            self.checkpoint, local_files_only=True, torch_dtype=torch.float32,
        ).eval()
        self.torch, self.device = torch, device
        self.label_ids = {name: label_id for label_id, name in model.config.id2label.items()}
        self.model = model

    def forward(self, inputs) -> SimpleNamespace:
        with self.torch.inference_mode():
            outputs = self.model(**inputs.to(self.device))
            return SimpleNamespace(class_queries_logits=outputs.class_queries_logits.cpu(),
                                   masks_queries_logits=outputs.masks_queries_logits.cpu())

    def predict(self, image: TestImage, mode: str):
        with model_call("OneFormer segmentation", self.settings["model"], task=mode,
                        image_size_wh=[image.width, image.height], settings=self.settings) as call:
            if call is not None:
                call.inputs["image"] = call.copy_image("input", image.image_path)
            result = self._predict(image, mode)
            if call is not None:
                segmentation = result if mode == "semantic" else result["segmentation"]
                call.output = {"label_map": None}
                if segmentation is not None:
                    labels = segmentation.numpy()
                    path = call.artifact("output-label-map.npy", output=True)
                    np.save(path, labels)
                    call.output["label_map"] = path.name
                if mode == "semantic":
                    call.output["class_ids"] = self.label_ids
                else:
                    call.output["segments"] = result["segments_info"]
            return result

    def _predict(self, image: TestImage, mode: str):
        with Image.open(image.image_path) as source:
            inputs = self.processor(images=source.convert("RGB"), task_inputs=[mode], return_tensors="pt")
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        try:
            self.model.to(self.device)
            outputs = self.forward(inputs)
        finally:
            if use_cuda:
                self.peak_vram_bytes = self.torch.cuda.max_memory_reserved(self.device)
                self.model.to("cpu")
                self.torch.cuda.empty_cache()
        size = [(image.height, image.width)]
        if mode == "semantic":
            return self.processor.post_process_semantic_segmentation(outputs, target_sizes=size)[0]
        return self.processor.post_process_instance_segmentation(
            outputs, target_sizes=size, is_demo=True, threshold=self.settings["instance_score_threshold"],
        )[0]

    def prepare(self, image: TestImage, mr: dict, directory: Path) -> dict:
        operation = mr["parameters"]["operation"]
        if operation not in {"insert", "remove", "replace", "local_attribute_change"}:
            raise MaskNeedsReview(f"Unsupported masked edit operation: {operation}")
        parameters = mr["parameters"]
        if operation == "insert":
            if type(parameters.get("count")) is not int or parameters["count"] < 1:
                raise MaskNeedsReview("Insertion requires a positive integer count")
            if parameters.get("placement", "select_clear_region") != "select_clear_region":
                raise MaskNeedsReview("Only the select_clear_region insertion policy is supported")
            mode = "semantic"
        else:
            target = resolve_target(image, parameters)
            mode = "instance"
        if self.model is None:
            self.load()
        if mode == "semantic":
            mask, details = self.insertion_mask(image, parameters)
        else:
            mask, details = self.instance_mask(image, target)
        if self.peak_vram_bytes is not None:
            details["torch_peak_reserved_vram_bytes"] = self.peak_vram_bytes
        path = directory / f"{mr['mr_id']}.png"
        write_mask(path, mask)
        return {"status": "ready", "mode": mode, "mask_path": str(path), **details}

    def instance_mask(self, image: TestImage, target: dict) -> tuple[np.ndarray, dict]:
        source_class = target["class_name"]
        model_class = COCO_ALIASES.get(source_class, source_class)
        if model_class not in self.label_ids:
            raise MaskNeedsReview(f"OneFormer has no instance class for {source_class}")
        full = (0, 0, image.width, image.height)
        try:
            return self.match_target(image, target, self.predict(image, "instance"), full)
        except MaskNeedsReview as error:
            if self.recovery is None:
                raise
            reasons = [str(error)]
        left, top, right, bottom = pixel_box(target, image)
        seen = {full}
        with Image.open(image.image_path) as source, TemporaryDirectory() as work:
            for scale in self.recovery.options["mask_crop_scales"]:
                pad = max(32, ceil(max(right - left, bottom - top) * scale))
                crop = (max(0, left - pad), max(0, top - pad),
                        min(image.width, right + pad), min(image.height, bottom + pad))
                if crop in seen:
                    continue
                seen.add(crop)
                path = Path(work) / "target.png"
                source.crop(crop).save(path)
                view = TestImage(image.image_id, path, crop[2] - crop[0], crop[3] - crop[1], [])
                try:
                    mask, details = self.match_target(image, target, self.predict(view, "instance"), crop)
                except MaskNeedsReview as error:
                    reasons.append(str(error))
                else:
                    return mask, {**details, "rejected_mask_attempts": reasons}
            pad = max(32, ceil(max(right - left, bottom - top) * 2.5))
            crop = (max(0, left - pad), max(0, top - pad),
                    min(image.width, right + pad), min(image.height, bottom + pad))
            try:
                localized = self.recovery.locate_target(image, target, crop)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                localized = None
                reasons.append(f"Independent target localization failed: {error}")
            if localized is not None:
                x0, y0, x1, y1 = localized
                ax0, ay0, ax1, ay1 = pixel_box(target, image)
                mask = np.zeros((image.height, image.width), dtype=bool)
                mask[max(y0, ay0):min(y1, ay1), max(x0, ax0):min(x1, ax1)] = True
                try:
                    clipped = self.protect_neighbors(image, target, mask)
                except MaskNeedsReview as error:
                    reasons.append(str(error))
                else:
                    return mask, {"target_ref": target["instance_ref"], "target_box_iou": box_iou(
                        pixel_box(target, image), localized), "mask_source": "grounding_dino_box",
                        "protected_pixels_removed": clipped, "localization_crop_xyxy": crop,
                        "rejected_mask_attempts": reasons}
        raise MaskNeedsReview("; ".join(dict.fromkeys(reasons)))

    def protect_neighbors(self, image, target, mask):
        before = np.count_nonzero(mask)
        x0, y0, x1, y1 = pixel_box(target, image)
        target_before = np.count_nonzero(mask[y0:y1, x0:x1])
        touched = []
        for other in image.instances:
            if other["instance_ref"] == target["instance_ref"]:
                continue
            left, top, right, bottom = pixel_box(other, image)
            area = mask[top:bottom, left:right]
            if area.any():
                touched.append(other["instance_ref"])
                area[:] = False
        removed = before - np.count_nonzero(mask)
        target_after = np.count_nonzero(mask[y0:y1, x0:x1])
        if not target_before or target_after < max(1, 0.5 * target_before):
            raise MaskNeedsReview(
                "Protecting neighboring annotations left too little of the target mask"
                + (f": {', '.join(touched)}" if touched else "")
            )
        return int(removed)

    def match_target(self, image, target, result, crop):
        source_class = target["class_name"]
        model_class = COCO_ALIASES.get(source_class, source_class)
        if result["segmentation"] is None:
            raise MaskNeedsReview("OneFormer found no instances")
        segments = result["segmentation"].numpy()
        target_box = pixel_box(target, image)
        left, top, right, bottom = crop
        matches = []
        for segment in result["segments_info"]:
            if segment["label_id"] != self.label_ids[model_class]:
                continue
            ys, xs = np.nonzero(segments == segment["id"])
            if not xs.size:
                continue
            mask_box = (left + int(xs.min()), top + int(ys.min()),
                        left + int(xs.max()) + 1, top + int(ys.max()) + 1)
            matches.append((box_iou(target_box, mask_box), segment, mask_box))
        matches.sort(key=lambda match: match[0], reverse=True)
        threshold = self.settings["target_box_iou_threshold"]
        minimum = (self.recovery.options["relaxed_mask_iou"] if self.recovery else threshold)
        if not matches or matches[0][0] < min(minimum, threshold):
            raise MaskNeedsReview("No predicted instance matches the target annotation closely enough")
        if len(matches) > 1 and matches[0][0] - matches[1][0] < self.settings["target_box_iou_margin"]:
            raise MaskNeedsReview("Multiple predicted instances could match the target annotation")
        iou, segment, mask_box = matches[0]
        mask = np.zeros((image.height, image.width), dtype=bool)
        mask[top:bottom, left:right] = segments == segment["id"]
        # Expand object edges slightly to cover fringes and contact shadows,
        # constrained to the target annotation and its immediate margin.
        x0, y0, x1, y1 = target_box
        target_w, target_h = x1 - x0, y1 - y0
        expand = max(2, min(12, int(round(max(target_w, target_h) * 0.04))))
        support = np.zeros_like(mask)
        support[max(0, y0-expand):min(image.height, y1+expand),
                max(0, x0-expand):min(image.width, x1+expand)] = True
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * expand + 1, 2 * expand + 1))
        mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) & support
        clipped = self.protect_neighbors(image, target, mask)
        corroborated = iou < threshold
        if corroborated:
            try:
                confirmed = self.recovery.confirm_mask(image, target, crop, mask_box, minimum)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                raise MaskNeedsReview(f"Independent mask check unavailable: {error}") from error
            if not confirmed:
                raise MaskNeedsReview("Grounding DINO did not corroborate the lower-IoU mask")
        return mask, {"target_ref": target["instance_ref"], "target_box_iou": iou,
                      "mask_source": "oneformer_instance", "protected_pixels_removed": clipped,
                      "target_edge_expansion_px": expand,
                      "instance_score": segment["score"], "segment_id": segment["id"],
                      "segmentation_crop_xyxy": crop, "independently_corroborated": corroborated}

    def insertion_mask(self, image: TestImage, parameters: dict) -> tuple[np.ndarray, dict]:
        class_name = parameters["class_name"]
        surfaces = self.settings["insertion_surfaces"].get(class_name, [])
        if not any(name in self.label_ids for name in surfaces):
            raise MaskNeedsReview(f"No supported insertion surface for {class_name}")
        boxes = [pixel_box(instance, image) for instance in image.instances if instance["class_name"] == class_name]
        sizes = [(x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes if x1 > x0 and y1 > y0]
        if not sizes:
            raise MaskNeedsReview(f"No same-class annotation to estimate the scale of an inserted {class_name}")
        padding = self.settings["placement_padding_px"]
        labels = self.predict(image, "semantic").numpy()
        footprint = (median(w for w, _ in sizes), median(h for _, h in sizes))
        policies = [(surfaces, footprint)]
        if self.recovery is not None:
            extra = self.settings.get("insertion_alternate_surfaces", {}).get(class_name, [])
            expanded = list(dict.fromkeys([*surfaces, *extra]))
            if expanded != surfaces:
                policies.append((expanded, footprint))
            # A smaller labeled instance provides an observed scale for a more distant insertion.
            smaller = sorted(sizes, key=lambda size: size[0] * size[1])[len(sizes) // 4]
            if smaller[0] * smaller[1] < footprint[0] * footprint[1]:
                policies.append((expanded, smaller))
        for allowed, (width, height) in policies:
            ids = [self.label_ids[name] for name in allowed if name in self.label_ids]
            eligible = np.isin(labels, ids).astype(np.uint8)
            rx, ry = ceil(width / 2) + padding, ceil(height / 2) + padding
            result = self.place_insertions(image, eligible, parameters["count"], rx, ry, padding)
            if result is not None:
                mask, regions = result
                return mask, {"surface_classes": allowed, "placement_boxes_xyxy": regions,
                              "placement_object_size_wh": [width, height]}
        raise MaskNeedsReview("No clear semantic region fits the requested insertion count")

    @staticmethod
    def place_insertions(image, eligible, count, rx, ry, padding):
        kernel_width, kernel_height = 2 * rx + 1, 2 * ry + 1
        if kernel_width > image.width or kernel_height > image.height:
            return None
        for instance in image.instances:
            x0, y0, x1, y1 = pixel_box(instance, image)
            eligible[max(0, y0 - padding):y1 + padding, max(0, x0 - padding):x1 + padding] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, kernel_height))
        mask = np.zeros_like(eligible, dtype=bool)
        regions = []
        for _ in range(count):
            centers = cv2.erode(eligible, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if not centers.any():
                return None
            clearance = cv2.distanceTransform(centers, cv2.DIST_L2, 5)
            _, _, _, (x, y) = cv2.minMaxLoc(clearance)
            x0, y0, x1, y1 = x - rx, y - ry, x + rx + 1, y + ry + 1
            mask[y0:y1, x0:x1] = True
            eligible[max(0, y0 - padding):y1 + padding, max(0, x0 - padding):x1 + padding] = 0
            regions.append([x0, y0, x1, y1])
        return mask, regions
