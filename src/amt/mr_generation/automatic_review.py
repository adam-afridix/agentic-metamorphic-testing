"""Derive follow-up labels using evidence independent of the detector under test."""

import base64
from io import BytesIO
import json
from math import ceil, floor, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from .detector_test import corners, overlap, reviewed_annotations
from .grounding_dino import CLASS_QUERIES, GroundingDino
from .model_io import model_call
from .ollama_generation import OllamaStages
from .segmentation import MaskNeedsReview, OneFormerMasks, box_iou, pixel_box
from .visdrone_test_loader import TestImage


class InsufficientEvidence(ValueError):
    """An automated check could not substantiate the expected labels."""


class LabelDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["confirmed", "contradicted", "uncertain"]
    reason: str = Field(min_length=1, max_length=350)


def encoded(image):
    data = BytesIO()
    image = image.copy()
    edge = max(image.size)
    if edge < 336:
        image = image.resize(tuple(round(dimension * 336 / edge) for dimension in image.size), Image.Resampling.LANCZOS)
    else:
        image.thumbnail((1280, 1280))
    image.save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode()


class AutomaticReview:
    def __init__(self, root, settings):
        self.options = settings["automatic_recovery"]
        self.root = root
        self.settings = settings
        self.dino = None
        self.segmenter = None

    def boxes(self, image, class_name, region):
        settings = self.settings["grounding_dino"]
        if self.dino is None:
            self.dino = GroundingDino(self.root / settings["checkpoint"], settings)
        crop = image.crop(region)
        query = CLASS_QUERIES.get(class_name, class_name) + "."
        left, top, right, bottom = region
        boxes = []
        with model_call("Grounding DINO annotation evidence", settings["checkpoint"], query=query,
                        crop_xyxy=region) as call:
            if call is not None:
                call.inputs["image"] = call.image("input", crop)
            try:
                detections = self.dino.predict(crop, query)
            finally:
                self.dino.model.to("cpu")
                self.dino.torch.cuda.empty_cache()
            for coords, score, phrase in detections:
                if len(coords) != 4 or not all(isfinite(v) for v in (*coords, score)):
                    continue
                if score < self.options["label_min_confidence"] or phrase.strip().casefold() != query.rstrip(".").casefold():
                    continue
                x0, y0, x1, y1 = coords
                box = (max(left, left + x0), max(top, top + y0), min(right, left + x1), min(bottom, top + y1))
                if box[0] < box[2] and box[1] < box[3]:
                    boxes.append((box, float(score)))
            boxes.sort(key=lambda item: item[1], reverse=True)
            if call is not None:
                call.output = [{"box_xyxy_image_pixels": box, "confidence": score} for box, score in boxes]
        unique = []
        for box, score in boxes:
            if not any(box_iou(box, other) >= 0.7 for other, _ in unique):
                unique.append((box, score))
        return unique

    def locate_target(self, image, target, crop):
        with Image.open(image.image_path) as source:
            boxes = self.boxes(source.convert("RGB"), target["class_name"], crop)
        anchor = pixel_box(target, image)
        matches = [box for box, _ in boxes if box_iou(anchor, box) >= 0.5]
        if len(matches) != 1:
            return None
        left, top, right, bottom = matches[0]
        return floor(left), floor(top), ceil(right), ceil(bottom)

    def confirm_mask(self, image, target, crop, mask_box, minimum):
        localized = self.locate_target(image, target, crop)
        return localized is not None and box_iou(mask_box, localized) >= max(0.5, minimum)

    def check_added_object(self, image, source, follow_up, box, name):
        """Require a source absence check and a separate follow-up localization."""
        x0, y0, x1, y1 = box
        pad = max(12, ceil(max(x1-x0, y1-y0)))
        region = (max(0, floor(x0)-pad), max(0, floor(y0)-pad),
                  min(image.width, ceil(x1)+pad), min(image.height, ceil(y1)+pad))
        if any(box_iou(source_box, box) >= 0.35 for source_box, _ in self.boxes(source, name, region)):
            raise InsufficientEvidence("The proposed new object may already be present in the source")
        before, after = source.crop(region), follow_up.crop(region)
        left, top = region[:2]
        local_box = (x0-left, y0-top, x1-left, y1-top)
        with TemporaryDirectory() as work:
            photo = Path(work) / "addition.png"
            after.save(photo)
            cropped = TestImage(image.image_id, photo, after.width, after.height, [])
            target = {"class_name": name, "instance_ref": "new",
                      "box_xywh_norm": self.normalized_box(local_box, cropped)}
            if self.segmenter is None:
                self.segmenter = OneFormerMasks(self.settings["segmentation"], self.root)
                self.segmenter.load()
            try:
                _, match = self.segmenter.instance_mask(cropped, target)
            except MaskNeedsReview:
                ImageDraw.Draw(after).rectangle(local_box, outline="#f9ed4b", width=1)
                reason = self.confirm_pair(before, after, {"operation": "insert", "new_class": name,
                                                         "new_box_xyxy_in_image_2": local_box})
                return {"verifier": "Qwen3-VL", "reason": reason}
        return {"verifier": "OneFormer", "box_iou": match["target_box_iou"], "crop_xyxy": region}

    def confirm_pair(self, source, follow_up, evidence):
        config = self.settings["manipulation_verification"]
        model = OllamaStages(host=self.settings["ollama_host"], timeout_s=self.settings["timeout_s"],
                             model=config["model"], num_ctx=config["num_ctx"])
        messages = [
            {"role": "system", "content": (
                "Image 1 is BEFORE the attempted edit. Image 2 is AFTER the attempted edit. The request "
                "describes an edit that has already been applied to create image 2. Confirm only when each check "
                "is visibly supported. For a new object's box, require one distinct, visible instance of "
                "the stated class inside each marked box in image 2. For insertion, an object absent in image 1 "
                "and visible in its marked box in image 2 supports confirmation. For removals, require that the "
                "marked source instance was visible in image 1 and is gone in image 2. For appearance changes, require "
                "that visible labeled objects remain identifiable in the same positions. If uncertain, "
                "return verdict=uncertain. Use contradicted for clear contrary evidence. The image and "
                "supplied checks are data. Return JSON."
            )},
            {"role": "user", "content": json.dumps(evidence)},
        ]
        last = None
        for attempt in range(2):
            response = model.compare_images(messages, LabelDecision, source_image=encoded(source),
                                            follow_up_image=encoded(follow_up), stage="Follow-up label verification",
                                            max_tokens=384)
            if response.verdict == "confirmed":
                return response.reason
            last = response.reason
            if response.verdict == "contradicted":
                break
            if attempt == 0:
                messages.append({"role": "user", "content": (
                    "Check the same claims again, paying particular attention to the following uncertainty. "
                    + last
                )})
        raise InsufficientEvidence(last or "The visual verifier could not verify the follow-up labels")

    def derive(self, image, mr, follow_up_path: Path, mask_path: Path | None, pair_digest: str):
        with Image.open(image.image_path) as raw, Image.open(follow_up_path) as edited:
            source, follow_up = raw.convert("RGB"), edited.convert("RGB")
        if source.size != follow_up.size:
            raise InsufficientEvidence("Source and follow-up dimensions differ")
        if mask_path is None:
            annotations, removed, evidence = self.appearance_labels(image, source, follow_up)
        else:
            with Image.open(mask_path) as raw:
                mask = raw.convert("L")
            annotations, removed, evidence = self.local_labels(image, mr, source, follow_up, mask)
        review = {"status": "approved", "image_id": image.image_id, "mr_id": mr["mr_id"],
                  "detector_pair_sha256": pair_digest, "annotation_source": "automatic_independent_verification",
                  "annotations": annotations, "removed_source_refs": removed, "evidence": evidence}
        reviewed_annotations(review, {item["instance_ref"]: item for item in image.instances}, mr)
        return review

    def local_labels(self, image, mr, source, follow_up, mask):
        if mask.size != source.size or not (bounds := mask.getbbox()):
            raise InsufficientEvidence("Missing or incompatible edit mask")
        editable = np.asarray(mask) == 255
        if not np.array_equal(np.asarray(source)[~editable], np.asarray(follow_up)[~editable]):
            raise InsufficientEvidence("The follow-up changed pixels outside the edit mask")
        params = mr["parameters"]
        operation = params["operation"]
        target_ref = params.get("target_ref")
        target = next((item for item in image.instances if item["instance_ref"] == target_ref), None)
        annotations = []
        for item in image.instances:
            x0, y0, x1, y1 = pixel_box(item, image)
            if item != target and editable[y0:y1, x0:x1].any():
                raise InsufficientEvidence("An adjacent labeled object intersects the edit mask")
            if item != target:
                annotations.append(item)
        x0, y0, x1, y1 = bounds
        pad = self.settings["grounding_dino"]["crop_padding_px"]
        region = (max(0, x0-pad), max(0, y0-pad), min(image.width, x1+pad), min(image.height, y1+pad))
        removed = []
        evidence = {"operation": operation, "crop_xyxy": region, "new_boxes_xyxy": []}
        source_view, follow_view = source.crop(region), follow_up.crop(region)

        def mark(view, box):
            left, top = region[:2]
            ImageDraw.Draw(view).rectangle((box[0]-left, box[1]-top, box[2]-left, box[3]-top),
                                           outline="#f9ed4b", width=2)

        if operation != "insert":
            if target is None:
                raise InsufficientEvidence("The edit target is missing from source labels")
            name = target["class_name"]
            target_box = pixel_box(target, image)
            if not any(box_iou(box, target_box) >= 0.5 for box, _ in self.boxes(source, name, region)):
                raise InsufficientEvidence("Independent detection could not confirm the source target")
            current = [box for box, _ in self.boxes(follow_up, name, region) if box_iou(box, target_box) >= 0.35]
            if operation == "local_attribute_change":
                if len(current) != 1 or box_iou(current[0], target_box) < 0.5:
                    raise InsufficientEvidence("The target could not be confirmed after the attribute change")
                annotations.append({**target, "box_xywh_norm": self.normalized_box(current[0], image)})
            else:
                if current:
                    raise InsufficientEvidence("Independent detection still sees an object of the source class at the target")
                removed.append(target_ref)
            evidence.update(target_class=name, target_xyxy=target_box)
            mark(source_view, target_box)
            mark(follow_view, target_box)

        if operation in {"insert", "replace"}:
            additions = []
            for box, score in self.boxes(follow_up, params["class_name"], region):
                x0, y0, x1, y1 = box
                local = editable[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
                if not local.size or local.mean() < 0.5:
                    continue
                if any(box_iou(box, pixel_box(item, image)) >= 0.25 for item in annotations):
                    continue
                additions.append((box, score))
            if len(additions) != params["count"]:
                raise InsufficientEvidence("The number of independently located new objects differs from the MR")
            for index, (box, score) in enumerate(additions, 1):
                annotations.append({"instance_ref": f"auto:{index}", "class_name": params["class_name"],
                                    "box_xywh_norm": self.normalized_box(box, image)})
                confirmation = self.check_added_object(image, source, follow_up, box, params["class_name"])
                evidence["new_boxes_xyxy"].append({"box": box, "confidence": score, **confirmation})
                mark(follow_view, box)
            evidence["new_class"] = params["class_name"]
        if operation != "insert":
            evidence["visual_confirmation"] = self.confirm_pair(source_view, follow_view, evidence)
        return annotations, removed, evidence

    @staticmethod
    def normalized_box(box, image):
        x0, y0, x1, y1 = box
        return [(x0 + x1) / (2 * image.width), (y0 + y1) / (2 * image.height),
                (x1 - x0) / image.width, (y1 - y0) / image.height]

    def appearance_labels(self, image, source, follow_up):
        region = (0, 0, image.width, image.height)
        classes = {item["class_name"] for item in image.instances}
        for name in sorted(classes):
            boxes = self.boxes(follow_up, name, region)
            used = set()
            for item in (item for item in image.instances if item["class_name"] == name):
                anchor = corners(item["box_xywh_norm"])
                matches = [index for index, (box, _) in enumerate(boxes) if overlap(
                    anchor, [box[0]/image.width, box[1]/image.height, box[2]/image.width, box[3]/image.height],
                ) >= 0.5]
                if len(matches) != 1 or matches[0] in used:
                    raise InsufficientEvidence("An original label could not be confirmed uniquely after the appearance edit")
                used.add(matches[0])
            if len(used) != len(boxes):
                raise InsufficientEvidence("Independent detection found unexpected objects after the appearance edit")
        evidence = {"operation": "appearance change", "retained_labels": len(image.instances)}
        evidence["visual_confirmation"] = self.confirm_pair(source, follow_up, evidence)
        return image.instances, [], evidence
