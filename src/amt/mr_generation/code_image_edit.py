"""Execute allowlisted image transforms and produce aligned VisDrone labels."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from .records import CandidateMR, validate_candidate
from .visdrone_test_loader import TestImage


GEOMETRIC = {"horizontal_flip", "vertical_flip", "resize", "crop", "rotate", "translate"}
BORDER_MODES = {"constant": cv2.BORDER_CONSTANT, "reflect": cv2.BORDER_REFLECT_101,
                "replicate": cv2.BORDER_REPLICATE}
ENHANCERS = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast,
             "saturation": ImageEnhance.Color}
EDGE_TOLERANCE = 1e-7


def geometry(image: Image.Image, operation: str, parameters: dict) -> tuple[Image.Image, np.ndarray]:
    """Return the image and its forward transform in pixel-edge coordinates."""
    width, height = image.size
    if operation == "horizontal_flip":
        return ImageOps.mirror(image), np.array([[-1, 0, width], [0, 1, 0]])
    if operation == "vertical_flip":
        return ImageOps.flip(image), np.array([[1, 0, 0], [0, -1, height]])
    if operation == "resize":
        new_width, new_height = (int(parameters[key]) for key in ("target_width", "target_height"))
        matrix = np.array([[new_width / width, 0, 0], [0, new_height / height, 0]])
        return image.resize((new_width, new_height), Image.Resampling.BILINEAR), matrix
    if operation == "crop":
        x, y, w, h = (int(parameters[key]) for key in ("x", "y", "width", "height"))
        return image.crop((x, y, x + w, y + h)), np.array([[1, 0, -x], [0, 1, -y]])

    if operation == "rotate":
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), parameters["angle_degrees"], 1)
    else:  # translate
        dx, dy = (int(parameters[key]) for key in ("offset_x", "offset_y"))
        matrix = np.array([[1., 0., dx], [0., 1., dy]])
    # OpenCV indexes pixel centers at integers, while a box edge starts at zero.
    pixel_matrix = matrix.copy()
    pixel_matrix[:, 2] += matrix[:, :2] @ np.array([0.5, 0.5]) - 0.5
    try:
        warped = cv2.warpAffine(np.asarray(image), pixel_matrix, image.size, flags=cv2.INTER_LINEAR,
                                borderMode=BORDER_MODES[parameters["border_policy"]])
    except cv2.error as exc:
        raise RuntimeError(f"Could not apply {operation}: {exc}") from exc
    return Image.fromarray(warped), matrix


def transform_annotation(instance: dict, source_size: tuple[int, int], target_size: tuple[int, int],
                         matrix: np.ndarray, exclude_partial: bool) -> dict:
    width, height = source_size
    target_width, target_height = target_size
    cx, cy, box_width, box_height = instance["box_xywh_norm"]
    if not all(np.isfinite([cx, cy, box_width, box_height])) or min(box_width, box_height) <= 0:
        raise ValueError(f"Invalid source box for {instance['instance_ref']}")
    x0, x1 = (cx - box_width / 2) * width, (cx + box_width / 2) * width
    y0, y1 = (cy - box_height / 2) * height, (cy + box_height / 2) * height
    source_corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    source_limits = np.array([width, height])
    visible_source = np.clip(source_corners, 0, source_limits)
    source_clipped = bool(np.any(np.abs(visible_source - source_corners) > EDGE_TOLERANCE))
    annotation = {**instance, "box_xywh_norm": None, "source_clipped": source_clipped}
    if np.any(np.ptp(visible_source, axis=0) <= EDGE_TOLERANCE):
        return {**annotation, "status": "outside_source"}

    polygon = visible_source @ matrix[:, :2].T + matrix[:, 2]
    target_limits = np.array([target_width, target_height])
    partially_visible = np.any(polygon < -EDGE_TOLERANCE) or np.any(polygon > target_limits + EDGE_TOLERANCE)
    if partially_visible:
        # Clip the rotated quadrilateral before enclosing it in a YOLO rectangle.
        frame = np.array([[0, 0], [target_width, 0], target_limits, [0, target_height]], dtype=np.float32)
        area, intersection = cv2.intersectConvexConvex(polygon.astype(np.float32), frame)
        if not np.isfinite(area) or area <= EDGE_TOLERANCE or intersection is None:
            return {**annotation, "status": "outside"}
        polygon = intersection.reshape(-1, 2)

    polygon = np.clip(polygon, 0, target_limits)
    left, top = polygon.min(axis=0)
    right, bottom = polygon.max(axis=0)
    if right - left <= EDGE_TOLERANCE or bottom - top <= EDGE_TOLERANCE:
        return {**annotation, "status": "outside"}
    box = [(left + right) / (2 * target_width), (top + bottom) / (2 * target_height),
           (right - left) / target_width, (bottom - top) / target_height]
    if partially_visible and exclude_partial:
        return {**annotation, "status": "excluded_partial", "visible_box_xywh_norm": box}
    return {**annotation, "status": "clipped" if partially_visible or source_clipped else "kept",
            "box_xywh_norm": box}


def appearance(image: Image.Image, operation: str, parameters: dict, seed: int) -> Image.Image:
    if operation in ENHANCERS:
        return ENHANCERS[operation](image).enhance(float(parameters["factor"]))
    if operation == "grayscale":
        return ImageOps.grayscale(image).convert("RGB")
    if operation == "gaussian_blur":
        size = int(parameters["kernel_size"])
        return Image.fromarray(cv2.GaussianBlur(np.asarray(image), (size, size), sigmaX=0))
    if operation == "gaussian_noise":
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(seed).standard_normal(pixels.shape, dtype=np.float32)
        pixels += noise * float(parameters["standard_deviation"])
        return Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))
    with BytesIO() as jpeg:  # jpeg_compression
        image.save(jpeg, format="JPEG", quality=int(parameters["quality"]))
        jpeg.seek(0)
        with Image.open(jpeg) as compressed:
            return compressed.convert("RGB")


def execute_code_image(source: TestImage, selected_mr: dict, settings: dict, input_digest: str,
                       output_path: Path) -> dict:
    mr = CandidateMR.model_validate(selected_mr)
    if mr.type != "code_image":
        raise ValueError("Code image execution requires a code_image MR")
    validate_candidate(mr, image_width=source.width, image_height=source.height)
    parameters = mr.parameters
    operation = parameters["operation"]
    if operation == "resize":
        width, height = int(parameters["target_width"]), int(parameters["target_height"])
    elif operation == "crop":
        width, height = int(parameters["width"]), int(parameters["height"])
    else:
        width, height = source.width, source.height
    if width * height > settings["max_output_pixels"]:
        raise ValueError("Code image output exceeds the configured pixel limit")

    seed = settings["seed"] ^ int(input_digest[:16], 16)
    with Image.open(source.image_path) as image_file:
        image = image_file.convert("RGB")
    if image.size != (source.width, source.height):
        raise ValueError("Source image dimensions changed after loading its labels")

    review_reasons = []
    if operation in GEOMETRIC:
        transformed, matrix = geometry(image, operation, parameters)
        annotations = [transform_annotation(instance, image.size, transformed.size, matrix,
                                            parameters.get("partial_box_policy") == "exclude")
                       for instance in source.instances]
        if any(annotation["status"] == "excluded_partial" for annotation in annotations):
            review_reasons.append("The crop excludes labels for partially visible objects")
        if any(annotation["status"] == "outside_source" for annotation in annotations):
            review_reasons.append("A source annotation is entirely outside the image")
        if parameters.get("border_policy") in {"reflect", "replicate"} and not np.allclose(matrix, np.eye(2, 3)):
            review_reasons.append("Synthesized borders may show objects or fragments outside the transformed labels")
    else:
        transformed = appearance(image, operation, parameters, seed)
        annotations = [{**instance, "status": "kept"} for instance in source.instances]

    labels_path = output_path.with_suffix(".txt")
    labels = [f"{annotation['class_id']} " + " ".join(format(value, ".12g") for value in annotation["box_xywh_norm"])
              for annotation in annotations if annotation["box_xywh_norm"] is not None]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temp_image = Path(directory) / "image.png"
        temp_labels = Path(directory) / "labels.txt"
        transformed.save(temp_image)
        temp_labels.write_text("".join(f"{label}\n" for label in labels), encoding="utf-8")
        temp_image.replace(output_path)
        temp_labels.replace(labels_path)

    result = {"status": "executed", "review_status": "pending" if review_reasons else "not_required",
              "review_reasons": review_reasons, "image_path": str(output_path), "label_path": str(labels_path),
              "image_size_wh": list(transformed.size), "annotations": annotations}
    if operation == "gaussian_noise":
        result["seed"] = seed
    return result
