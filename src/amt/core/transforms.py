"""Image transforms used as MR follow-up generators.

Each transform returns the new image and a box mapper that carries source-image boxes
([x1, y1, x2, y2], shape (N, 4)) into the follow-up image's coordinates. Mapped boxes are
not clipped; the executor clips them and drops boxes that mostly leave the image.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

BoxMap = Callable[[np.ndarray], np.ndarray]
FILL = 114  # gray border for geometric transforms


@dataclass
class TransformOutput:
    image: np.ndarray
    box_map: BoxMap


def _identity(boxes: np.ndarray) -> np.ndarray:
    return boxes.copy()


def _affine_box_map(M: np.ndarray) -> BoxMap:
    def f(boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return boxes.reshape(0, 4)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        corners = np.stack(
            [np.stack([x1, y1], 1), np.stack([x2, y1], 1), np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1
        )  # (N, 4, 2)
        ones = np.ones(corners.shape[:2] + (1,))
        mapped = np.concatenate([corners, ones], 2) @ M.T  # (N, 4, 2)
        return np.concatenate([mapped.min(1), mapped.max(1)], 1)

    return f


def _warp(image: np.ndarray, M: np.ndarray) -> TransformOutput:
    h, w = image.shape[:2]
    out = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(FILL, FILL, FILL))
    return TransformOutput(out, _affine_box_map(M))


def flip_horizontal(image, params):
    w = image.shape[1]
    return TransformOutput(
        np.ascontiguousarray(image[:, ::-1]),
        lambda b: np.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1) if len(b) else b.reshape(0, 4),
    )


def flip_vertical(image, params):
    h = image.shape[0]
    return TransformOutput(
        np.ascontiguousarray(image[::-1]),
        lambda b: np.stack([b[:, 0], h - b[:, 3], b[:, 2], h - b[:, 1]], 1) if len(b) else b.reshape(0, 4),
    )


def rotate(image, params):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(params["angle"]), 1.0)
    return _warp(image, M)


def shear(image, params):
    h, w = image.shape[:2]
    t = float(np.tan(np.radians(float(params["degrees"]))))
    M = np.array([[1, t, -t * h / 2], [0, 1, 0]], dtype=np.float64)
    return _warp(image, M)


def scale_and_pad(image, params):
    h, w = image.shape[:2]
    s = float(params["scale"])
    M = np.array([[s, 0, w / 2 * (1 - s)], [0, s, h / 2 * (1 - s)]], dtype=np.float64)
    return _warp(image, M)


def gaussian_blur(image, params):
    k = int(params["kernel"])
    if k < 1 or k % 2 == 0:
        raise ValueError("kernel must be a positive odd integer")
    return TransformOutput(cv2.GaussianBlur(image, (k, k), 0), _identity)


def grayscale(image, params):
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return TransformOutput(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), _identity)


def brightness(image, params):
    f = float(params["factor"])
    if f <= 0:
        raise ValueError("factor must be positive")
    return TransformOutput(np.clip(image.astype(np.float32) * f, 0, 255).astype(np.uint8), _identity)


# type -> (function, required parameter names)
REGISTRY: dict[str, tuple[Callable, tuple[str, ...]]] = {
    "flip_horizontal": (flip_horizontal, ()),
    "flip_vertical": (flip_vertical, ()),
    "rotate": (rotate, ("angle",)),
    "shear": (shear, ("degrees",)),
    "scale_and_pad": (scale_and_pad, ("scale",)),
    "gaussian_blur": (gaussian_blur, ("kernel",)),
    "grayscale": (grayscale, ()),
    "brightness": (brightness, ("factor",)),
}


def is_supported(transform_type: str) -> bool:
    return transform_type in REGISTRY


def required_params(transform_type: str) -> tuple[str, ...]:
    return REGISTRY[transform_type][1]


def apply_transform(transform_type: str, image: np.ndarray, params: dict) -> TransformOutput:
    if transform_type not in REGISTRY:
        raise ValueError(f"unknown transform type: {transform_type}")
    fn, required = REGISTRY[transform_type]
    missing = [p for p in required if p not in params]
    if missing:
        raise ValueError(f"{transform_type} is missing params: {missing}")
    return fn(image, params)
