"""YOLOv8n wrapper. Returns detections with VisDrone class ids.

yolov8n.pt is COCO-trained, so COCO classes are mapped through `coco_to_visdrone`;
COCO classes without a mapping are dropped.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import load_config
from .schemas import Detection


class DetectorLike(Protocol):
    def predict(self, image_bgr: np.ndarray) -> list[Detection]: ...


class YoloDetector:
    def __init__(
        self,
        weights: str,
        coco_to_visdrone: dict[int, int],
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str = "auto",
    ):
        from ultralytics import YOLO  # imported lazily so tests with stubs stay light

        if device == "auto":
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = YOLO(weights)
        self.map = {int(k): int(v) for k, v in coco_to_visdrone.items()}
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    @classmethod
    def from_config(cls, config: dict | None = None) -> "YoloDetector":
        cfg = config or load_config()
        d = cfg["detector"]
        return cls(
            cfg["paths"]["yolo_weights"],
            d["coco_to_visdrone"],
            d["imgsz"],
            d["conf"],
            d["iou"],
            d["device"],
        )

    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        res = self.model.predict(
            image_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )[0]
        out: list[Detection] = []
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        for b, c, k in zip(xyxy, conf, cls):
            if int(k) in self.map:
                out.append(Detection(box=tuple(float(v) for v in b), cls=self.map[int(k)], conf=float(c)))
        return out

    def predict_batch(self, images: list[np.ndarray]) -> list[list[Detection]]:
        return [self.predict(im) for im in images]
