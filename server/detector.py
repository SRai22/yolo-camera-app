"""Detector: preprocess -> TensorRT engine -> decode -> NMS, with per-stage timings."""
import time
from dataclasses import dataclass, field
import numpy as np
import torch

from . import pipeline as P


@dataclass
class Detection:
    label: str
    class_id: int
    confidence: float
    box_confidence: float
    x: int
    y: int
    w: int
    h: int


@dataclass
class Result:
    detections: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0


class Detector:
    def __init__(self, engine, labels, device=None, box_conf=0.5, class_conf=0.4, nms_iou=0.5, check_class_id=False):
        ncls = engine.output_shape[-1] - 5
        if len(labels) != ncls:
            raise ValueError(f"model has {ncls} classes but {len(labels)} labels were given")
        self.engine, self.labels = engine, list(labels)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.defaults = dict(box_conf=box_conf, class_conf=class_conf, nms_iou=nms_iou, check_class_id=check_class_id)
        self.size = (engine.input_shape[3], engine.input_shape[2])      # (w, h)

    @property
    def info(self):
        meta = getattr(self.engine, "meta", None) or {}
        return {k: meta.get(k) for k in ("trt_version", "gpu_name", "precision")}

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def detect(self, img, box_conf=None, class_conf=None, nms_iou=None, check_class_id=None):
        d = self.defaults
        box_conf = d["box_conf"] if box_conf is None else box_conf
        class_conf = d["class_conf"] if class_conf is None else class_conf
        nms_iou = d["nms_iou"] if nms_iou is None else nms_iou
        check_class_id = d["check_class_id"] if check_class_id is None else check_class_id
        img = torch.as_tensor(np.asarray(img) if not isinstance(img, torch.Tensor) else img).to(self.device)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        x = P.preprocess(img, self.size)
        self._sync(); t1 = time.perf_counter()
        raw = self.engine.infer(x)
        self._sync(); t2 = time.perf_counter()
        boxes = P.nms(P.decode(raw, w, h, self.size[0], self.size[1], box_conf, class_conf), nms_iou, check_class_id)
        t3 = time.perf_counter()
        dets = [Detection(self.labels[b.class_id], b.class_id, b.confidence, b.box_confidence, b.x, b.y, b.w, b.h) for b in boxes]
        return Result(dets, w, h, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)
