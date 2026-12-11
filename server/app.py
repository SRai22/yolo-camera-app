"""Inference HTTP server: POST /detect (JPEG body) -> detections. Frames are never written to disk or logged."""
import asyncio, logging, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from torchvision.io import ImageReadMode, decode_jpeg

from . import jpeg
from .config import Config

log = logging.getLogger("yolo.server")


class Dropped(Exception):
    """A newer frame arrived while this one was still waiting for the GPU."""


class BadImage(Exception):
    pass


class LatestWins:
    """One frame runs; at most one waits. A newer arrival replaces the waiting one (which is dropped), so latency never grows."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._waiting = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")

    async def run(self, fn):
        ticket = type("Ticket", (), {"dropped": False})()
        if self._lock.locked():
            if self._waiting is not None:
                self._waiting.dropped = True
            self._waiting = ticket
        await self._lock.acquire()
        try:
            if ticket.dropped:
                raise Dropped()
            if self._waiting is ticket:
                self._waiting = None
            return await asyncio.get_running_loop().run_in_executor(self._executor, fn)
        finally:
            self._lock.release()

    async def run_unqueued(self, fn):
        return await asyncio.get_running_loop().run_in_executor(self._executor, fn)


def _err(status, msg):
    return JSONResponse({"error": msg}, status_code=status)


def _load_default(cfg):
    from .detector import Detector
    from .engine import Engine
    engine = Engine(cfg.engine_path)
    with open(cfg.labels_path) as f:
        labels = [l.strip() for l in f if l.strip()]
    return Detector(engine, labels)


def create_app(config=None, detector=None, loader=None):
    cfg = config or Config.from_env()
    sched = LatestWins()
    st = {"detector": detector, "ready": detector is not None, "t0": time.time(), "processed": 0, "dropped": 0}

    async def startup():
        if st["ready"]:
            return
        def load():
            det = (loader or (lambda: _load_default(cfg)))()
            blank = torch.zeros(480, 640, 3, dtype=torch.uint8)
            for _ in range(cfg.warmup):
                det.detect(blank)
            return det
        st["detector"] = await sched.run_unqueued(load)
        st["ready"] = True
        log.info("model loaded and warmed up")

    @asynccontextmanager
    async def lifespan(app):
        await startup()
        yield

    app = FastAPI(title="yolo inference", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.startup = startup

    @app.get("/health")
    async def health():
        if not st["ready"]:
            return JSONResponse({"status": "starting", "model_loaded": False}, status_code=503)
        d = st["detector"]
        return {"status": "ok", "model_loaded": True, "engine": dict(getattr(d, "info", {})), "num_classes": len(d.labels),
                "uptime_s": round(time.time() - st["t0"], 1), "frames_processed": st["processed"], "frames_dropped": st["dropped"]}

    @app.get("/labels")
    async def labels():
        if not st["ready"]:
            return _err(503, "model not loaded yet")
        return {"labels": list(st["detector"].labels)}

    async def read_body(request):
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > cfg.max_upload_bytes:
            return None
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > cfg.max_upload_bytes:
                return None
        return bytes(buf)

    @app.post("/detect")
    async def detect(request: Request,
                     box_conf: Optional[float] = Query(None, ge=0, le=1), class_conf: Optional[float] = Query(None, ge=0, le=1),
                     nms_iou: Optional[float] = Query(None, ge=0, le=1), check_class_id: Optional[bool] = None,
                     frame_id: Optional[int] = None):
        t_start = time.perf_counter()
        if not st["ready"]:
            return _err(503, "model not loaded yet")
        data = await read_body(request)
        if data is None:
            return _err(413, f"upload larger than {cfg.max_upload_bytes} bytes")
        if not data:
            return _err(400, "empty body: send a JPEG")
        if data[:2] != b"\xff\xd8":
            return _err(415, "only JPEG images are accepted")
        dims = jpeg.size(data)
        if dims is None or not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
            return _err(400, "corrupt or truncated JPEG")
        if max(dims) > cfg.max_dimension:
            return _err(413, f"image larger than {cfg.max_dimension}px")

        def work():
            t0 = time.perf_counter()
            try:
                rgb = decode_jpeg(torch.frombuffer(bytearray(data), dtype=torch.uint8), mode=ImageReadMode.RGB)
            except Exception as e:
                raise BadImage() from e
            img = rgb.permute(1, 2, 0).flip(2).contiguous()                 # RGB CHW -> BGR HWC, like OpenCV
            decode_ms = (time.perf_counter() - t0) * 1e3
            return decode_ms, st["detector"].detect(img, box_conf=box_conf, class_conf=class_conf, nms_iou=nms_iou,
                                                    check_class_id=check_class_id)
        try:
            decode_ms, res = await sched.run(work)
        except Dropped:
            st["dropped"] += 1
            return _err(429, "frame dropped: a newer frame is queued")
        except BadImage:
            return _err(400, "corrupt JPEG")
        except Exception as e:                                               # never echo internals or image data
            log.error("detection failed: %s", type(e).__name__)
            return _err(500, "internal error")
        st["processed"] += 1
        return {"frame_id": frame_id, "width": res.width, "height": res.height, "decode_ms": float(decode_ms),
                "preprocess_ms": float(res.preprocess_ms), "inference_ms": float(res.inference_ms),
                "postprocess_ms": float(res.postprocess_ms), "total_ms": float((time.perf_counter() - t_start) * 1e3),
                "detections": [asdict(d) for d in res.detections]}

    return app


def _app_factory():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()


def __getattr__(name):            # `uvicorn server.app:app` builds the real app lazily; tests import create_app only
    if name == "app":
        return _app_factory()
    raise AttributeError(name)
