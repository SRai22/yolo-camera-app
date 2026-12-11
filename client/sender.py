"""Sender thread: always encodes and sends the NEWEST frame, one request in flight, never a queue."""
import threading, time
from collections import deque
from dataclasses import dataclass, field

import cv2

from . import api

_RANGE = ("box_conf", "class_conf", "nms_iou")


@dataclass
class Result:
    frame_seq: int
    frame_id: int
    width: int
    height: int
    detections: list
    timings: dict
    rtt_ms: float
    received_at: float = field(default_factory=time.time)


def validate_settings(kw):
    """Validate a dict of sender settings; returns it unchanged or raises ValueError."""
    for k, v in kw.items():
        if k in _RANGE:
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1):
                raise ValueError(f"{k} must be a number in [0, 1]")
        elif k == "check_class_id":
            if v is not None and not isinstance(v, bool):
                raise ValueError("check_class_id must be a boolean")
        elif k == "quality":
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 100:
                raise ValueError("quality must be an integer in [1, 100]")
        else:
            raise ValueError(f"unknown setting {k!r}")
    return kw


class Sender:
    def __init__(self, capture, client, quality=90, box_conf=None, class_conf=None, nms_iou=None, check_class_id=None):
        self.capture, self.client = capture, client
        self._settings = dict(validate_settings({"quality": quality, "box_conf": box_conf, "class_conf": class_conf,
                                                 "nms_iou": nms_iou, "check_class_id": check_class_id}))
        self._lock = threading.Lock()
        self._paused = threading.Event()
        self._result = None
        self._stats = {"sent": 0, "dropped": 0, "errors": 0, "skipped": 0, "server_ok": False, "last_error": None, "rtt_ms": 0.0}
        self._done_times = deque(maxlen=30)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sender", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(3.0)
        self.client.close()

    def update_settings(self, **kw):
        new = dict(validate_settings(kw))
        with self._lock:
            self._settings.update(new)

    def pause(self):
        """Stop sending (video keeps flowing); drop the current detections."""
        self._paused.set()
        with self._lock:
            self._result = None

    def resume(self):
        self._paused.clear()

    @property
    def paused(self):
        return self._paused.is_set()

    def latest_result(self):
        with self._lock:
            return self._result

    def stats(self):
        with self._lock:
            s = dict(self._stats)
            t = list(self._done_times)
        s["fps"] = (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0
        return s

    def _bump(self, **kw):
        with self._lock:
            for k, v in kw.items():
                self._stats[k] = self._stats[k] + v if k in ("sent", "dropped", "errors", "skipped") else v

    def _run(self):
        last_seq, down_n = 0, 0
        while not self._stop.is_set():
            if self._paused.is_set():
                last_seq = 0                                               # no 'skipped' burst after resuming
                self._stop.wait(0.05)
                continue
            frame = self.capture.wait_next(last_seq, 0.2)
            if frame is None:
                continue
            if last_seq:
                self._bump(skipped=frame.seq - last_seq - 1)
            last_seq = frame.seq
            with self._lock:
                st = dict(self._settings)
            ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, st["quality"]])
            if not ok:
                self._bump(errors=1, last_error="JPEG encoding failed")
                continue
            t0 = time.perf_counter()
            try:
                js = self.client.detect(buf.tobytes(), frame_id=frame.seq, box_conf=st["box_conf"], class_conf=st["class_conf"],
                                        nms_iou=st["nms_iou"], check_class_id=st["check_class_id"])
            except api.Dropped:
                self._bump(dropped=1, server_ok=True); down_n = 0
                continue
            except api.ServerDown as e:
                self._bump(errors=1, server_ok=False, last_error=str(e))
                self._stop.wait(min(2.0, 0.25 * 2 ** down_n)); down_n += 1
                continue
            except api.ApiError as e:
                self._bump(errors=1, last_error=str(e), server_ok=True)
                self._stop.wait(0.05)
                continue
            down_n = 0
            if self._paused.is_set():                                      # paused while this request was in flight
                continue
            rtt = (time.perf_counter() - t0) * 1e3
            res = Result(frame.seq, js.get("frame_id") if js.get("frame_id") is not None else frame.seq, js["width"], js["height"],
                         js["detections"], {k: js[k] for k in js if k.endswith("_ms")}, rtt)
            with self._lock:
                self._result = res
                self._stats["sent"] += 1
                self._stats["server_ok"] = True
                self._stats["rtt_ms"] = rtt if self._stats["rtt_ms"] == 0 else 0.8 * self._stats["rtt_ms"] + 0.2 * rtt
                self._done_times.append(time.time())
