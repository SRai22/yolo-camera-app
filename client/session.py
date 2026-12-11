"""Session: owns capture + sender for one source and exposes status / settings to the UI."""
import threading, time
from collections import Counter

from . import api, cameras, capture, sender

STALE_AFTER_S = 2.0          # detections older than this are not shown (server stalled)


class Session:
    def __init__(self, source, server_url, *, opener_factory=None, camera_lister=cameras.list_cameras, width=1280, height=720, fps=30,
                 quality=90, box_conf=None, class_conf=None, nms_iou=None, check_class_id=None, realtime=True, loop=False, timeout=2.0):
        self.source, self.server_url, self.timeout = source, server_url, timeout
        self._factory = opener_factory or (lambda src: capture.make_opener(src, width, height, fps))
        self._lister, self._realtime, self._loop = camera_lister, realtime, loop
        self._settings = dict(sender.validate_settings({"box_conf": box_conf, "class_conf": class_conf, "nms_iou": nms_iou,
                                                        "check_class_id": check_class_id, "quality": quality}))
        self._running = True
        self._lock = threading.RLock()
        self.capture = self.sender = None

    @property
    def live(self):
        return isinstance(self.source, int)

    @property
    def running(self):
        return self._running

    def start(self):
        with self._lock:
            self._build()
        return self

    def _build(self):
        self.capture = capture.Capture(self._factory(self.source), live=self.live, realtime=self._realtime, loop=self._loop).start()
        self.sender = sender.Sender(self.capture, api.DetectorClient(self.server_url, self.timeout), **self._settings)
        if not self._running:
            self.sender.pause()
        self.sender.start()

    def _teardown(self):
        if self.sender:
            self.sender.stop()
        if self.capture:
            self.capture.stop()

    def stop(self):
        with self._lock:
            self._teardown()

    # ---- settings
    def update_settings(self, **kw):
        if not kw:
            raise ValueError("no settings given")
        known = {"running", "camera"}
        sender_kw = {k: v for k, v in kw.items() if k not in known}
        sender.validate_settings(sender_kw)
        running, camera = kw.get("running"), kw.get("camera")
        if "running" in kw and not isinstance(running, bool):
            raise ValueError("running must be a boolean")
        if "camera" in kw:
            if isinstance(camera, bool) or not isinstance(camera, int):
                raise ValueError("camera must be an integer index")
            if not self.live:
                raise ValueError("cannot switch camera while playing a video file")
            allowed = {c["index"] for c in self._lister()} or set(range(16))
            if camera not in allowed:
                raise ValueError(f"camera {camera} is not available (choose one of {sorted(allowed)})")
        with self._lock:
            self._settings.update(sender_kw)
            self.sender.update_settings(**sender_kw)
            if "running" in kw and running != self._running:
                self._running = running
                self.sender.resume() if running else self.sender.pause()
            if "camera" in kw and camera != self.source:
                self._teardown()
                self.source = camera
                self._build()
            return dict(self._settings)

    # ---- state for the UI
    def latest_frame(self):
        cap = self.capture
        return cap.latest() if cap else None

    def _fresh_result(self):
        r = self.sender.latest_result() if self.sender else None
        if r is None or not self._running or time.time() - r.received_at > STALE_AFTER_S:
            return None
        return r

    def current_detections(self):
        r = self._fresh_result()
        return r.detections if r else []

    def status(self):
        with self._lock:
            cap, snd = self.capture, self.sender
            st, cs = snd.stats(), cap.status
            r = self._fresh_result()
            dets = r.detections if r else []
            return {"running": self._running, "server_ok": st["server_ok"], "server_error": None if st["server_ok"] else st["last_error"],
                    "camera": {"index": self.source if self.live else None, "source": str(self.source), "live": self.live,
                               "opened": cs.opened, "error": cs.error, "ended": cs.ended, "frames": cs.frames},
                    "fps": st["fps"], "rtt_ms": st["rtt_ms"],
                    "stats": {k: st[k] for k in ("sent", "dropped", "errors", "skipped")},
                    "timings": dict(r.timings) if r else {},
                    "frame": {"width": r.width, "height": r.height, "frame_id": r.frame_id} if r else None,
                    "detections": dets, "counts": dict(Counter(d["label"] for d in dets)), "settings": dict(self._settings)}
