"""Test doubles: a fake camera and a real (tiny) HTTP server that behaves like the inference server."""
import collections, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from server import jpeg  # pure-python JPEG header parser (no torch import)


class FakeCamera:
    def __init__(self, w=320, h=240, fps=100, fail_after=None, opened=True):
        self.w, self.h, self.fps, self.fail_after, self._opened = w, h, fps, fail_after, opened
        self.counter, self.released, self.sets = 0, False, []

    def isOpened(self):
        return self._opened and not self.released

    def read(self):
        time.sleep(1.0 / self.fps)
        self.counter += 1
        if self.fail_after is not None and self.counter > self.fail_after:
            return False, None
        return True, np.full((self.h, self.w, 3), self.counter % 250 + 1, np.uint8)

    def set(self, prop, val):
        self.sets.append((prop, val)); return True

    def get(self, prop):
        return float(self.fps)

    def release(self):
        self.released = True


class Opener:
    """opener() factory: first `failures` calls return a closed camera; then cameras from `make`."""
    def __init__(self, failures=0, make=lambda: FakeCamera()):
        self.failures, self.make, self.calls, self.cams = failures, make, 0, []

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            return FakeCamera(opened=False)
        cam = self.make(); self.cams.append(cam); return cam


class FakeCv:
    CAP_V4L2, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS, CAP_PROP_FOURCC, CAP_PROP_BUFFERSIZE = 200, 3, 4, 5, 6, 38

    def __init__(self):
        self.opened_with, self.cam = [], FakeCamera()

    @staticmethod
    def VideoWriter_fourcc(*c):
        return sum(ord(ch) << (8 * i) for i, ch in enumerate(c))

    def VideoCapture(self, *args):
        self.opened_with.append(args); return self.cam


class FakeServer:
    """Speaks the real server's HTTP contract. `script` = queue of overrides for the next /detect calls:
    an int (HTTP status), 'close' (drop the connection) or 'badjson'."""
    def __init__(self, port=0, delay=0.0, ready=True):
        self.delay, self.ready, self.script, self.label = delay, ready, collections.deque(), "chair"
        self.requests, self.max_concurrent, self._active, self._lock = [], 0, 0, threading.Lock()
        self.conns = set()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def setup(self):
                super().setup(); outer.conns.add(self.connection)

            def finish(self):
                outer.conns.discard(self.connection)
                try:
                    super().finish()
                except OSError:
                    pass

            def _send(self, status, obj, raw=None):
                data = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(status); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, {"status": "ok", "model_loaded": True}) if outer.ready else self._send(503, {"status": "starting"})
                if self.path == "/labels":
                    return self._send(200, {"labels": ["person", "chair", "bench", "bed", "couch", "tv"]})
                self._send(404, {"error": "not found"})

            def do_POST(self):
                u = urlparse(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with outer._lock:
                    outer._active += 1; outer.max_concurrent = max(outer.max_concurrent, outer._active)
                try:
                    time.sleep(outer.delay)
                    q = {k: v[0] for k, v in parse_qs(u.query).items()}
                    dims = jpeg.size(body) or (0, 0)
                    outer.requests.append({"path": u.path, "query": q, "size": len(body), "w": dims[0], "h": dims[1], "t": time.time()})
                    act = outer.script.popleft() if outer.script else None
                    if act == "close":
                        self.close_connection = True; self.connection.close(); return
                    if act == "badjson":
                        return self._send(200, None, raw=b"not json")
                    if isinstance(act, int):
                        return self._send(act, {"error": f"scripted {act}"})
                    fid = int(q["frame_id"]) if "frame_id" in q else None
                    self._send(200, {"frame_id": fid, "width": dims[0], "height": dims[1], "decode_ms": 1.0, "preprocess_ms": 1.0,
                                     "inference_ms": 1.0, "postprocess_ms": 1.0, "total_ms": 4.0,
                                     "detections": [{"label": outer.label, "class_id": 1, "confidence": 0.9, "box_confidence": 0.8,
                                                     "x": 10, "y": 20, "w": 30, "h": 40}]})
                finally:
                    with outer._lock:
                        outer._active -= 1

        class Quiet(ThreadingHTTPServer):
            def handle_error(self, request, client_address):      # clients vanish mid-reply in these tests: not interesting
                pass

        self.httpd = Quiet(("127.0.0.1", port), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start(); return self

    def stop(self):
        """Like a dead server: stop listening AND kill live connections (keep-alive sockets would otherwise keep answering)."""
        self.httpd.shutdown(); self.httpd.server_close()
        import socket
        for c in list(self.conns):
            try:
                c.shutdown(socket.SHUT_RDWR); c.close()
            except OSError:
                pass

    def detect_requests(self):
        return [r for r in self.requests if r["path"] == "/detect"]


def wait_for(cond, timeout=5.0, step=0.02):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(step)
    return False
