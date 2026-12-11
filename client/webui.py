"""Browser UI: a tiny stdlib HTTP server (loopback only). Serves the page, a JSON API and an MJPEG stream with boxes drawn."""
import json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2

from . import draw

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "application/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
CSP = ("default-src 'none'; img-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
MAX_BODY = 10_000
STREAM_FPS, STREAM_QUALITY = 15, 70
LOOPBACK = "127.0.0.1"


class WebUI:
    def __init__(self, session, host=LOOPBACK, port=8080, cameras_fn=None, static_dir=STATIC_DIR):
        if host != LOOPBACK:
            raise ValueError("the UI streams the live camera, so it only binds to the loopback address 127.0.0.1")
        self.session = session
        self.cameras_fn = cameras_fn or (lambda: [])
        self.static = {}
        for p, (f, ct) in STATIC.items():
            with open(os.path.join(static_dir, f), "rb") as fh:
                self.static[p] = (fh.read(), ct)
        self.viewers, self.stream_frames_encoded = 0, 0
        self._lock, self._stop = threading.Lock(), threading.Event()
        ui = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "yolo-ui"

            def log_message(self, *a):
                pass

            # ---- helpers
            def _headers(self, status, ctype, length=None):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                if length is not None:
                    self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", CSP)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")

            def _send(self, status, body, ctype):
                self._headers(status, ctype, len(body)); self.end_headers(); self.wfile.write(body)

            def _json(self, status, obj):
                self._send(status, json.dumps(obj).encode(), "application/json")

            def _host_ok(self):
                h = self.headers.get("Host", "")
                return h in (f"127.0.0.1:{ui.port}", f"localhost:{ui.port}")

            def _guard(self):
                if not self._host_ok():
                    self._json(403, {"error": "forbidden host"}); return False
                return True

            def _path(self):
                return urlparse(self.path).path

            # ---- verbs
            def do_GET(self):
                if not self._guard():
                    return
                p = self._path()
                if p in ui.static:
                    body, ct = ui.static[p]; return self._send(200, body, ct)
                if p == "/favicon.ico":
                    self._headers(204, "image/x-icon", 0); self.end_headers(); return
                if p == "/api/status":
                    s = ui.session.status(); s["viewers"] = ui.viewers
                    return self._json(200, s)
                if p == "/api/cameras":
                    return self._json(200, {"cameras": ui.cameras_fn(), "current": ui.session.source if ui.session.live else None})
                if p == "/stream.mjpg":
                    return self._stream()
                if p == "/api/settings":
                    return self._json(405, {"error": "use POST"})
                self._json(404, {"error": "not found"})

            def do_POST(self):
                if not self._guard():
                    return
                p = self._path()
                if p != "/api/settings":
                    return self._json(405 if p in ("/api/status", "/api/cameras", "/stream.mjpg") or p in ui.static else 404, {"error": "not allowed"})
                origin = self.headers.get("Origin")
                if origin is not None and origin not in (f"http://127.0.0.1:{ui.port}", f"http://localhost:{ui.port}"):
                    return self._json(403, {"error": "forbidden origin"})
                if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                    return self._json(415, {"error": "Content-Type must be application/json"})
                try:
                    n = int(self.headers.get("Content-Length", "-1"))
                except ValueError:
                    n = -1
                if n < 0:
                    return self._json(400, {"error": "Content-Length required"})
                if n > MAX_BODY:
                    self.close_connection = True
                    return self._json(413, {"error": "body too large"})
                try:
                    obj = json.loads(self.rfile.read(n) or b"")
                except ValueError:
                    return self._json(400, {"error": "body must be JSON"})
                if not isinstance(obj, dict):
                    return self._json(400, {"error": "body must be a JSON object"})
                try:
                    settings = ui.session.update_settings(**obj)
                except ValueError as e:
                    return self._json(400, {"error": str(e)})
                self._json(200, {"settings": settings, "running": ui.session.running})

            def _other(self):
                if self._guard():
                    self._json(405, {"error": "method not allowed"})
            do_PUT = do_DELETE = do_PATCH = _other

            # ---- MJPEG
            def _stream(self):
                self._headers(200, "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Connection", "close"); self.end_headers()
                self.close_connection = True
                with ui._lock:
                    ui.viewers += 1
                last, period, nxt = 0, 1.0 / STREAM_FPS, 0.0
                try:
                    while not ui._stop.is_set():
                        f = ui.session.latest_frame()
                        if f is None or f.seq == last or time.time() < nxt:
                            time.sleep(0.01); continue
                        last, nxt = f.seq, time.time() + period
                        img = draw.draw_detections(f.image, ui.session.current_detections())
                        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
                        if not ok:
                            continue
                        with ui._lock:
                            ui.stream_frames_encoded += 1
                        data = buf.tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with ui._lock:
                        ui.viewers -= 1

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

            def handle_error(self, request, client_address):          # a browser closing a tab mid-reply is normal
                pass

        self.httpd = Server((host, port), Handler)
        self.address = self.httpd.server_address
        self.port = self.address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="webui", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()
