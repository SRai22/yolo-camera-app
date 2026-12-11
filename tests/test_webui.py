"""Milestone 5: Session + browser UI (stdlib HTTP server). Fake camera + fake inference server; no hardware, GPU or Docker."""
import shutil, http.client, json, os, re, signal, subprocess, sys, tempfile, threading, time, unittest

import cv2
import numpy as np

from client import cameras, session as sess, webui
from tests.fakes import FakeCamera, FakeServer, Opener, wait_for

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(ROOT, "client", "static")
CAMS = [{"index": 0, "name": "Test Cam (video0)"}, {"index": 2, "name": "Test Cam IR (video2)"}]


class Env:
    """A running stack: fake inference server -> Session (fake camera) -> WebUI on a free port."""
    def __init__(self, cam_w=320, cam_h=240, cam_fps=30, srv_delay=0.0, camera_ok=True, start_server=True):
        self.srv = FakeServer(delay=srv_delay).start() if start_server else None
        self.sources = []
        self.url = self.srv.url if self.srv else "http://127.0.0.1:1"

        def factory(source):
            self.sources.append(source)
            return Opener(failures=0 if camera_ok else 10 ** 6, make=lambda: FakeCamera(w=cam_w, h=cam_h, fps=cam_fps))
        self.session = sess.Session(0, self.url, opener_factory=factory, camera_lister=lambda: CAMS).start()
        self.ui = webui.WebUI(self.session, port=0, cameras_fn=lambda: CAMS).start()
        self.port = self.ui.port

    def close(self):
        self.ui.stop(); self.session.stop()
        if self.srv:
            self.srv.stop()

    def req(self, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = dict(headers or {})
        if host:
            h["Host"] = host
        c.request(method, path, body=body, headers=h)
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, data

    def get_json(self, path):
        st, h, d = self.req("GET", path); return st, json.loads(d)

    def post_json(self, path, obj, **kw):
        st, h, d = self.req("POST", path, json.dumps(obj).encode() if not isinstance(obj, bytes) else obj,
                            {"Content-Type": "application/json", **kw.pop("headers", {})}, **kw)
        try:
            return st, json.loads(d)
        except ValueError:
            return st, None

    def status(self):
        return self.get_json("/api/status")[1]

    def ready(self):
        return wait_for(lambda: self.status()["detections"], 5)


def close_stream(r, c):
    r.close(); c.close()


def read_parts(port, n, path="/stream.mjpg", timeout=5):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    parts = []
    if r.status != 200:
        return r, parts, c
    for _ in range(n):
        line = r.fp.readline()
        while line.strip() == b"":
            line = r.fp.readline()
        assert line.strip().startswith(b"--frame"), line
        hdrs = {}
        while True:
            l = r.fp.readline().strip()
            if not l:
                break
            k, v = l.split(b":", 1); hdrs[k.strip().lower()] = v.strip()
        parts.append((hdrs, r.fp.read(int(hdrs[b"content-length"]))))
    return r, parts, c


# ---------------------------------------------------------------------------------------------- cameras
class TestCameraListing(unittest.TestCase):
    def test_lists_only_capture_nodes(self):
        with tempfile.TemporaryDirectory() as d:
            for n, name in ((0, "Cam"), (1, "Cam"), (2, "Cam"), (3, "Cam")):
                os.makedirs(os.path.join(d, f"video{n}")); open(os.path.join(d, f"video{n}", "name"), "w").write(name + "\n")
            caps = {0: True, 1: False, 2: True, 3: False}
            out = cameras.list_cameras(sysfs=d, can_capture=lambda i: caps[i])
        self.assertEqual([c["index"] for c in out], [0, 2])
        self.assertEqual(out[0]["name"], "Cam (video0)")

    def test_numeric_order_and_unreadable_entries_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            for n in (10, 2, 0):
                os.makedirs(os.path.join(d, f"video{n}")); open(os.path.join(d, f"video{n}", "name"), "w").write("X")
            os.makedirs(os.path.join(d, "videoX")); os.makedirs(os.path.join(d, "other0"))
            out = cameras.list_cameras(sysfs=d, can_capture=lambda i: True)
        self.assertEqual([c["index"] for c in out], [0, 2, 10])

    def test_missing_sysfs_gives_empty_list(self):
        self.assertEqual(cameras.list_cameras(sysfs="/nonexistent/path", can_capture=lambda i: True), [])


# ---------------------------------------------------------------------------------------------- session
class TestSession(unittest.TestCase):
    def test_status_shape_and_flow(self):
        e = Env()
        try:
            self.assertTrue(e.ready())
            s = e.session.status()
            for k in ("running", "server_ok", "server_error", "camera", "fps", "rtt_ms", "stats", "timings", "frame", "detections",
                      "counts", "settings"):
                self.assertIn(k, s)
            self.assertEqual((s["running"], s["server_ok"], s["camera"]["opened"]), (True, True, True))
            self.assertEqual(s["counts"], {"chair": 1})
            self.assertEqual((s["frame"]["width"], s["frame"]["height"]), (320, 240))
            self.assertEqual(s["settings"], {"box_conf": None, "class_conf": None, "nms_iou": None, "check_class_id": None, "quality": 90})
        finally:
            e.close()

    def test_update_settings_validation(self):
        e = Env()
        try:
            for bad in ({"box_conf": 2}, {"box_conf": "x"}, {"nms_iou": -1}, {"check_class_id": "yes"}, {"quality": 0}, {"quality": 1.5},
                        {"running": "no"}, {"camera": -1}, {"camera": 99}, {"camera": "a"}, {"camera": True}, {"nonsense": 1}, {}):
                with self.assertRaises(ValueError, msg=str(bad)):
                    e.session.update_settings(**bad)
            out = e.session.update_settings(box_conf=0.7, quality=80)
            self.assertEqual((out["box_conf"], out["quality"]), (0.7, 80))
        finally:
            e.close()

    def test_pause_stops_requests_and_clears_detections_resume_continues(self):
        e = Env()
        try:
            self.assertTrue(e.ready())
            e.session.update_settings(running=False)
            time.sleep(0.3); n = len(e.srv.detect_requests()); time.sleep(0.6)
            self.assertEqual(len(e.srv.detect_requests()), n, "paused: no requests may be sent")
            s = e.session.status(); self.assertEqual((s["running"], s["detections"]), (False, []))
            e.session.update_settings(running=True)
            self.assertTrue(wait_for(lambda: len(e.srv.detect_requests()) > n + 2, 5))
            self.assertTrue(wait_for(lambda: e.session.status()["detections"], 3))
        finally:
            e.close()

    def test_switch_camera(self):
        e = Env()
        try:
            self.assertTrue(e.ready())
            e.session.update_settings(camera=2)
            self.assertEqual(e.sources[-1], 2)
            self.assertTrue(wait_for(lambda: e.session.status()["camera"]["index"] == 2 and e.session.status()["detections"], 5))
            e.session.update_settings(box_conf=0.6)                           # settings survive the switch
            e.session.update_settings(camera=0)
            self.assertTrue(wait_for(lambda: e.session.status()["detections"], 5))
            self.assertEqual(e.session.status()["settings"]["box_conf"], 0.6)
        finally:
            e.close()

    def test_server_down_and_camera_missing_are_reported(self):
        e = Env(start_server=False)
        try:
            self.assertTrue(wait_for(lambda: e.session.status()["server_error"] is not None, 5))
            s = e.session.status(); self.assertFalse(s["server_ok"]); self.assertEqual(s["detections"], [])
        finally:
            e.close()
        e = Env(camera_ok=False)
        try:
            self.assertTrue(wait_for(lambda: e.session.status()["camera"]["error"] is not None, 5))
            self.assertFalse(e.session.status()["camera"]["opened"])
        finally:
            e.close()

    def test_stale_detections_are_not_reported(self):
        e = Env()
        try:
            self.assertTrue(e.ready())
            e.srv.script.extend([500] * 400)                                   # server starts failing: results go stale
            self.assertTrue(wait_for(lambda: e.session.status()["detections"] == [], 6))
        finally:
            e.close()


# ---------------------------------------------------------------------------------------------- http: static + security
class TestStaticAndSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Env()

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def test_index_and_assets_served_with_security_headers(self):
        for path, ctype in (("/", "text/html"), ("/app.js", "javascript"), ("/style.css", "text/css")):
            st, h, body = self.e.req("GET", path)
            self.assertEqual(st, 200, path); self.assertIn(ctype, h["content-type"]); self.assertGreater(len(body), 50)
            csp = h["content-security-policy"]
            for must in ("default-src 'none'", "script-src 'self'", "img-src 'self'", "connect-src 'self'", "frame-ancestors 'none'"):
                self.assertIn(must, csp)
            self.assertEqual(h["x-content-type-options"], "nosniff"); self.assertEqual(h["cache-control"], "no-store")
            self.assertEqual(h["x-frame-options"], "DENY"); self.assertEqual(h["referrer-policy"], "no-referrer")

    def test_index_references_stream_and_scripts(self):
        html = self.e.req("GET", "/")[2].decode()
        self.assertIn('src="/stream.mjpg"', html); self.assertIn('src="/app.js"', html); self.assertIn('href="/style.css"', html)
        self.assertNotRegex(html, r"<script>(?!\s*</script>)", "no inline scripts (CSP)"); self.assertNotIn("onclick=", html)

    def test_no_external_resources_anywhere(self):
        for f in ("index.html", "app.js", "style.css"):
            txt = open(os.path.join(STATIC, f)).read()
            self.assertNotRegex(txt, r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", f"{f} must not reference external hosts")

    def test_path_traversal_and_unknown_paths(self):
        for p in ("/../server/app.py", "/%2e%2e/server/app.py", "/static/../../plan.md", "/client/app.py", "/index.html", "/nope", "/api",
                  "/..%2fplan.md"):
            self.assertEqual(self.e.req("GET", p)[0], 404, p)

    def test_favicon_is_204_so_browsers_log_no_404(self):
        self.assertEqual(self.e.req("GET", "/favicon.ico")[0], 204)

    def test_methods(self):
        for m in ("PUT", "DELETE", "PATCH"):
            self.assertEqual(self.e.req(m, "/api/status")[0], 405, m)
        self.assertEqual(self.e.req("POST", "/api/status", b"{}", {"Content-Type": "application/json"})[0], 405)
        self.assertEqual(self.e.req("GET", "/api/settings")[0], 405)

    def test_foreign_host_header_rejected_dns_rebinding(self):
        for p in ("/", "/api/status", "/stream.mjpg", "/api/cameras"):
            self.assertEqual(self.e.req("GET", p, host="evil.example.com")[0], 403, p)
            self.assertEqual(self.e.req("GET", p, host=f"evil.example.com:{self.e.port}")[0], 403, p)
        self.assertEqual(self.e.req("GET", "/api/status", host=f"localhost:{self.e.port}")[0], 200)
        self.assertEqual(self.e.req("GET", "/api/status", host=f"127.0.0.1:{self.e.port}")[0], 200)

    def test_foreign_origin_rejected_on_post(self):
        body = {"box_conf": 0.5}
        self.assertEqual(self.e.post_json("/api/settings", body, headers={"Origin": "http://evil.example.com"})[0], 403)
        self.assertEqual(self.e.post_json("/api/settings", body, headers={"Origin": f"http://127.0.0.1:{self.e.port}"})[0], 200)
        self.assertEqual(self.e.post_json("/api/settings", body)[0], 200)                  # no Origin header (curl etc.)

    def test_binds_loopback_only(self):
        self.assertEqual(self.e.ui.address[0], "127.0.0.1")
        for host in ("0.0.0.0", "192.168.1.5", ""):
            with self.assertRaises(ValueError, msg=host):
                webui.WebUI(self.e.session, host=host, port=0)

    def test_html_js_consistency(self):
        html = open(os.path.join(STATIC, "index.html")).read(); js = open(os.path.join(STATIC, "app.js")).read()
        ids = set(re.findall(r'id="([\w-]+)"', html))
        used = set(re.findall(r"""getElementById\(["']([\w-]+)["']\)""", js))
        self.assertTrue(used, "app.js should look elements up by id"); self.assertEqual(used - ids, set(), "ids used in JS but missing in HTML")

    def test_js_syntax_and_no_innerhtml(self):
        js = os.path.join(STATIC, "app.js")
        if shutil.which("node"):
            r = subprocess.run(["node", "--check", js], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("innerHTML", open(js).read(), "use textContent: detection labels must never be parsed as HTML")


# ---------------------------------------------------------------------------------------------- http: api
class TestApi(unittest.TestCase):
    def setUp(self):
        self.e = Env()
        self.addCleanup(self.e.close)

    def test_status_json(self):
        self.assertTrue(self.e.ready())
        self.assertTrue(wait_for(lambda: self.e.status()["fps"] > 0, 5))
        st, h, body = self.e.req("GET", "/api/status")
        self.assertEqual((st, h["content-type"], h["cache-control"]), (200, "application/json", "no-store"))
        s = json.loads(body)
        self.assertEqual((s["server_ok"], s["camera"]["opened"], s["camera"]["index"]), (True, True, 0))
        self.assertEqual(s["detections"][0]["label"], "chair"); self.assertEqual(s["counts"], {"chair": 1})
        self.assertGreater(s["fps"], 0); self.assertGreater(s["rtt_ms"], 0); self.assertIn("viewers", s)

    def test_cameras(self):
        self.assertEqual(self.e.get_json("/api/cameras"), (200, {"cameras": CAMS, "current": 0}))

    def test_settings_roundtrip_reaches_inference_server(self):
        self.assertTrue(self.e.ready())
        st, js = self.e.post_json("/api/settings", {"box_conf": 0.7, "class_conf": 0.55, "nms_iou": 0.3, "check_class_id": True})
        self.assertEqual(st, 200); self.assertEqual(js["settings"]["box_conf"], 0.7)
        n = len(self.e.srv.detect_requests())
        self.assertTrue(wait_for(lambda: len(self.e.srv.detect_requests()) > n + 2))
        q = self.e.srv.detect_requests()[-1]["query"]
        self.assertEqual((q["box_conf"], q["class_conf"], q["nms_iou"], q["check_class_id"]), ("0.7", "0.55", "0.3", "true"))

    def test_invalid_settings_are_400_with_message(self):
        for bad in ({"box_conf": 2}, {"box_conf": "x"}, {"nonsense": 1}, {"camera": 99}, {"quality": 500}, {"running": 1}):
            st, js = self.e.post_json("/api/settings", bad)
            self.assertEqual(st, 400, bad); self.assertIn("error", js)

    def test_bad_bodies(self):
        self.assertEqual(self.e.post_json("/api/settings", b"not json")[0], 400)
        self.assertEqual(self.e.post_json("/api/settings", b"[1,2]")[0], 400)
        self.assertEqual(self.e.post_json("/api/settings", b"")[0], 400)
        self.assertEqual(self.e.post_json("/api/settings", b"{" + b" " * 20000 + b"}")[0], 413)
        self.assertEqual(self.e.req("POST", "/api/settings", b'{"box_conf":0.5}', {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.e.req("POST", "/api/settings", b'{"box_conf":0.5}',
                                    {"Content-Type": "application/x-www-form-urlencoded"})[0], 415)

    def test_pause_resume_and_camera_switch_over_http(self):
        self.assertTrue(self.e.ready())
        self.assertEqual(self.e.post_json("/api/settings", {"running": False})[1]["running"], False)
        self.assertFalse(self.e.status()["running"])
        self.assertEqual(self.e.post_json("/api/settings", {"running": True})[0], 200)
        self.assertEqual(self.e.post_json("/api/settings", {"camera": 2})[0], 200)
        self.assertEqual(self.e.sources[-1], 2)
        self.assertTrue(wait_for(lambda: self.e.status()["camera"]["index"] == 2 and self.e.status()["detections"], 5))


# ---------------------------------------------------------------------------------------------- stream
class TestStream(unittest.TestCase):
    def setUp(self):
        self.e = Env(cam_w=320, cam_h=240)
        self.addCleanup(self.e.close)
        self.assertTrue(self.e.ready())

    def test_multipart_jpeg_parts_with_camera_size(self):
        r, parts, c = read_parts(self.e.port, 3)
        try:
            self.assertEqual(r.status, 200)
            self.assertTrue(r.getheader("Content-Type").startswith("multipart/x-mixed-replace; boundary=frame"))
            self.assertEqual(r.getheader("Cache-Control"), "no-store")
            for hdrs, data in parts:
                self.assertEqual(hdrs[b"content-type"], b"image/jpeg")
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(img.shape, (240, 320, 3))
        finally:
            close_stream(r, c)

    def test_boxes_are_drawn_on_the_stream(self):
        r, parts, c = read_parts(self.e.port, 6)
        close_stream(r, c)
        img = cv2.imdecode(np.frombuffer(parts[-1][1], np.uint8), cv2.IMREAD_COLOR).astype(int)
        bg = int(np.median(img[200:, :, :]))                                   # camera frames are flat grey
        edge = img[19:23, 12:38]                                               # top edge of the fake box (x=10..40, y=20..60)
        self.assertGreater(int(np.abs(edge - bg).max()), 40, "expected a coloured rectangle outline")
        self.assertLess(int(np.abs(img[200:230, 100:300] - bg).max()), 25, "far from any box the frame stays untouched")

    def test_viewer_count_and_no_encoding_without_viewers(self):
        time.sleep(0.3); n = self.e.ui.stream_frames_encoded; time.sleep(0.6)
        self.assertEqual(self.e.ui.stream_frames_encoded, n, "nothing may be encoded for the stream while nobody watches")
        self.assertEqual(self.e.status()["viewers"], 0)
        r1, p1, c1 = read_parts(self.e.port, 1); r2, p2, c2 = read_parts(self.e.port, 1)
        try:
            self.assertEqual(self.e.status()["viewers"], 2)
        finally:
            close_stream(r1, c1); close_stream(r2, c2)
        self.assertTrue(wait_for(lambda: self.e.status()["viewers"] == 0, 5), "viewer count must drop after disconnect")

    def test_stream_rate_is_capped(self):
        r, parts, c = read_parts(self.e.port, 1)
        try:
            n0 = self.e.ui.stream_frames_encoded; time.sleep(1.5); n1 = self.e.ui.stream_frames_encoded
        finally:
            close_stream(r, c)
        self.assertLessEqual((n1 - n0) / 1.5, 20.0)                            # camera runs at 30 fps, stream at ~15
        self.assertGreater((n1 - n0) / 1.5, 5.0)

    def test_pausing_detection_keeps_video_flowing(self):
        self.e.session.update_settings(running=False)
        r, parts, c = read_parts(self.e.port, 3)
        close_stream(r, c); self.assertEqual(len(parts), 3)

    def test_stop_returns_promptly_with_active_viewer(self):
        r, parts, c = read_parts(self.e.port, 1)
        t = time.time(); self.e.ui.stop()
        self.assertLess(time.time() - t, 3.0); close_stream(r, c)

    def test_foreign_host_cannot_open_stream(self):
        self.assertEqual(self.e.req("GET", "/stream.mjpg", host="evil.example.com")[0], 403)


# ---------------------------------------------------------------------------------------------- CLI
class TestCliUi(unittest.TestCase):
    def start(self, *args):
        return subprocess.Popen([sys.executable, "-u", "-m", "client.app", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_ui_mode_serves_page_and_stops_gracefully_on_sigint(self):
        srv = FakeServer().start()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi")
            vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 20, (160, 120))
            for i in range(200):
                vw.write(np.full((120, 160, 3), 10 + i % 200, np.uint8))
            vw.release()
            proc = self.start("--source", p, "--server", srv.url, "--port", "0")
            try:
                line = proc.stdout.readline()
                m = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
                self.assertIsNotNone(m, line)
                port = int(m.group(1))
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                self.assertTrue(wait_for(lambda: (c.request("GET", "/api/status"), json.loads(c.getresponse().read()))[1]["detections"], 8))
                c.request("GET", "/"); self.assertEqual(c.getresponse().status, 200)
                proc.send_signal(signal.SIGINT)
                self.assertEqual(proc.wait(timeout=8), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                srv.stop()
            self.assertEqual(os.listdir(d), ["v.avi"])

    def test_ui_starts_even_if_server_and_camera_are_down(self):
        dead = FakeServer().start(); url = dead.url; dead.stop()
        proc = self.start("--source", "/nonexistent.avi", "--server", url, "--port", "0")
        try:
            line = proc.stdout.readline(); port = int(re.search(r":(\d+)/", line).group(1))
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            self.assertTrue(wait_for(lambda: (c.request("GET", "/api/status"), json.loads(c.getresponse().read()))[1]["camera"]["error"], 8))
            c.request("GET", "/api/status"); s = json.loads(c.getresponse().read())
            self.assertFalse(s["server_ok"]); self.assertFalse(s["camera"]["opened"])
        finally:
            proc.send_signal(signal.SIGINT); proc.wait(timeout=8)

    def test_non_loopback_listen_rejected(self):
        r = subprocess.run([sys.executable, "-m", "client.app", "--listen", "0.0.0.0", "--port", "0"], cwd=ROOT, capture_output=True,
                           text=True, timeout=15)
        self.assertEqual(r.returncode, 2); self.assertIn("loopback", r.stderr.lower())


if __name__ == "__main__":
    unittest.main()
