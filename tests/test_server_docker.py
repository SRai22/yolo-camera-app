"""Host-side: (1) run tests.test_server_app inside the server image, (2) integration tests against the real container.
Needs: tools/build_engine.sh (engine) and tools/build_server.sh (image yolo-infer-server:latest)."""
import json, os, statistics, subprocess, time, unittest, urllib.error, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.environ.get("SERVER_IMAGE", "yolo-infer-server:latest")
SLIM = os.environ.get("SLIM_IMAGE", "l4t-inference-slim:r36.3.0")
ENGINE = os.path.join(ROOT, "models", "yolox_l_fp16.engine")
PORT = 18000
LABELS = open(os.path.join(ROOT, "models", "coco_labels.txt")).read().split()


def have_image(n):
    return subprocess.run(["docker", "image", "inspect", n], capture_output=True).returncode == 0


def synth_jpeg(w=1280, h=720):
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (90, 120, 150)
    cv2.rectangle(img, (w // 4, h // 3), (w // 2, h - 20), (40, 200, 80), -1)
    cv2.circle(img, (w * 3 // 4, h // 2), h // 6, (200, 60, 60), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


@unittest.skipUnless(have_image(IMAGE), f"{IMAGE} not built (tools/build_server.sh)")
class TestAppInContainer(unittest.TestCase):
    def test_app_unit_tests_pass_in_server_image(self):
        r = subprocess.run(["docker", "run", "--rm", "--runtime", "nvidia", "--entrypoint", "bash", "-v", f"{ROOT}:/app:ro", "-w", "/app",
                            "-e", "PYTHONPATH=/app", "-e", "PYTHONDONTWRITEBYTECODE=1", IMAGE, "-c",
                            "python3 -m unittest -v tests.test_server_app 2>&1"], capture_output=True, text=True, timeout=600)
        print("\n" + "\n".join(l for l in r.stdout.splitlines() if l.startswith(("Ran", "OK", "FAILED"))))
        self.assertEqual(r.returncode, 0, r.stdout[-5000:])


def http(method, path, body=None, timeout=10):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=body, method=method,
                                 headers={"Content-Type": "image/jpeg"} if body is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, None


@unittest.skipUnless(have_image(IMAGE) and os.path.exists(ENGINE), "needs server image and engine")
class TestServerContainer(unittest.TestCase):
    cid = None

    @classmethod
    def setUpClass(cls):
        subprocess.run(["docker", "rm", "-f", "yolo-infer-test"], capture_output=True)
        r = subprocess.run(["docker", "run", "-d", "--name", "yolo-infer-test", "--runtime", "nvidia", "--read-only",
                            "--tmpfs", "/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                            "-p", f"127.0.0.1:{PORT}:8000", "-v", f"{ROOT}/models:/models:ro", IMAGE],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        cls.cid = r.stdout.strip()
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                if http("GET", "/health")[0] == 200:
                    return
            except Exception:
                pass
            time.sleep(1)
        logs = subprocess.run(["docker", "logs", cls.cid], capture_output=True, text=True)
        raise AssertionError("server did not become healthy:\n" + logs.stdout[-3000:] + logs.stderr[-3000:])

    @classmethod
    def tearDownClass(cls):
        if cls.cid:
            subprocess.run(["docker", "rm", "-f", cls.cid], capture_output=True)

    def test_health(self):
        st, js = http("GET", "/health")
        self.assertEqual((st, js["status"], js["model_loaded"]), (200, "ok", True))
        self.assertTrue(js["engine"]["trt_version"].startswith("8.6"))
        self.assertEqual(js["num_classes"], 80)

    def test_labels(self):
        labels = http("GET", "/labels")[1]["labels"]
        self.assertEqual((len(labels), labels[0]), (80, "person"))

    def test_detect_contract_on_real_engine(self):
        st, js = http("POST", "/detect?frame_id=7", synth_jpeg())
        self.assertEqual(st, 200, js)
        self.assertEqual((js["frame_id"], js["width"], js["height"]), (7, 1280, 720))
        for d in js["detections"]:
            self.assertIn(d["label"], LABELS)
            self.assertTrue(0 <= d["confidence"] <= 1 and d["w"] > 0 and d["h"] > 0)

    def test_thresholds_change_results(self):
        jp = synth_jpeg()
        loose = http("POST", "/detect?box_conf=0.01&class_conf=0.01&nms_iou=0.99", jp)[1]["detections"]
        strict = http("POST", "/detect?box_conf=0.99&class_conf=0.99", jp)[1]["detections"]
        self.assertGreaterEqual(len(loose), len(strict)); self.assertEqual(strict, [])

    def test_bad_inputs_are_4xx_not_5xx(self):
        for body, want in ((b"", 400), (b"not a jpeg at all" * 10, 415), (synth_jpeg()[:500], 400)):
            self.assertEqual(http("POST", "/detect", body)[0], want)
        try:                                   # the server may answer 413 or just hang up while we are still sending 6 MB
            self.assertEqual(http("POST", "/detect", b"x" * 6_000_000)[0], 413)
        except (ConnectionError, BrokenPipeError, urllib.error.URLError):
            pass

    def test_latency_budget_720p(self):
        jp = synth_jpeg()
        for _ in range(5):
            http("POST", "/detect", jp)
        tot, inf = [], []
        for _ in range(40):
            t = time.perf_counter(); st, js = http("POST", "/detect", jp); tot.append((time.perf_counter() - t) * 1000); inf.append(js["inference_ms"])
        p50, p95 = statistics.median(tot), sorted(tot)[int(len(tot) * .95)]
        print(f"\n[server 720p] round trip p50 {p50:.1f} ms p95 {p95:.1f} ms | inference p50 {statistics.median(inf):.1f} ms")
        self.assertLess(p50, 60.0)

    def test_hardening(self):
        out = lambda cmd: subprocess.run(["docker", "exec", self.cid, "bash", "-c", cmd], capture_output=True, text=True).stdout.strip()
        self.assertNotEqual(out("id -u"), "0", "must not run as root")
        self.assertEqual(out("touch /app/x 2>&1 | grep -c 'Read-only'"), "1")
        port = subprocess.run(["docker", "port", self.cid], capture_output=True, text=True).stdout
        self.assertIn("127.0.0.1:", port); self.assertNotIn("0.0.0.0:", port)
        self.assertEqual(out("command -v pip pip3 gcc nvcc git; true"), "")

    def test_image_size_close_to_slim(self):
        size = lambda n: int(subprocess.run(["docker", "image", "inspect", "-f", "{{.Size}}", n], capture_output=True, text=True).stdout)
        self.assertLess((size(IMAGE) - size(SLIM)) / 1e6, 150)

    def test_no_frames_in_logs(self):
        http("POST", "/detect", synth_jpeg())
        logs = subprocess.run(["docker", "logs", self.cid], capture_output=True, text=True)
        self.assertNotIn("JFIF", logs.stdout + logs.stderr)


if __name__ == "__main__":
    unittest.main()
