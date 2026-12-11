"""App-level tests with a fake detector (no GPU/engine). Run inside the server image: see tests/test_server_docker.py."""
import asyncio, os, tempfile, time, unittest
try:
    import torch
    from torchvision.io import encode_jpeg

    from server import jpeg
    from server.app import create_app
    from server.config import Config
    from server.detector import Detection, Result
    from tests.asgi_client import call
except Exception as _e:        # host Python has no usable torch/fastapi: these run inside the container images
    raise unittest.SkipTest(f"runs inside the container images ({_e.__class__.__name__})")

LABELS = ["person", "chair", "bench", "bed", "couch", "tv"]


def jpg(w=640, h=480, channels=3, quality=90):
    t = torch.randint(0, 256, (channels, h, w), dtype=torch.uint8)
    return bytes(encode_jpeg(t, quality=quality).numpy().tobytes())


class FakeDetector:
    labels = LABELS
    info = {"trt_version": "8.6.2", "gpu_name": "fake", "precision": "fp16"}

    def __init__(self, delay=0.0):
        self.delay, self.calls = delay, []

    def detect(self, img, **kw):
        self.calls.append((tuple(img.shape), kw))
        time.sleep(self.delay)
        h, w = img.shape[:2]
        return Result([Detection("chair", 1, 0.91, 0.8, 10, 20, 30, 40)], w, h, 1.0, 2.0, 3.0)


def make(delay=0.0, **cfg):
    det = FakeDetector(delay)
    app = create_app(Config(max_upload_bytes=cfg.pop("max_upload_bytes", 2_000_000), max_dimension=cfg.pop("max_dimension", 4096)), detector=det)
    asyncio.get_event_loop_policy()
    return app, det


def run(coro):
    return asyncio.run(coro)


class TestModuleEntrypoint(unittest.TestCase):
    def test_uvicorn_target_is_lazy_not_a_stale_none(self):
        import server.app as m
        self.assertNotIn("app", vars(m), "a module-level `app = None` would shadow the lazy factory and break `uvicorn server.app:app`")
        self.assertTrue(callable(getattr(m, "_app_factory")))


class TestJpegParser(unittest.TestCase):
    def test_sizes(self):
        for w, h in ((640, 480), (17, 33), (4097, 16), (1280, 720)):
            self.assertEqual(jpeg.size(jpg(w, h)), (w, h))

    def test_grayscale_and_garbage(self):
        self.assertEqual(jpeg.size(jpg(64, 48, channels=1)), (64, 48))
        for bad in (b"", b"\xff\xd8", b"hello world", b"\x89PNG\r\n\x1a\n" + b"0" * 50, jpg(64, 48)[:8]):
            self.assertIsNone(jpeg.size(bad))


class TestHealthAndLabels(unittest.TestCase):
    def test_labels(self):
        app, _ = make()
        st, _, js = run(call(app, "GET", "/labels"))
        self.assertEqual((st, js["labels"]), (200, LABELS))

    def test_health_reports_ready_and_engine_info(self):
        app, _ = make()
        st, _, js = run(call(app, "GET", "/health"))
        self.assertEqual(st, 200)
        self.assertEqual((js["status"], js["model_loaded"], js["engine"]["trt_version"]), ("ok", True, "8.6.2"))
        for k in ("uptime_s", "frames_processed", "frames_dropped", "num_classes"):
            self.assertIn(k, js)

    def test_health_is_503_until_startup_finished(self):
        app = create_app(Config(), detector=None, loader=lambda: FakeDetector())
        st, _, js = run(call(app, "GET", "/health"))
        self.assertEqual((st, js["status"], js["model_loaded"]), (503, "starting", False))
        st, _, js = run(call(app, "POST", "/detect", body=jpg()))
        self.assertEqual(st, 503)

        async def go():
            await app.state.startup()
            return await call(app, "GET", "/health")
        st, _, js = run(go())
        self.assertEqual((st, js["status"]), (200, "ok"))


class TestDetect(unittest.TestCase):
    def post(self, app, body, query="", headers=None):
        return run(call(app, "POST", "/detect", body=body, query=query, headers=headers))

    def test_contract(self):
        app, det = make()
        st, _, js = self.post(app, jpg(1280, 720), "frame_id=42")
        self.assertEqual(st, 200)
        self.assertEqual((js["frame_id"], js["width"], js["height"]), (42, 1280, 720))
        for k in ("decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"):
            self.assertIsInstance(js[k], float)
        self.assertEqual(js["detections"], [{"label": "chair", "class_id": 1, "confidence": 0.91, "box_confidence": 0.8,
                                              "x": 10, "y": 20, "w": 30, "h": 40}])
        self.assertEqual(det.calls[0][0], (720, 1280, 3))                       # HxWx3 BGR frame handed to the detector

    def test_frame_id_optional(self):
        app, _ = make()
        st, _, js = self.post(app, jpg())
        self.assertEqual(st, 200); self.assertIsNone(js["frame_id"])

    def test_thresholds_forwarded_and_defaults_untouched(self):
        app, det = make()
        self.post(app, jpg(), "box_conf=0.6&class_conf=0.3&nms_iou=0.4&check_class_id=true")
        self.assertEqual(det.calls[-1][1], {"box_conf": 0.6, "class_conf": 0.3, "nms_iou": 0.4, "check_class_id": True})
        self.post(app, jpg())
        self.assertEqual(det.calls[-1][1], {"box_conf": None, "class_conf": None, "nms_iou": None, "check_class_id": None})

    def test_invalid_query_values_rejected(self):
        app, det = make()
        for q in ("box_conf=1.5", "box_conf=-0.1", "class_conf=abc", "nms_iou=2", "check_class_id=maybe", "frame_id=x"):
            self.assertEqual(self.post(app, jpg(), q)[0], 422, q)
        self.assertEqual(det.calls, [])

    def test_grayscale_jpeg_accepted(self):
        app, det = make()
        self.assertEqual(self.post(app, jpg(64, 48, channels=1))[0], 200)
        self.assertEqual(det.calls[-1][0], (48, 64, 3))

    def test_empty_body_400(self):
        app, _ = make()
        st, _, js = self.post(app, b"")
        self.assertEqual(st, 400); self.assertIn("error", js)

    def test_not_a_jpeg_415(self):
        app, _ = make()
        for bad in (b"hello world" * 10, b"\x89PNG\r\n\x1a\n" + b"0" * 100, b"GIF89a" + b"0" * 100):
            self.assertEqual(self.post(app, bad)[0], 415)

    def test_truncated_or_corrupt_jpeg_400(self):
        app, _ = make()
        good = jpg(320, 240)
        self.assertEqual(self.post(app, good[: len(good) // 3])[0], 400)
        self.assertEqual(self.post(app, good[:200] + b"\x00" * 300)[0], 400)

    def test_too_large_upload_413(self):
        app, det = make(max_upload_bytes=5000)
        big = jpg(640, 480)
        self.assertGreater(len(big), 5000)
        self.assertEqual(self.post(app, big)[0], 413)
        self.assertEqual(det.calls, [])

    def test_oversized_declared_content_length_413_without_reading(self):
        app, _ = make(max_upload_bytes=5000)
        st = run(call(app, "POST", "/detect", body=b"\xff\xd8", headers={"content-length": "99999999"}))[0]
        self.assertEqual(st, 413)

    def test_huge_dimensions_413(self):
        app, det = make(max_dimension=4096)
        self.assertEqual(self.post(app, jpg(4097, 16))[0], 413)
        self.assertEqual(self.post(app, jpg(16, 4097))[0], 413)
        self.assertEqual(det.calls, [])

    def test_detector_failure_is_500_without_leaking_internals(self):
        app, det = make()
        det.detect = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret /path/to/thing"))
        st, _, js = self.post(app, jpg())
        self.assertEqual(st, 500); self.assertNotIn("secret", str(js))

    def test_methods_and_paths(self):
        app, _ = make()
        self.assertEqual(run(call(app, "GET", "/detect"))[0], 405)
        self.assertEqual(run(call(app, "POST", "/health"))[0], 405)
        self.assertEqual(run(call(app, "GET", "/nope"))[0], 404)

    def test_nothing_written_to_disk(self):
        app, _ = make()
        tmp = tempfile.gettempdir()
        before = set(os.listdir(tmp))
        self.post(app, jpg(1280, 720)); self.post(app, b"junk")
        self.assertEqual(set(os.listdir(tmp)) - before, set())

    def test_counters(self):
        app, _ = make()
        for _ in range(3):
            self.post(app, jpg())
        self.assertEqual(run(call(app, "GET", "/health"))[2]["frames_processed"], 3)


class TestLatestFrameWins(unittest.TestCase):
    def test_older_waiting_frame_is_dropped(self):
        app, det = make(delay=0.3)

        async def go():
            a = asyncio.create_task(call(app, "POST", "/detect", body=jpg(), query="frame_id=1"))
            await asyncio.sleep(0.08)
            b = asyncio.create_task(call(app, "POST", "/detect", body=jpg(), query="frame_id=2"))
            await asyncio.sleep(0.08)
            c = asyncio.create_task(call(app, "POST", "/detect", body=jpg(), query="frame_id=3"))
            return await asyncio.gather(a, b, c)

        (sa, _, ja), (sb, _, jb), (sc, _, jc) = run(go())
        self.assertEqual((sa, sb, sc), (200, 429, 200))
        self.assertEqual((ja["frame_id"], jc["frame_id"]), (1, 3))
        self.assertEqual(len(det.calls), 2)
        self.assertEqual(run(call(app, "GET", "/health"))[2]["frames_dropped"], 1)

    def test_sequential_requests_are_never_dropped(self):
        app, det = make(delay=0.01)

        async def go():
            return [(await call(app, "POST", "/detect", body=jpg()))[0] for _ in range(5)]
        self.assertEqual(run(go()), [200] * 5)

    def test_health_not_blocked_by_inference(self):
        app, _ = make(delay=0.4)

        async def go():
            t = asyncio.create_task(call(app, "POST", "/detect", body=jpg()))
            await asyncio.sleep(0.1)
            t0 = time.perf_counter(); st = (await call(app, "GET", "/health"))[0]
            dt = time.perf_counter() - t0
            await t
            return st, dt
        st, dt = run(go())
        self.assertEqual(st, 200); self.assertLess(dt, 0.2)


if __name__ == "__main__":
    unittest.main()
