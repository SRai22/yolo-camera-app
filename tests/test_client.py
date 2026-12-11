"""Client tests (host Python: stdlib + OpenCV + NumPy only). Fake camera + fake server, no hardware, no GPU, no Docker."""
import json, os, subprocess, sys, tempfile, time, unittest
import cv2
import numpy as np

from client import api, capture, draw, sender
from tests.fakes import FakeCamera, FakeCv, FakeServer, Opener, wait_for

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_avi(path, n=15, w=160, h=120, fps=20):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), 10 + i * 10, np.uint8))
    vw.release()


# ------------------------------------------------------------------------------------------------- capture
class TestCapture(unittest.TestCase):
    def test_keeps_only_the_newest_frame(self):
        cap = capture.Capture(Opener(make=lambda: FakeCamera(fps=200))).start()
        try:
            self.assertTrue(wait_for(lambda: cap.latest() is not None))
            time.sleep(0.5)                                         # consumer is "slow": 100+ frames go by
            f = cap.latest()
            self.assertGreater(f.seq, 50)
            self.assertAlmostEqual(int(f.image[0, 0, 0]), f.seq % 250 + 1, delta=0)   # frame content == its own sequence number
            self.assertEqual(cap.status.frames, f.seq)
        finally:
            cap.stop()

    def test_wait_next_blocks_until_newer_frame_and_times_out(self):
        cap = capture.Capture(Opener(make=lambda: FakeCamera(fps=50))).start()
        try:
            f1 = cap.wait_next(0, 2.0)
            f2 = cap.wait_next(f1.seq, 2.0)
            self.assertGreater(f2.seq, f1.seq)
        finally:
            cap.stop()
        t = time.time()
        self.assertIsNone(capture.Capture(Opener(failures=999)).wait_next(0, 0.15))
        self.assertLess(time.time() - t, 1.0)

    def test_reconnects_when_open_fails_then_works(self):
        op = Opener(failures=2)
        cap = capture.Capture(op, reconnect_delay=0.05).start()
        try:
            self.assertTrue(wait_for(lambda: cap.latest() is not None))
            self.assertGreaterEqual(op.calls, 3)
            self.assertTrue(cap.status.opened); self.assertIsNone(cap.status.error)
        finally:
            cap.stop()

    def test_error_is_reported_while_camera_is_missing(self):
        cap = capture.Capture(Opener(failures=10 ** 6), reconnect_delay=0.05).start()
        try:
            self.assertTrue(wait_for(lambda: cap.status.error is not None))
            self.assertFalse(cap.status.opened)
        finally:
            cap.stop()

    def test_reopens_after_read_failure_and_seq_keeps_increasing(self):
        op = Opener(make=lambda: FakeCamera(fps=200, fail_after=20))
        cap = capture.Capture(op, reconnect_delay=0.05).start()
        try:
            self.assertTrue(wait_for(lambda: len(op.cams) >= 2, 5))
            self.assertTrue(op.cams[0].released, "failed camera must be released before reopening")
            self.assertTrue(wait_for(lambda: cap.latest() and cap.latest().seq > 20, 5))
            self.assertGreaterEqual(cap.status.reopen_count, 1)
        finally:
            cap.stop()

    def test_stop_is_prompt_and_releases_camera(self):
        op = Opener(make=lambda: FakeCamera(fps=30))
        cap = capture.Capture(op).start()
        self.assertTrue(wait_for(lambda: cap.latest() is not None))
        t = time.time(); cap.stop()
        self.assertLess(time.time() - t, 1.5)
        self.assertTrue(op.cams[0].released)

    def test_exception_in_opener_does_not_kill_thread(self):
        calls = {"n": 0}

        def opener():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("boom")
            return FakeCamera()
        cap = capture.Capture(opener, reconnect_delay=0.05).start()
        try:
            self.assertTrue(wait_for(lambda: cap.latest() is not None))
        finally:
            cap.stop()

    def test_video_file_plays_to_the_end(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi"); make_avi(p, n=15)
            cap = capture.Capture(capture.make_opener(p), live=False, realtime=False).start()
            try:
                self.assertTrue(wait_for(lambda: cap.status.ended, 5))
                self.assertEqual(cap.status.frames, 15)
            finally:
                cap.stop()

    def test_video_file_loops_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi"); make_avi(p, n=5)
            cap = capture.Capture(capture.make_opener(p), live=False, realtime=False, loop=True).start()
            try:
                self.assertTrue(wait_for(lambda: cap.status.frames > 12, 5))
                self.assertFalse(cap.status.ended)
            finally:
                cap.stop()


class TestMakeOpener(unittest.TestCase):
    def test_camera_index_uses_v4l2_mjpg_and_requested_size(self):
        cv = FakeCv()
        cam = capture.make_opener(0, width=1280, height=720, fps=30, cv=cv)()
        self.assertEqual(cv.opened_with, [(0, 200)])
        sets = dict(cam.sets)
        self.assertEqual((sets[3], sets[4], sets[5], sets[38]), (1280, 720, 30, 1))
        self.assertEqual(sets[6], FakeCv.VideoWriter_fourcc(*"MJPG"))

    def test_file_path_opens_plain_and_changes_nothing(self):
        cv = FakeCv()
        cam = capture.make_opener("/some/video.mp4", cv=cv)()
        self.assertEqual(cv.opened_with, [("/some/video.mp4",)]); self.assertEqual(cam.sets, [])


# ------------------------------------------------------------------------------------------------- api client
class TestApiClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = FakeServer().start()
        cls.jp = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def setUp(self):
        self.srv.script.clear(); self.srv.requests.clear(); self.srv.ready = True
        self.c = api.DetectorClient(self.srv.url, timeout=1.0); self.addCleanup(self.c.close)

    def test_detect_success_parses_json(self):
        r = self.c.detect(self.jp, frame_id=5)
        self.assertEqual((r["frame_id"], r["width"], r["height"]), (5, 64, 48))
        self.assertEqual(r["detections"][0]["label"], "chair")

    def test_query_only_contains_given_params(self):
        self.c.detect(self.jp)
        self.assertEqual(self.srv.requests[-1]["query"], {})
        self.c.detect(self.jp, frame_id=1, box_conf=0.6, class_conf=0.3, nms_iou=0.4, check_class_id=True)
        self.assertEqual(self.srv.requests[-1]["query"],
                         {"frame_id": "1", "box_conf": "0.6", "class_conf": "0.3", "nms_iou": "0.4", "check_class_id": "true"})

    def test_status_codes_map_to_exceptions(self):
        for code, exc in ((429, api.Dropped), (503, api.ServerNotReady), (400, api.BadRequest), (413, api.BadRequest),
                          (415, api.BadRequest), (422, api.BadRequest), (500, api.ServerError)):
            self.srv.script.append(code)
            with self.assertRaises(exc, msg=str(code)):
                self.c.detect(self.jp)
        self.assertTrue(issubclass(api.ServerNotReady, api.ServerDown))

    def test_invalid_json_is_server_error(self):
        self.srv.script.append("badjson")
        with self.assertRaises(api.ServerError):
            self.c.detect(self.jp)

    def test_dropped_connection_is_server_down_and_client_recovers(self):
        self.srv.script.append("close")
        with self.assertRaises(api.ServerDown):
            self.c.detect(self.jp)
        self.assertEqual(self.c.detect(self.jp)["width"], 64)             # fresh connection afterwards

    def test_connection_refused_is_server_down(self):
        dead = FakeServer().start(); url = dead.url; dead.stop()
        with self.assertRaises(api.ServerDown):
            api.DetectorClient(url, timeout=0.5).detect(self.jp)

    def test_timeout_is_server_down(self):
        slow = FakeServer(delay=1.0).start()
        try:
            t = time.time()
            with self.assertRaises(api.ServerDown):
                api.DetectorClient(slow.url, timeout=0.2).detect(self.jp)
            self.assertLess(time.time() - t, 0.9)
        finally:
            slow.stop()

    def test_health(self):
        self.assertEqual(self.c.health()["status"], "ok")
        self.srv.ready = False
        with self.assertRaises(api.ServerNotReady):
            self.c.health()

    def test_error_message_is_kept(self):
        self.srv.script.append(415)
        with self.assertRaises(api.BadRequest) as cm:
            self.c.detect(self.jp)
        self.assertIn("scripted 415", str(cm.exception))


# ------------------------------------------------------------------------------------------------- sender
def start_pair(srv, cam_fps=60, w=320, h=240, **kw):
    cap = capture.Capture(Opener(make=lambda: FakeCamera(w=w, h=h, fps=cam_fps)), reconnect_delay=0.05).start()
    snd = sender.Sender(cap, api.DetectorClient(srv.url, timeout=1.0), **kw).start()
    return cap, snd


class TestSender(unittest.TestCase):
    def test_sends_native_resolution_jpeg_and_publishes_result(self):
        srv = FakeServer().start(); cap, snd = start_pair(srv, w=640, h=480)
        try:
            self.assertTrue(wait_for(lambda: snd.latest_result() is not None))
            r = snd.latest_result()
            self.assertEqual((srv.detect_requests()[0]["w"], srv.detect_requests()[0]["h"]), (640, 480))
            self.assertEqual(r.detections[0]["label"], "chair")
            self.assertEqual(r.frame_id, r.frame_seq)                      # frame_id == capture sequence number
            self.assertGreater(r.rtt_ms, 0)
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_never_queues_one_in_flight_and_skips_frames(self):
        srv = FakeServer(delay=0.05).start(); cap, snd = start_pair(srv, cam_fps=100)
        try:
            time.sleep(1.0)
            s = snd.stats()
            self.assertEqual(srv.max_concurrent, 1)
            self.assertGreater(s["skipped"], 20)                           # camera ~100 fps, server ~18 fps
            self.assertLess(s["sent"], 30)
            self.assertGreater(s["sent"], 8)
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_always_sends_the_newest_frame(self):
        srv = FakeServer(delay=0.05).start(); cap, snd = start_pair(srv, cam_fps=100)
        try:
            time.sleep(0.6)
            ids = [int(r["query"]["frame_id"]) for r in srv.detect_requests()]
            self.assertEqual(ids, sorted(set(ids)))                        # strictly increasing, no repeats
            self.assertLess(cap.latest().seq - ids[-1], 20)                # lagging by a few frames at most
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_429_counts_as_dropped_not_error_and_sender_continues(self):
        srv = FakeServer().start(); srv.script.extend([429, 429])
        cap, snd = start_pair(srv)
        try:
            self.assertTrue(wait_for(lambda: snd.latest_result() is not None))
            s = snd.stats()
            self.assertEqual((s["dropped"], s["errors"]), (2, 0)); self.assertTrue(s["server_ok"])
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_server_500_and_bad_json_are_errors_but_not_fatal(self):
        srv = FakeServer().start(); srv.script.extend([500, "badjson", 400])
        cap, snd = start_pair(srv)
        try:
            self.assertTrue(wait_for(lambda: snd.latest_result() is not None))
            s = snd.stats()
            self.assertEqual(s["errors"], 3); self.assertIsNotNone(s["last_error"])
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_server_down_then_back_recovers_automatically(self):
        srv = FakeServer().start(); port = srv.port
        cap, snd = start_pair(srv)
        try:
            self.assertTrue(wait_for(lambda: snd.latest_result() is not None))
            srv.stop()
            self.assertTrue(wait_for(lambda: not snd.stats()["server_ok"], 5))
            self.assertGreater(snd.stats()["errors"], 0)
            srv2 = FakeServer(port=port).start()
            try:
                n0 = len(srv2.detect_requests())
                self.assertTrue(wait_for(lambda: snd.stats()["server_ok"] and len(srv2.detect_requests()) > n0, 8))
            finally:
                srv2.stop()
        finally:
            snd.stop(); cap.stop()

    def test_backoff_limits_request_rate_while_server_is_down(self):
        srv = FakeServer().start(); url_port = srv.port; srv.stop()
        cap = capture.Capture(Opener(make=lambda: FakeCamera(fps=100))).start()
        attempts = []
        client = api.DetectorClient(f"http://127.0.0.1:{url_port}", timeout=0.2)
        orig = client.detect
        client.detect = lambda *a, **k: (attempts.append(time.time()), orig(*a, **k))[1]
        snd = sender.Sender(cap, client).start()
        try:
            time.sleep(3.0)
            self.assertLess(len(attempts), 12)                             # exponential backoff, not a busy loop
            self.assertGreater(len(attempts), 2)
        finally:
            snd.stop(); cap.stop()

    def test_settings_are_applied_to_next_request(self):
        srv = FakeServer().start(); cap, snd = start_pair(srv)
        try:
            self.assertTrue(wait_for(lambda: snd.latest_result() is not None))
            snd.update_settings(box_conf=0.7, class_conf=0.55, nms_iou=0.3)
            n = len(srv.detect_requests())
            self.assertTrue(wait_for(lambda: len(srv.detect_requests()) > n + 2))
            q = srv.detect_requests()[-1]["query"]
            self.assertEqual((q["box_conf"], q["class_conf"], q["nms_iou"]), ("0.7", "0.55", "0.3"))
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_invalid_settings_rejected(self):
        srv = FakeServer().start(); cap, snd = start_pair(srv)
        try:
            for kw in ({"box_conf": 1.5}, {"class_conf": -1}, {"nms_iou": "x"}, {"unknown": 1}, {"quality": 0}, {"quality": 101}):
                with self.assertRaises(ValueError, msg=str(kw)):
                    snd.update_settings(**kw)
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_lower_jpeg_quality_sends_fewer_bytes(self):
        sizes = {}
        for q in (95, 30):
            srv = FakeServer().start(); cap, snd = start_pair(srv, quality=q, w=640, h=480)
            try:
                wait_for(lambda: len(srv.detect_requests()) > 0)
                sizes[q] = srv.detect_requests()[0]["size"]
            finally:
                snd.stop(); cap.stop(); srv.stop()
        self.assertGreater(sizes[95], 0); self.assertLessEqual(sizes[30], sizes[95])

    def test_stats_report_fps_and_rtt(self):
        srv = FakeServer(delay=0.02).start(); cap, snd = start_pair(srv)
        try:
            time.sleep(1.0)
            s = snd.stats()
            self.assertGreater(s["fps"], 5); self.assertGreater(s["rtt_ms"], 15)
        finally:
            snd.stop(); cap.stop(); srv.stop()

    def test_stop_is_prompt_even_while_backing_off(self):
        srv = FakeServer().start(); port = srv.port; srv.stop()
        cap = capture.Capture(Opener()).start()
        snd = sender.Sender(cap, api.DetectorClient(f"http://127.0.0.1:{port}", timeout=0.2)).start()
        time.sleep(1.0)
        t = time.time(); snd.stop(); cap.stop()
        self.assertLess(time.time() - t, 2.0)

    def test_nothing_is_written_to_disk(self):
        tmp = tempfile.gettempdir(); before = set(os.listdir(tmp)); cwd_before = set(os.listdir(ROOT))
        srv = FakeServer().start(); cap, snd = start_pair(srv)
        try:
            wait_for(lambda: snd.latest_result() is not None); time.sleep(0.3)
        finally:
            snd.stop(); cap.stop(); srv.stop()
        self.assertEqual(set(os.listdir(tmp)) - before, set()); self.assertEqual(set(os.listdir(ROOT)) - cwd_before, set())


# ------------------------------------------------------------------------------------------------- drawing
class TestDraw(unittest.TestCase):
    DET = [{"label": "chair", "class_id": 1, "confidence": 0.91, "x": 50, "y": 60, "w": 100, "h": 80}]

    def test_draws_on_a_copy_by_default(self):
        img = np.zeros((240, 320, 3), np.uint8)
        out = draw.draw_detections(img, self.DET)
        self.assertEqual(out.shape, img.shape); self.assertEqual(int(img.sum()), 0)
        self.assertGreater(int(out.sum()), 0)
        self.assertTrue(out[60, 100].any() and out[100, 50].any())          # top and left edges of the box are coloured
        self.assertFalse(out[120, 100].any())                                # interior untouched (outline only)

    def test_in_place_option(self):
        img = np.zeros((240, 320, 3), np.uint8)
        self.assertIs(draw.draw_detections(img, self.DET, copy=False), img); self.assertGreater(int(img.sum()), 0)

    def test_no_detections_returns_identical_image(self):
        img = np.random.default_rng(0).integers(0, 255, (50, 60, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(draw.draw_detections(img, []), img))

    def test_boxes_outside_or_oversized_do_not_crash(self):
        img = np.zeros((100, 100, 3), np.uint8)
        dets = [{"label": "bed", "class_id": 3, "confidence": .5, "x": -50, "y": -20, "w": 500, "h": 500},
                {"label": "person", "class_id": 0, "confidence": .5, "x": 400, "y": 400, "w": 10, "h": 10},
                {"label": "couch", "class_id": 4, "confidence": .5, "x": 10, "y": 0, "w": 0, "h": 0}]
        self.assertEqual(draw.draw_detections(img, dets).shape, img.shape)

    def test_color_is_stable_per_class_and_differs_between_classes(self):
        self.assertEqual(draw.color_for(1), draw.color_for(1))
        self.assertEqual(len({draw.color_for(i) for i in range(6)}), 6)

    def test_label_text_includes_name_and_percent(self):
        self.assertEqual(draw.label_text(self.DET[0]), "chair 91%")


# ------------------------------------------------------------------------------------------------- CLI
def cli(*args, timeout=30):
    return subprocess.run([sys.executable, "-m", "client.app", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


class TestCli(unittest.TestCase):
    def test_help(self):
        r = cli("--help")
        self.assertEqual(r.returncode, 0)
        for flag in ("--source", "--server", "--headless", "--max-frames"):
            self.assertIn(flag, r.stdout)

    def test_headless_prints_json_lines_for_each_result(self):
        srv = FakeServer().start()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi"); make_avi(p, n=40, fps=20)
            before = set(os.listdir(d))
            try:
                r = cli("--source", p, "--server", srv.url, "--headless", "--max-frames", "5", "--wait-for-server", "3")
            finally:
                srv.stop()
            self.assertEqual(set(os.listdir(d)), before, "must not write any files")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        self.assertEqual(len(lines), 5)
        self.assertTrue(all({"frame_id", "detections", "rtt_ms"} <= set(l) for l in lines))
        self.assertEqual(lines[0]["detections"][0]["label"], "chair")
        ids = [l["frame_id"] for l in lines]; self.assertEqual(ids, sorted(set(ids)))
        self.assertIn("frames", r.stderr.lower())                          # summary goes to stderr

    def test_server_unreachable_exit_code_2(self):
        dead = FakeServer().start(); url = dead.url; dead.stop()
        t = time.time()
        r = cli("--source", "0", "--server", url, "--headless", "--max-frames", "1", "--wait-for-server", "1")
        self.assertEqual(r.returncode, 2); self.assertIn("not reachable", r.stderr.lower()); self.assertLess(time.time() - t, 10)

    def test_missing_video_exit_code_3(self):
        srv = FakeServer().start()
        try:
            r = cli("--source", "/nonexistent/video.avi", "--server", srv.url, "--headless", "--max-frames", "1",
                    "--wait-for-server", "2", "--open-timeout", "1")
        finally:
            srv.stop()
        self.assertEqual(r.returncode, 3); self.assertIn("cannot open", r.stderr.lower())

    def test_server_starting_is_waited_for(self):
        srv = FakeServer(ready=False).start()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi"); make_avi(p, n=40, fps=20)
            import threading
            threading.Timer(1.0, lambda: setattr(srv, "ready", True)).start()
            try:
                r = cli("--source", p, "--server", srv.url, "--headless", "--max-frames", "2", "--wait-for-server", "10")
            finally:
                srv.stop()
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
