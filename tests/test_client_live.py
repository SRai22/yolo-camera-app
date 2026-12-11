"""Live test: the real client CLI against the real inference container (real engine, GPU). Source = a generated video file.
Needs yolo-infer-server:latest (tools/build_server.sh) and the engine (tools/build_engine.sh). Camera-free and file-free:
the video is generated in a temp dir and deleted afterwards."""
import json, os, re, statistics, subprocess, sys, tempfile, time, unittest
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.environ.get("SERVER_IMAGE", "yolo-infer-server:latest")
ENGINE = os.path.join(ROOT, "models", "yolox_l_fp16.engine")
PORT = 18002


def have_image(n):
    return subprocess.run(["docker", "image", "inspect", n], capture_output=True).returncode == 0


@unittest.skipUnless(have_image(IMAGE) and os.path.exists(ENGINE), "needs server image and engine")
class TestClientAgainstRealServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["docker", "rm", "-f", "yolo-live-test"], capture_output=True)
        r = subprocess.run(["docker", "run", "-d", "--name", "yolo-live-test", "--runtime", "nvidia", "--read-only", "--tmpfs", "/tmp",
                            "-p", f"127.0.0.1:{PORT}:8000", "-v", f"{ROOT}/models:/models:ro", IMAGE], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        cls.cid = r.stdout.strip()

    @classmethod
    def tearDownClass(cls):
        subprocess.run(["docker", "rm", "-f", cls.cid], capture_output=True)

    def run_client(self, video, n):
        r = subprocess.run([sys.executable, "-m", "client.app", "--source", video, "--server", f"http://127.0.0.1:{PORT}", "--headless",
                            "--max-frames", str(n), "--wait-for-server", "120"], cwd=ROOT, capture_output=True, text=True, timeout=180)
        return r

    def test_end_to_end_headless_with_video_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi")
            vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
            for i in range(150):
                img = np.full((720, 1280, 3), (90, 120, 150), np.uint8)
                cv2.rectangle(img, (100 + i * 4, 250), (400 + i * 4, 700), (40, 200, 80), -1)
                vw.write(img)
            vw.release()
            r = self.run_client(p, 60)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [json.loads(l) for l in r.stdout.splitlines()]
        self.assertEqual(len(lines), 60)
        self.assertTrue(all((l["width"], l["height"]) == (1280, 720) for l in lines))
        ids = [l["frame_id"] for l in lines]
        self.assertEqual(ids, sorted(set(ids)))
        m = dict(re.findall(r"(\w+)=([\d.]+)", r.stderr))
        rtts = [l["rtt_ms"] for l in lines[10:]]
        print(f"\n[client e2e, video file 720p] fps {m['fps']} | rtt p50 {statistics.median(rtts):.1f} ms | "
              f"sent {m['sent']} dropped {m['dropped']} errors {m['errors']} skipped {m['skipped']}")
        self.assertEqual(m["errors"], "0")
        self.assertLess(statistics.median(rtts), 100.0)
        self.assertGreater(float(m["fps"]), 10.0)


if __name__ == "__main__":
    unittest.main()
