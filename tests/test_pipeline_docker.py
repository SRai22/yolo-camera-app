"""Host-side wrapper: makes an OpenCV fixture (host has cv2), then runs tests.test_pipeline inside the slim image."""
import os, subprocess, tempfile, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLIM = os.environ.get("SLIM_IMAGE", "l4t-inference-slim:r36.3.0")


def make_fixture(path):
    import cv2
    rng = np.random.default_rng(0)
    out = {}
    for key, (w, h) in {"int_1280x720": (1280, 720), "int_1920x1080": (1920, 1080), "frac_1000x700": (1000, 700)}.items():
        base = rng.integers(0, 256, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
        img = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
        img = np.clip(img.astype(np.int16) + rng.integers(-10, 10, img.shape), 0, 255).astype(np.uint8)
        asp = w / h
        nw, nh = (640, int(640 / asp)) if w / 640 > h / 640 else (int(640 * asp), 640)
        rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        t, l = max((640 - nh) // 2, 0), max((640 - nw) // 2, 0)
        pad = cv2.copyMakeBorder(rs, t, max(640 - nh - t, 0), l, max(640 - nw - l, 0), cv2.BORDER_CONSTANT, value=(114, 114, 114))
        out["src_" + key], out["ref_" + key] = img, pad
    np.savez_compressed(path, **out)


class TestPipelineInDocker(unittest.TestCase):
    def test_pipeline_suite_in_slim_image(self):
        with tempfile.TemporaryDirectory() as d:
            make_fixture(os.path.join(d, "letterbox.npz"))
            r = subprocess.run(["docker", "run", "--rm", "--runtime", "nvidia", "--entrypoint", "bash", "-e", "PYTHONPATH=/app",
                                "-v", f"{ROOT}:/app:ro", "-v", f"{d}:/fixtures:ro", "-w", "/app", SLIM,
                                "-c", "python3 -B -m unittest -v tests.test_pipeline 2>&1"], capture_output=True, text=True, timeout=600)
            print("\n" + "\n".join(l for l in r.stdout.splitlines() if "[letterbox" in l or l.startswith(("Ran", "OK", "FAILED"))))
            self.assertEqual(r.returncode, 0, r.stdout[-4000:])


if __name__ == "__main__":
    unittest.main()
