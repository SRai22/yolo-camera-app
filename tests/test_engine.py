"""Milestone 1: TensorRT engine built from the ONNX in the FULL image, loaded and run in the SLIM image.

Env: SLIM_IMAGE (default l4t-inference-slim:r36.3.0), FULL_IMAGE (default l4t-inference-slim:full).
Static tests need nothing; the rest need Docker, the nvidia runtime and the built images.
Order: `tools/build_engine.sh` first (creates models/yolox_l_fp16.engine + .json), then these tests.
"""
import hashlib, json, os, stat, subprocess, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
ONNX = os.path.join(MODELS, "yolox_l.onnx")
ENGINE = os.path.join(MODELS, "yolox_l_fp16.engine")
META = os.path.join(MODELS, "yolox_l_fp16.json")
SLIM = os.environ.get("SLIM_IMAGE", "l4t-inference-slim:r36.3.0")
FULL = os.environ.get("FULL_IMAGE", "l4t-inference-slim:full")


def have_image(n):
    return subprocess.run(["docker", "image", "inspect", n], capture_output=True).returncode == 0


def run(image, cmd, mounts=(), timeout=900):
    a = ["docker", "run", "--rm", "--runtime", "nvidia", "--entrypoint", "bash", "-e", "PYTHONPATH=/app"]
    for m in mounts:
        a += ["-v", m]
    return subprocess.run(a + [image, "-c", cmd], capture_output=True, text=True, timeout=timeout)


SLIM_MOUNTS = [f"{ROOT}:/app:ro"]
HAVE_ENGINE = os.path.exists(ENGINE) and os.path.exists(META)


class TestTooling(unittest.TestCase):
    def test_files_exist_and_parse(self):
        for p in ("tools/build_engine.sh", "tools/build_engine.py", "server/engine.py"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, p)), p)
        for p in ("tools/build_engine.sh",):
            self.assertTrue(os.stat(os.path.join(ROOT, p)).st_mode & stat.S_IXUSR)
            subprocess.run(["bash", "-n", os.path.join(ROOT, p)], check=True)
        subprocess.run(["python3", "-m", "py_compile", os.path.join(ROOT, "tools/build_engine.py"),
                        os.path.join(ROOT, "server/engine.py")], check=True)

    def test_inputs_present(self):
        self.assertTrue(os.path.exists(ONNX), "ONNX missing in models/")
        with open(os.path.join(MODELS, "coco_labels.txt")) as f:
            labels = [l.strip() for l in f if l.strip()]
        self.assertEqual((len(labels), labels[0]), (80, "person"))

    def test_engine_and_onnx_are_not_tracked_by_git(self):
        r = subprocess.run(["git", "check-ignore", ENGINE, ONNX], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(len(r.stdout.split()), 2)


@unittest.skipUnless(HAVE_ENGINE, "engine not built yet (run tools/build_engine.sh)")
class TestArtifacts(unittest.TestCase):
    def setUp(self):
        with open(META) as f:
            self.meta = json.load(f)

    def test_metadata_fields(self):
        for k in ("trt_version", "gpu_name", "precision", "input_name", "input_shape", "output_name", "output_shape",
                  "onnx_sha256", "num_classes"):
            self.assertIn(k, self.meta)
        self.assertEqual(self.meta["precision"], "fp16")
        self.assertEqual(self.meta["input_name"], "images")
        self.assertEqual(self.meta["input_shape"], [1, 3, 640, 640])
        self.assertEqual(self.meta["output_name"], "output")
        self.assertEqual(self.meta["output_shape"], [1, 8400, 85])
        self.assertEqual(self.meta["num_classes"], 80)
        self.assertTrue(self.meta["trt_version"].startswith("8.6"))

    def test_metadata_hash_matches_onnx(self):
        with open(ONNX, "rb") as f:
            self.assertEqual(self.meta["onnx_sha256"], hashlib.sha256(f.read()).hexdigest())

    def test_engine_is_reasonably_sized(self):
        mb = os.path.getsize(ENGINE) / 1e6
        self.assertTrue(5 < mb < 200, f"{mb:.1f} MB")


@unittest.skipUnless(HAVE_ENGINE and have_image(SLIM), "needs engine and slim image")
class TestEngineInSlim(unittest.TestCase):
    PRE = "import torch, json; from server.engine import Engine; e=Engine('/app/models/yolox_l_fp16.engine'); "

    def py(self, code, **kw):
        r = run(SLIM, f"python3 - <<'EOF'\n{self.PRE}\n{code}\nEOF", mounts=SLIM_MOUNTS, **kw)
        return r

    def test_loads_and_runs_dummy_tensor(self):
        r = self.py("x=torch.rand(1,3,640,640,device='cuda')*255; y=e.infer(x); print('SHAPE',tuple(y.shape),y.dtype,bool(torch.isfinite(y).all()))")
        self.assertIn("SHAPE (1, 8400, 85) torch.float32 True", r.stdout, r.stdout + r.stderr)

    def test_objectness_and_class_columns_are_probabilities(self):
        r = self.py("x=torch.rand(1,3,640,640,device='cuda')*255; y=e.infer(x)[0]; p=y[:,4:]; print('RANGE',float(p.min()),float(p.max()))")
        lo, hi = [float(v) for v in r.stdout.split("RANGE")[1].split()]
        self.assertGreaterEqual(lo, 0.0); self.assertLessEqual(hi, 1.0 + 1e-3)

    def test_output_is_deterministic(self):
        r = self.py("x=torch.rand(1,3,640,640,device='cuda')*255; a=e.infer(x).clone(); b=e.infer(x).clone(); print('SAME',bool((a==b).all()))")
        self.assertIn("SAME True", r.stdout, r.stdout + r.stderr)

    def test_rejects_wrong_input_shape_and_device(self):
        r = self.py("""
for bad in (torch.rand(1,3,320,320,device='cuda'), torch.rand(1,3,640,640), torch.rand(1,3,640,640,device='cuda').half()):
    try: e.infer(bad); print('NOERR')
    except ValueError as ex: print('VALUEERR')
""")
        self.assertEqual(r.stdout.count("VALUEERR"), 3, r.stdout + r.stderr)

    def test_latency_budget(self):
        r = self.py("""
import time
x=torch.rand(1,3,640,640,device='cuda')*255
for _ in range(5): e.infer(x)
torch.cuda.synchronize(); t=time.perf_counter()
for _ in range(50): e.infer(x)
torch.cuda.synchronize(); print('MS',(time.perf_counter()-t)/50*1000)""")
        ms = float(r.stdout.split("MS")[1].split()[0])
        print(f"\n[engine latency] {ms:.1f} ms/frame (FP16, batch 1)")
        self.assertLess(ms, 40.0)

    def test_trt_version_mismatch_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            os.chmod(d, 0o777)
            with open(META) as f: m = json.load(f)
            m["trt_version"] = "0.0.0"
            json.dump(m, open(os.path.join(d, "yolox_l_fp16.json"), "w"))
            r = run(SLIM, "cp /app/models/yolox_l_fp16.engine /out/ && python3 - <<'EOF'\nfrom server.engine import Engine, EngineMismatch\n"
                          "try: Engine('/out/yolox_l_fp16.engine'); print('LOADED')\nexcept EngineMismatch as ex: print('MISMATCH', ex)\nEOF",
                    mounts=SLIM_MOUNTS + [f"{d}:/out"])
            self.assertIn("MISMATCH", r.stdout, r.stdout + r.stderr)

    def test_missing_engine_file_raises(self):
        r = self.py("from server.engine import Engine\ntry: Engine('/nope.engine')\nexcept FileNotFoundError: print('FNF')")
        self.assertIn("FNF", r.stdout, r.stdout + r.stderr)

    def test_slim_image_has_no_builder(self):
        r = run(SLIM, "find / -xdev -name 'libnvinfer_builder_resource*'")
        self.assertEqual(r.stdout.strip(), "", "slim must run prebuilt engines only")


@unittest.skipUnless(HAVE_ENGINE and have_image(SLIM) and have_image(FULL), "needs engine and both images")
class TestFp16MatchesFp32(unittest.TestCase):
    def test_fp16_close_to_fp32_on_structured_image(self):
        with tempfile.TemporaryDirectory() as d:
            os.chmod(d, 0o777)
            g = run(FULL, f"python3 /app/tools/build_engine.py --onnx /app/models/yolox_l.onnx --precision fp32 "
                          f"--out /out/ref_fp32.engine", mounts=[f"{ROOT}:/app:ro", f"{d}:/out"])
            self.assertEqual(g.returncode, 0, g.stdout + g.stderr)
            code = """
import torch
from server.engine import Engine
torch.manual_seed(0)
x=torch.zeros(1,3,640,640,device='cuda'); x[:,:,100:400,150:450]=200.; x[:,0,300:600,300:600]=90.; x+=torch.rand_like(x)*20
a=Engine('/app/models/yolox_l_fp16.engine').infer(x)[0,:,4:].clone()
b=Engine('/out/ref_fp32.engine', check_meta=False).infer(x)[0,:,4:].clone()
print('MAXDIFF', float((a-b).abs().max()), 'MEANDIFF', float((a-b).abs().mean()))"""
            r = run(SLIM, f"python3 - <<'EOF'\n{code}\nEOF", mounts=SLIM_MOUNTS + [f"{d}:/out"])
            self.assertIn("MAXDIFF", r.stdout, r.stdout + r.stderr)
            mx = float(r.stdout.split("MAXDIFF")[1].split()[0]); mean = float(r.stdout.split("MEANDIFF")[1].split()[0])
            print(f"\n[fp16 vs fp32] max {mx:.4f} mean {mean:.5f}")
            self.assertLess(mean, 0.01); self.assertLess(mx, 0.15)


if __name__ == "__main__":
    unittest.main()
