"""docker-compose.yml: static hardening checks (`docker compose config`) + live up / restart / down."""
import json, os, shutil, subprocess, time, unittest, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_COMPOSE = subprocess.run(["docker", "compose", "version"], capture_output=True).returncode == 0
ENGINE = os.path.join(ROOT, "models", "yolox_l_fp16.engine")
IMAGE = "yolo-infer-server:latest"
PORT = 18030


def compose(*args, env=None, timeout=300):
    e = dict(os.environ, COMPOSE_PROJECT_NAME="yolo-compose-test", SERVER_PORT=str(PORT)); e.update(env or {})
    return subprocess.run(["docker", "compose", *args], cwd=ROOT, capture_output=True, text=True, env=e, timeout=timeout)


def have_image(n):
    return subprocess.run(["docker", "image", "inspect", n], capture_output=True).returncode == 0


@unittest.skipUnless(HAVE_COMPOSE, "docker compose not installed")
class TestComposeFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = compose("config", "--format", "json")
        assert r.returncode == 0, r.stderr
        cls.cfg = json.loads(r.stdout); cls.svc = cls.cfg["services"]["inference"]

    def test_single_service_with_expected_image(self):
        self.assertEqual(list(self.cfg["services"]), ["inference"]); self.assertEqual(self.svc["image"], IMAGE)

    def test_port_is_bound_to_loopback_only(self):
        ports = self.svc["ports"]
        self.assertEqual(len(ports), 1)
        self.assertEqual((ports[0]["host_ip"], int(ports[0]["target"]), int(ports[0]["published"])), ("127.0.0.1", 8000, PORT))

    def test_hardening(self):
        s = self.svc
        self.assertTrue(s.get("read_only")); self.assertEqual(s.get("cap_drop"), ["ALL"])
        self.assertIn("no-new-privileges:true", s.get("security_opt", []))
        self.assertFalse(s.get("privileged", False)); self.assertNotEqual(s.get("network_mode"), "host")
        self.assertNotIn("pid", s); self.assertNotIn("cap_add", s)
        self.assertEqual(s["runtime"], "nvidia"); self.assertEqual(s["restart"], "unless-stopped")
        self.assertIn("/tmp", [t if isinstance(t, str) else t["target"] for t in s.get("tmpfs", [])] if isinstance(s.get("tmpfs"), list) else [])

    def test_models_mounted_read_only(self):
        vols = self.svc["volumes"]
        self.assertEqual(len(vols), 1)
        self.assertEqual((vols[0]["target"], vols[0].get("read_only")), ("/models", True))

    def test_build_section_matches_server_dockerfile(self):
        b = self.svc["build"]
        self.assertTrue(b["dockerfile"].endswith("server/Dockerfile")); self.assertTrue(os.path.samefile(b["context"], ROOT))

    def test_models_dir_override(self):
        r = compose("config", "--format", "json", env={"MODELS_DIR": "/somewhere/models"})
        self.assertEqual(json.loads(r.stdout)["services"]["inference"]["volumes"][0]["source"], "/somewhere/models")


@unittest.skipUnless(HAVE_COMPOSE and os.path.exists(ENGINE) and have_image(IMAGE), "needs compose, engine and server image")
class TestComposeLive(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        compose("down", "-t", "5")

    def health(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                return r.status, json.loads(r.read())
        except Exception:
            return None, None

    @staticmethod
    def _wait(cond, timeout):
        t = time.time()
        while time.time() - t < timeout:
            if cond():
                return True
            time.sleep(1)
        return False

    def test_up_healthy_restart_after_crash_and_down(self):
        r = compose("up", "-d", "--wait", "--wait-timeout", "240")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        st, js = self.health()
        self.assertEqual((st, js["status"], js["model_loaded"]), (200, "ok", True))
        cid = compose("ps", "-q", "inference").stdout.strip()
        self.assertNotEqual(cid, "")
        health = subprocess.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", cid], capture_output=True, text=True).stdout.strip()
        self.assertEqual(health, "healthy")
        # `docker kill` counts as a manual stop (Docker then never restarts it), so make the server process itself exit:
        # SIGTERM to PID 1 from inside the container = the app dying on its own.
        subprocess.run(["docker", "exec", cid, "python3", "-c", "import os, signal; os.kill(1, signal.SIGTERM)"], capture_output=True)
        self.assertTrue(self._wait(lambda: self.health()[0] is None, 60), "server should have gone down")
        deadline = time.time() + 150; ok = False
        while time.time() < deadline:
            st, js = self.health()
            if st == 200:
                ok = True; break
            time.sleep(2)
        self.assertTrue(ok, "container must restart on its own after a crash (restart: unless-stopped)")
        r = compose("down", "-t", "5")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(compose("ps", "-q").stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
