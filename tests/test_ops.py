"""Milestone 6: run.sh entry points, README consistency, benchmark tool. Host-only, no GPU/Docker needed (DRY_RUN=1)."""
import json, os, re, stat, subprocess, sys, tempfile, unittest

import cv2
import numpy as np

from tests.fakes import FakeServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMANDS = ("help", "doctor", "build-engine", "build-server", "up", "down", "logs", "status", "client", "bench", "test", "test-all")


def sh(*args, env=None, timeout=60):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run(["bash", os.path.join(ROOT, "run.sh"), *args], cwd=ROOT, capture_output=True, text=True, env=e, timeout=timeout)


class TestRunScript(unittest.TestCase):
    def test_executable_and_parses(self):
        self.assertTrue(os.stat(os.path.join(ROOT, "run.sh")).st_mode & stat.S_IXUSR)
        subprocess.run(["bash", "-n", os.path.join(ROOT, "run.sh")], check=True)

    def test_help_lists_every_command(self):
        for args in (("help",), ()):
            r = sh(*args)
            self.assertEqual(r.returncode, 0, r.stderr)
            for c in COMMANDS:
                self.assertIn(c, r.stdout, c)

    def test_unknown_command_exit_2(self):
        r = sh("frobnicate")
        self.assertEqual(r.returncode, 2); self.assertIn("unknown command", r.stderr.lower())

    def test_dry_run_prints_the_commands(self):
        cases = {"build-engine": "tools/build_engine.sh fp16", "build-server": "tools/build_server.sh", "up": "docker compose up -d --wait",
                 "down": "docker compose down", "logs": "docker compose logs -f", "client": "python3 -m client.app",
                 "bench": "python3 -m tools.benchmark", "test": "unittest", "test-all": "unittest"}
        for cmd, expect in cases.items():
            r = sh(cmd, env={"DRY_RUN": "1"})
            self.assertEqual(r.returncode, 0, f"{cmd}: {r.stderr}")
            self.assertIn(expect, r.stdout, cmd)
            self.assertTrue(all(l.startswith("+ ") for l in r.stdout.splitlines() if l.strip()), f"{cmd}: dry run must only print")

    def test_client_arguments_are_passed_through(self):
        r = sh("client", "--source", "2", "--port", "9000", env={"DRY_RUN": "1"})
        self.assertIn("python3 -m client.app --server http://127.0.0.1:8000 --source 2 --port 9000", r.stdout)   # user flags come last and win
        r = sh("client", "--server", "http://127.0.0.1:9999", env={"DRY_RUN": "1"})
        self.assertTrue(r.stdout.strip().endswith("--server http://127.0.0.1:9999"))

    def test_up_refuses_without_engine(self):
        r = sh("up", env={"MODELS_DIR": "/nonexistent", "DRY_RUN": "1"})
        self.assertEqual(r.returncode, 1); self.assertIn("build-engine", r.stderr)

    def test_models_dir_is_passed_to_compose(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "yolox_l_fp16.engine"), "w").close()
            r = sh("up", env={"MODELS_DIR": d, "DRY_RUN": "1"})
        self.assertEqual(r.returncode, 0, r.stderr); self.assertIn(f"MODELS_DIR={d}", r.stdout)

    def test_doctor_reports_checks_with_clear_marks(self):
        r = sh("doctor")
        self.assertIn(r.returncode, (0, 1))
        for topic in ("docker", "nvidia", "engine", "camera", "images"):
            self.assertRegex(r.stdout.lower(), topic)
        self.assertRegex(r.stdout, r"[✓✗]")


class TestReadme(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "README.md")) as f:
            cls.txt = f.read()

    def test_sections(self):
        for h in ("Quick start", "How it works", "Configuration", "API", "Privacy", "Tests", "Troubleshooting", "Performance", "Limits"):
            self.assertRegex(self.txt, rf"(?m)^#+ .*{h}", h)

    def test_every_run_command_is_documented_and_exists(self):
        documented = set(re.findall(r"\./run\.sh ([a-z-]+)", self.txt))
        self.assertTrue({"doctor", "build-engine", "build-server", "up", "client", "down"} <= documented)
        self.assertTrue(documented <= set(COMMANDS), documented - set(COMMANDS))

    def test_relative_links_and_paths_exist(self):
        for rel in set(re.findall(r"\]\(((?!http|#)[^)\s]+)\)", self.txt)):
            self.assertTrue(os.path.exists(os.path.join(ROOT, rel.split("#")[0])), rel)

    def test_ports_match_compose_and_cli(self):
        self.assertIn("8000", self.txt); self.assertIn("8080", self.txt)
        self.assertIn("127.0.0.1", self.txt)

    def test_privacy_statements_present(self):
        low = self.txt.lower()
        for must in ("never written to disk", "loopback", "no frames"):
            self.assertIn(must, low)

    def test_no_placeholders(self):
        for bad in ("TODO", "FIXME", "XXX", "lorem"):
            self.assertNotIn(bad, self.txt)


# ------------------------------------------------------------------------------------------------- benchmark tool
def make_video(path, fps=30, n=120):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(n):
        vw.write(np.full((240, 320, 3), 10 + i % 200, np.uint8))
    vw.release()


def bench(*args, timeout=60):
    return subprocess.run([sys.executable, "-m", "tools.benchmark", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


class TestBenchmark(unittest.TestCase):
    def run_case(self, delay, *extra):
        srv = FakeServer(delay=delay).start()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi"); make_video(p)
            before = set(os.listdir(d))
            try:
                r = bench("--source", p, "--server", srv.url, "--seconds", "2.5", "--warmup", "0.5", *extra)
            finally:
                srv.stop()
            self.assertEqual(set(os.listdir(d)), before, "benchmark must not write files")
        return r

    def test_passes_when_fast(self):
        r = self.run_case(0.0, "--min-fps", "10", "--max-rtt-ms", "100")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS", r.stdout); self.assertNotIn("FAIL", r.stdout)
        for k in ("fps", "p50", "p95", "decode", "engine"):
            self.assertIn(k, r.stdout)

    def test_fails_when_slow(self):
        r = self.run_case(0.25, "--min-fps", "15", "--max-rtt-ms", "100")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr); self.assertIn("FAIL", r.stdout)

    def test_json_output(self):
        r = self.run_case(0.0, "--json", "--min-fps", "5")
        self.assertEqual(r.returncode, 0, r.stderr)
        js = json.loads(r.stdout)
        for k in ("frames", "seconds", "fps", "rtt_ms", "server_ms", "budget", "passed"):
            self.assertIn(k, js)
        self.assertEqual(set(js["rtt_ms"]), {"p50", "p95", "max"}); self.assertTrue(js["passed"])
        self.assertGreater(js["fps"], 5)

    def test_server_unreachable_exit_2(self):
        dead = FakeServer().start(); url = dead.url; dead.stop()
        r = bench("--source", "0", "--server", url, "--seconds", "1", "--wait-for-server", "1")
        self.assertEqual(r.returncode, 2); self.assertIn("not reachable", r.stderr.lower())

    def test_bad_source_exit_3(self):
        srv = FakeServer().start()
        try:
            r = bench("--source", "/nonexistent.avi", "--server", srv.url, "--seconds", "1", "--open-timeout", "1")
        finally:
            srv.stop()
        self.assertEqual(r.returncode, 3)


if __name__ == "__main__":
    unittest.main()
