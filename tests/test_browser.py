"""Real-browser test: headless Chromium drives the actual page (clicks, sliders, select) against Session + fake servers.
Skipped when chromium or node is missing. Uses only synthetic frames; the browser profile lives in a temp dir under $HOME
(snap-packaged Chromium cannot write to /tmp)."""
import json, os, shutil, socket, subprocess, tempfile, time, unittest, urllib.request

from tests.test_webui import Env, CAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMIUM = shutil.which("chromium-browser") or shutil.which("chromium") or shutil.which("google-chrome")
NODE = shutil.which("node")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def up(port, timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1); return True
        except Exception:
            time.sleep(0.25)
    return False


@unittest.skipUnless(CHROMIUM and NODE, "needs chromium and node")
class TestInRealBrowser(unittest.TestCase):
    def test_page_works_end_to_end(self):
        e = Env()
        e.srv.label = '<img src=x onerror="window.__xss=1">'                      # hostile label: must be shown as text only
        home = os.path.expanduser("~")
        prof = tempfile.mkdtemp(prefix="ui-test-", dir=os.path.join(home, ".cache") if os.path.isdir(os.path.join(home, ".cache")) else home)
        dport = free_port()
        chrome = subprocess.Popen([CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={dport}",
                                   f"--user-data-dir={prof}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(up(dport), "chromium did not start")
            r = subprocess.run([NODE, os.path.join(ROOT, "tests", "assets", "browser_drive.mjs"), str(dport), str(e.port)],
                               capture_output=True, text=True, timeout=90)
            self.assertEqual(r.returncode, 0, r.stderr)
            o = json.loads(r.stdout.strip().splitlines()[-1])
        finally:
            chrome.terminate()
            try:
                chrome.wait(5)
            except subprocess.TimeoutExpired:
                chrome.kill()
            shutil.rmtree(prof, ignore_errors=True); e.close()

        self.assertGreater(o["videoLoaded"], 0, "MJPEG stream must decode in the browser")
        self.assertEqual(o["pills"], ["Server: ok", "Camera: ok"])
        self.assertEqual((o["initial"]["running"], o["toggle0"]), (True, "Pause detection"))
        self.assertEqual((o["paused"]["running"], o["toggle1"], o["paused"]["dets"]), (False, "Resume detection", 0))
        self.assertIn("paused", o["bannerPaused"].lower())
        self.assertEqual(o["resumed"]["running"], True); self.assertGreaterEqual(o["resumed"]["dets"], 1)
        self.assertEqual((o["sliders"]["box"], o["sliders"]["cls"], o["sliders"]["nms"]), (0.8, 0.25, 0.3),
                         "slider changes must reach the server and survive the status poll")
        self.assertEqual(o["sliderLabels"], ["0.80", "0.25", "0.30"]); self.assertEqual(o["sliderPositions"], "0.8,0.25,0.3")
        self.assertEqual((o["perClassOn"], o["perClassOff"]), (True, False))
        self.assertEqual(o["cameraOptions"], "|".join(f"{c['index']}:{c['name']}" for c in CAMS))
        self.assertEqual(o["cameraAfter"], 2); self.assertEqual(e.sources[-1], 2)
        self.assertIn('<img src=x onerror="window.__xss=1">', o["table"], "labels must be rendered as text")
        self.assertEqual((o["xssFlag"], o["imgInTable"]), ("undefined", 0))
        self.assertEqual(o["problems"], [], "no console errors or exceptions")


if __name__ == "__main__":
    unittest.main()
