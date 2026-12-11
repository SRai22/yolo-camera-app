"""Client CLI. Milestone 4: --headless (JSON lines on stdout, summary on stderr). Nothing is ever written to disk."""
import argparse, json, sys, time

import signal, threading

from . import api, cameras, capture, sender, session as sess, webui


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="client.app", description="Capture camera frames, send them to the inference server, print detections.")
    p.add_argument("--source", default="0", help="camera index (e.g. 0) or a video file path (default 0)")
    p.add_argument("--server", default="http://127.0.0.1:8000", help="inference server URL")
    p.add_argument("--headless", action="store_true", help="print detections as JSON lines instead of serving the web UI")
    p.add_argument("--listen", default="127.0.0.1", help="UI address (only loopback is allowed: the UI shows the live camera)")
    p.add_argument("--port", type=int, default=8080, help="UI port (default 8080, 0 = pick a free one)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N results (0 = run until Ctrl-C / end of video)")
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=720); p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", type=int, default=90, help="JPEG quality 1-100 (default 90)")
    p.add_argument("--box-conf", type=float); p.add_argument("--class-conf", type=float); p.add_argument("--nms-iou", type=float)
    p.add_argument("--wait-for-server", type=float, default=15.0, help="seconds to wait for the server to become healthy (default 15)")
    p.add_argument("--open-timeout", type=float, default=5.0, help="seconds to wait for the camera/video to open (default 5)")
    return p.parse_args(argv)


def wait_for_server(client, timeout):
    deadline, last = time.time() + timeout, None
    while True:
        try:
            client.health()
            return True, None
        except api.ServerDown as e:
            last = str(e)
        if time.time() >= deadline:
            return False, last
        time.sleep(0.25)


def run_ui(a, source):
    if a.listen != "127.0.0.1":
        print("refusing to listen on a non-loopback address: the UI shows the live camera (use 127.0.0.1)", file=sys.stderr)
        return 2
    try:
        session = sess.Session(source, a.server, width=a.width, height=a.height, fps=a.fps, quality=a.quality, box_conf=a.box_conf,
                               class_conf=a.class_conf, nms_iou=a.nms_iou).start()
    except ValueError as e:
        print(f"invalid option: {e}", file=sys.stderr)
        return 2
    try:
        ui = webui.WebUI(session, port=a.port, cameras_fn=cameras.list_cameras).start()
    except OSError as e:
        session.stop(); print(f"cannot start the UI on port {a.port}: {e}", file=sys.stderr); return 2
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    print(f"Web UI: {ui.url}", flush=True)
    stop.wait()
    ui.stop(); session.stop()
    return 0


def main(argv=None):
    a = parse_args(argv)
    source = int(a.source) if a.source.isdigit() else a.source
    if not a.headless:
        return run_ui(a, source)
    client = api.DetectorClient(a.server, timeout=2.0)
    ok, err = wait_for_server(client, a.wait_for_server)
    if not ok:
        print(f"inference server not reachable at {a.server} ({err})", file=sys.stderr)
        return 2
    cap = capture.Capture(capture.make_opener(source, a.width, a.height, a.fps), live=isinstance(source, int)).start()
    deadline = time.time() + a.open_timeout
    while time.time() < deadline and cap.latest() is None and not cap.status.ended:
        time.sleep(0.05)
    if cap.latest() is None:
        cap.stop()
        print(f"cannot open source {a.source!r}: {cap.status.error or 'no frames received'}", file=sys.stderr)
        return 3
    try:
        snd = sender.Sender(cap, client, quality=a.quality, box_conf=a.box_conf, class_conf=a.class_conf, nms_iou=a.nms_iou).start()
    except ValueError as e:
        cap.stop(); print(f"invalid option: {e}", file=sys.stderr); return 2
    printed, last_id, idle_since = 0, None, None
    try:
        while not a.max_frames or printed < a.max_frames:
            r = snd.latest_result()
            if r is not None and r.frame_id != last_id:
                last_id, idle_since = r.frame_id, None
                print(json.dumps({"frame_id": r.frame_id, "width": r.width, "height": r.height, "rtt_ms": round(r.rtt_ms, 1),
                                  "detections": [{k: d[k] for k in ("label", "class_id", "confidence", "x", "y", "w", "h")}
                                                 for d in r.detections]}), flush=True)
                printed += 1
            elif cap.status.ended:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > 1.0:
                    break
            time.sleep(0.01)
    except KeyboardInterrupt:
        return 130
    finally:
        s = snd.stats()
        snd.stop(); cap.stop()
        print(f"frames={printed} sent={s['sent']} dropped={s['dropped']} errors={s['errors']} skipped={s['skipped']} "
              f"fps={s['fps']:.1f} rtt_ms={s['rtt_ms']:.1f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
