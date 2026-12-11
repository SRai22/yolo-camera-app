#!/usr/bin/env python3
"""Measure end-to-end fps and latency (camera or video file -> server -> detections) against the budget.
Exit codes: 0 budget met, 1 budget missed, 2 server not reachable, 3 source cannot open. Never writes frames anywhere."""
import argparse, json, statistics, sys, time

from client import api, capture, sender
from client.app import wait_for_server


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(len(s) * p))]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.benchmark", description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="0"); ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--seconds", type=float, default=10.0); ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--min-fps", type=float, default=15.0, help="budget: sustained fps (default 15)")
    ap.add_argument("--max-rtt-ms", type=float, default=100.0, help="budget: median round-trip latency (default 100)")
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--wait-for-server", type=float, default=15.0); ap.add_argument("--open-timeout", type=float, default=5.0)
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of the table")
    a = ap.parse_args(argv)
    source = int(a.source) if a.source.isdigit() else a.source
    client = api.DetectorClient(a.server, timeout=2.0)
    ok, err = wait_for_server(client, a.wait_for_server)
    if not ok:
        print(f"inference server not reachable at {a.server} ({err})", file=sys.stderr); return 2
    cap = capture.Capture(capture.make_opener(source, a.width, a.height, 30), live=isinstance(source, int)).start()
    t = time.time()
    while time.time() - t < a.open_timeout and cap.latest() is None and not cap.status.ended:
        time.sleep(0.05)
    if cap.latest() is None:
        cap.stop(); print(f"cannot open source {a.source!r}: {cap.status.error or 'no frames received'}", file=sys.stderr); return 3
    snd = sender.Sender(cap, client).start()
    time.sleep(a.warmup)
    seen, rows, t0 = None, [], time.time()
    while time.time() - t0 < a.seconds:
        r = snd.latest_result()
        if r is not None and r.frame_id != seen:
            seen = r.frame_id; rows.append((r.rtt_ms, r.timings))
        time.sleep(0.003)
    elapsed = time.time() - t0
    stats = snd.stats(); snd.stop(); cap.stop()
    if not rows:
        print("no results received", file=sys.stderr); return 1
    rtt = [x[0] for x in rows]
    keys = ("decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "total_ms")
    server = {k: round(statistics.median(x[1].get(k, 0.0) for x in rows), 1) for k in keys}
    fps = len(rows) / elapsed
    budget = {"min_fps": a.min_fps, "max_rtt_p50_ms": a.max_rtt_ms}
    checks = {"fps": fps >= a.min_fps, "latency": statistics.median(rtt) <= a.max_rtt_ms}
    passed = all(checks.values())
    out = {"frames": len(rows), "seconds": round(elapsed, 1), "fps": round(fps, 1),
           "rtt_ms": {"p50": round(statistics.median(rtt), 1), "p95": round(pct(rtt, 0.95), 1), "max": round(max(rtt), 1)},
           "server_ms": server, "skipped": stats["skipped"], "dropped": stats["dropped"], "errors": stats["errors"],
           "budget": budget, "passed": passed}
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{out['frames']} results in {out['seconds']} s  (skipped {out['skipped']}, dropped {out['dropped']}, errors {out['errors']})")
        print(f"round trip ms   p50 {out['rtt_ms']['p50']}   p95 {out['rtt_ms']['p95']}   max {out['rtt_ms']['max']}")
        print("server ms       decode {decode_ms}  pre {preprocess_ms}  engine {inference_ms}  post {postprocess_ms}  total {total_ms}".format(**server))
        print(f"budget: fps >= {a.min_fps:g}: {out['fps']} fps  {'PASS' if checks['fps'] else 'FAIL'}")
        print(f"budget: p50 latency <= {a.max_rtt_ms:g} ms: {out['rtt_ms']['p50']} ms  {'PASS' if checks['latency'] else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
