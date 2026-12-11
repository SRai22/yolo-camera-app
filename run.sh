#!/usr/bin/env bash
# Entry points for the yolo-camera-app. Usage: ./run.sh <command> [args]     (DRY_RUN=1 prints the commands only)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
SERVER_PORT="${SERVER_PORT:-8000}"
# MODEL: a stock COCO YOLOX with 80 classes (yolox_s, yolox_m, yolox_l, yolox_x); put MODEL.onnx in models/ (see README.md)
MODEL="${MODEL:-yolox_l}"
export ONNX="$MODEL.onnx" NAME="$MODEL" ENGINE_FILE="${MODEL}_fp16.engine" LABELS_FILE=coco_labels.txt
ENGINE="$MODELS_DIR/$ENGINE_FILE"
SLIM_IMAGE="${SLIM_IMAGE:-l4t-inference-slim:r36.3.0}"; FULL_IMAGE="${FULL_IMAGE:-l4t-inference-slim:full}"; SERVER_IMAGE="${SERVER_IMAGE:-yolo-infer-server:latest}"

run() { if [ -n "${DRY_RUN:-}" ]; then echo "+ $*"; else "$@"; fi; }
have_image() { docker image inspect "$1" >/dev/null 2>&1; }

TESTS_FAST="tests.test_client tests.test_webui tests.test_browser tests.test_ops tests.test_compose tests.test_pipeline_docker tests.test_server_docker tests.test_client_live"
TESTS_ALL="$TESTS_FAST tests.test_engine"

usage() { cat <<USAGE
yolo-camera-app: camera -> inference container -> detections in the browser

  ./run.sh doctor          check docker, GPU runtime, images, engine and camera
  ./run.sh build-engine    build the TensorRT FP16 engine from the ONNX (~10 min, once per GPU/TensorRT version)
  ./run.sh build-server    build the inference server image
  ./run.sh up              start the inference server (docker compose)
  ./run.sh down            stop it
  ./run.sh logs            follow the server logs
  ./run.sh status          ask the running server for /health
  ./run.sh client [args]   start the camera app + browser UI on http://127.0.0.1:8080  (--headless prints JSON lines)
  ./run.sh bench [args]    measure fps / latency against the budget (needs the server running)
  ./run.sh test            run the test suites (about 5 minutes)
  ./run.sh test-all        same, plus the engine build test (about 10 more minutes)
  ./run.sh help            this text

Environment: SERVER_PORT (8000), MODELS_DIR (./models), MODEL (default yolox_l), DRY_RUN=1
USAGE
}

doctor() {
  local bad=0
  ok()  { echo "✓ $*"; }
  no()  { echo "✗ $*"; bad=1; }
  if docker info >/dev/null 2>&1; then ok "docker daemon reachable"; else no "docker daemon not reachable (is docker running, are you in the docker group?)"; fi
  if docker info 2>/dev/null | grep -qi "runtimes:.*nvidia"; then ok "nvidia container runtime installed"; else no "nvidia runtime missing in docker (GPU access needs it)"; fi
  for img in "$SLIM_IMAGE" "$FULL_IMAGE"; do
    if have_image "$img"; then ok "image $img"; else no "image $img missing: build it in ../l4t-inference-slim (./build.sh)"; fi
  done
  if have_image "$SERVER_IMAGE"; then ok "images: server image $SERVER_IMAGE"; else no "images: $SERVER_IMAGE missing: ./run.sh build-server"; fi
  if [ -f "$ENGINE" ]; then ok "engine $(basename "$ENGINE") ($(du -h "$ENGINE" | cut -f1))"; else no "engine missing at $ENGINE: ./run.sh build-engine"; fi
  local cams; cams=$(python3 -c "from client import cameras; print('; '.join(f\"{c['index']}={c['name']}\" for c in cameras.list_cameras()))" 2>/dev/null)
  if [ -n "$cams" ]; then ok "camera: $cams"; else no "camera: no V4L2 capture device found (you can still use --source video.mp4)"; fi
  if [ -r /etc/nv_tegra_release ]; then echo "  L4T: $(head -n1 /etc/nv_tegra_release | cut -d, -f1-2)"; fi
  return $bad
}

cmd="${1:-help}"; [ $# -gt 0 ] && shift
case "$cmd" in
  help|-h|--help) usage ;;
  doctor) doctor ;;
  build-engine) run tools/build_engine.sh fp16 ;;
  build-server) run tools/build_server.sh ;;
  up)
    if [ ! -f "$ENGINE" ]; then echo "error: engine not found at $ENGINE: run ./run.sh build-engine first" >&2; exit 1; fi
    if [ -z "${DRY_RUN:-}" ] && ! have_image "$SERVER_IMAGE"; then echo "error: image $SERVER_IMAGE missing: run ./run.sh build-server first" >&2; exit 1; fi
    if [ -n "${DRY_RUN:-}" ]; then echo "+ MODELS_DIR=$MODELS_DIR SERVER_PORT=$SERVER_PORT docker compose up -d --wait"
    else MODELS_DIR="$MODELS_DIR" SERVER_PORT="$SERVER_PORT" docker compose up -d --wait --wait-timeout 240 && echo "inference server ready on http://127.0.0.1:$SERVER_PORT  (next: ./run.sh client)"; fi ;;
  down) run docker compose down ;;
  logs) run docker compose logs -f inference ;;
  status)
    if [ -n "${DRY_RUN:-}" ]; then echo "+ GET http://127.0.0.1:$SERVER_PORT/health"; else
      python3 -c "import urllib.request,sys; print(urllib.request.urlopen('http://127.0.0.1:$SERVER_PORT/health', timeout=3).read().decode())" 2>&1 || { echo "server not reachable on port $SERVER_PORT (./run.sh up)" >&2; exit 1; }
    fi ;;
  client) run python3 -m client.app --server "http://127.0.0.1:$SERVER_PORT" "$@" ;;
  bench)  run python3 -m tools.benchmark --server "http://127.0.0.1:$SERVER_PORT" "$@" ;;
  test)     # shellcheck disable=SC2086
            run python3 -W ignore -m unittest $TESTS_FAST ;;
  test-all) # shellcheck disable=SC2086
            run python3 -W ignore -m unittest $TESTS_ALL ;;
  *) echo "unknown command: $cmd (try ./run.sh help)" >&2; exit 2 ;;
esac
