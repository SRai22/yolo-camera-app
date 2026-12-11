# yolo-camera-app

A camera app for NVIDIA Jetson Orin with a browser UI. It captures frames from a USB camera, sends them to an inference container
(torch + TensorRT only, no training or ROS code) running a stock [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) COCO detector
(80 classes: person, chair, laptop, ...), and shows the live video with the detected objects drawn on it. The server's
`POST /detect` is a small HTTP API that other programs can use too.

```
 HOST                                                   CONTAINER (yolo-infer-server, GPU)
┌────────────────────────────────┐   POST /detect       ┌──────────────────────────────────────┐
│ client/ (Python)               │   JPEG frame         │ server/ (FastAPI)                    │
│  capture thread (newest frame) │ ───────────────────▶ │  JPEG decode → letterbox → TensorRT  │
│  sender (1 request in flight)  │ ◀─────────────────── │  FP16 → box decode → NMS             │
│  web UI on 127.0.0.1:8080      │   JSON detections    │  models/ mounted read-only           │
└──────────────▲─────────────────┘                      └──────────────────────────────────────┘
               │ MJPEG video with boxes + JSON status
        ┌──────┴───────┐
        │ browser tab  │
        └──────────────┘
```

## Quick start

Requirements: Jetson Orin on JetPack 6.0 (L4T R36.3), Docker with the `nvidia` runtime, a V4L2 camera, host Python 3.10 with
OpenCV and NumPy (both already on JetPack). The container base images, `l4t-inference-slim:r36.3.0` (runtime) and
`l4t-inference-slim:full` (has the TensorRT builder), are built by a separate project (`l4t-inference-slim`); build them first, or pass
`SLIM_IMAGE` and `FULL_IMAGE` to use equivalent images (PyTorch with CUDA, torchvision, TensorRT 8.6 and Python 3.10).

Get a model (YOLOX-L by default, see below), then:

```bash
curl -L -o models/yolox_l.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx
./run.sh doctor          # checks docker, GPU runtime, images, engine, camera
./run.sh build-engine    # once: builds models/yolox_l_fp16.engine (about 20 min for YOLOX-L, 10 for YOLOX-s)
./run.sh build-server    # once: builds the inference server image
./run.sh up              # starts the inference container on http://127.0.0.1:8000
./run.sh client          # starts the camera app: open http://127.0.0.1:8080
./run.sh down            # stops the container
```

Other entry points: `./run.sh logs`, `./run.sh status`, `./run.sh bench`, `./run.sh test`, `./run.sh help`.
Use a video file instead of a camera with `./run.sh client --source video.mp4`, or print detections without the UI with
`./run.sh client --headless` (one JSON line per result).

## Models

Any stock YOLOX with 80 COCO classes and a 640x640 input works. Set `MODEL` (default `yolox_l`) and put `<MODEL>.onnx` from the
[YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX/releases) in `models/`:

```bash
MODEL=yolox_s ./run.sh build-engine && MODEL=yolox_s ./run.sh up
```

| Model | Engine time (Orin NX 16 GB, FP16) | Pipeline rate with a live camera |
|---|---|---|
| `yolox_s` | about 19 ms | 12.7 fps |
| `yolox_l` | about 28 to 45 ms | 9.9 fps |

YOLOX-L finds more small objects and fewer duplicates; YOLOX-s is faster. The ONNX weights are Apache-2.0 licensed by their authors.

## How it works

| Part | What it does |
|---|---|
| [client/capture.py](client/capture.py) | Reads the camera (MJPG 1280×720) in a thread and keeps only the newest frame; reconnects if the camera drops out |
| [client/sender.py](client/sender.py) | Sends the newest frame as JPEG, one request at a time; backs off when the server is down; skips frames instead of queueing |
| [client/webui.py](client/webui.py) | Loopback-only web server: page, status API, settings API, MJPEG stream with the boxes drawn |
| [server/app.py](server/app.py) | `/detect`, `/health`, `/labels`; when frames arrive faster than the GPU can process them the older waiting frame is dropped (HTTP 429) |
| [server/pipeline.py](server/pipeline.py) | Letterbox with grey (114) padding (OpenCV `INTER_AREA` semantics), raw 0–255 BGR input, grid/stride decode, class-score confidence, class-agnostic NMS |
| [server/engine.py](server/engine.py) | Loads the TensorRT engine, refuses one built with a different TensorRT version |
| [tools/build_engine.py](tools/build_engine.py) | Builds the engine from the ONNX inside the `full` image (it has the TensorRT builder; the slim image does not) |

Default thresholds: objectness 0.5, class confidence 0.4, NMS IoU 0.5 (class-agnostic).
All three can be changed live with the sliders in the page.

## Configuration

Environment variables (compose and `run.sh`): `SERVER_PORT` (8000), `MODELS_DIR` (`./models`), `MODEL` (`yolox_l`).
Inside the server container: `ENGINE_PATH`, `LABELS_PATH`, `MAX_UPLOAD_BYTES` (5 MB), `MAX_DIMENSION` (4096 px), `WARMUP` (3 inferences).

Client flags (`./run.sh client --help`): `--source` (camera index or video file, default 0), `--port` (UI port, default 8080),
`--server`, `--headless`, `--box-conf`, `--class-conf`, `--nms-iou`, `--quality` (JPEG quality, default 90),
`--width/--height/--fps` (camera request, default 1280×720@30).

## API

The server listens on `127.0.0.1:8000` only.

- `POST /detect` with a JPEG body. Optional query parameters: `box_conf`, `class_conf`, `nms_iou`, `check_class_id`, `frame_id`.
- `GET /health` returns 200 `{"status":"ok", ...}` once the model is loaded and warmed up, 503 `{"status":"starting"}` before.
- `GET /labels` returns the class list.

```json
{"frame_id": 7, "width": 1280, "height": 720,
 "decode_ms": 10.0, "preprocess_ms": 5.8, "inference_ms": 19.7, "postprocess_ms": 1.8, "total_ms": 40.9,
 "detections": [{"label": "chair", "class_id": 56, "confidence": 0.91, "box_confidence": 0.8, "x": 100, "y": 50, "w": 200, "h": 400}]}
```

Boxes are `x, y` (top-left) and `w, h` in pixels of the frame that was sent.

| Status | Meaning |
|---|---|
| 400 | empty body, corrupt or truncated JPEG |
| 413 | body larger than 5 MB or image larger than 4096 px |
| 415 | not a JPEG |
| 422 | query parameter out of range |
| 429 | frame dropped because a newer one is waiting (normal under load) |
| 503 | model still loading |

## Privacy and security

This app sees video of people, so it is conservative by default:

- Frames are never written to disk, neither by the client nor by the server, and no frames or pixel data appear in logs.
  Logs only contain counts, timings and class names. The server keeps nothing between requests.
- Both ports (8000 for the server, 8080 for the UI) are bound to the loopback address. The UI refuses to listen anywhere else,
  because it streams the live camera; sharing it over a network would need authentication and TLS first.
- The UI rejects requests with a foreign `Host` or `Origin` header (protection against other websites talking to it), sends a
  strict Content-Security-Policy, loads nothing from the internet and renders labels as plain text.
- The container runs as a non-root user with a read-only filesystem, all capabilities dropped and `no-new-privileges`;
  the model directory is mounted read-only.

## Tests

```bash
./run.sh test       # about 5 minutes: client, UI (including a headless Chromium run), server, pipeline, compose
./run.sh test-all   # plus the engine build test (about 10 more minutes)
```

The suites: `tests/test_pipeline.py` (decode, NMS and letterbox against OpenCV), `tests/test_server_app.py` (API behaviour,
dropping, limits; runs inside the container image), `tests/test_server_docker.py` (the real container and engine),
`tests/test_client.py` and `tests/test_webui.py` (fake camera and fake server), `tests/test_browser.py` (real page in headless
Chromium), `tests/test_client_live.py` (client against the real container), `tests/test_compose.py` (hardening and restart after
a crash), `tests/test_engine.py` (engine build, FP16 vs FP32).

## Troubleshooting

- **`./run.sh doctor` shows ✗**: it names what to do (usually build an image or the engine).
- **"engine built with TensorRT x, runtime is y"**: the engine is tied to the GPU and TensorRT version. Run `./run.sh build-engine` again.
- **Server stays "starting"**: `./run.sh logs`. Model loading plus warmup takes up to a minute after `up`.
- **UI says "Camera not available"**: another program may hold the camera, or your user is not in the `video` group.
  The picker only lists capture devices (a BRIO also shows a second, infrared device).
- **Slower than the numbers below**: the Jetson GPU idles at a low clock between frames. `sudo jetson_clocks` pins the clocks
  at maximum (the setting resets on reboot, and the board runs warmer).
- **Port already in use**: `SERVER_PORT=8001 ./run.sh up` and `./run.sh client` (it follows `SERVER_PORT`), or `--port` for the UI.

## Performance

Measured with `./run.sh bench` (20 s), a Jetson Orin NX 16 GB at default clocks, a USB camera at 1280×720, the real inference
container. The camera delivers about 15 to 17 frames per second in indoor light, and one request is in flight at a time.

| | `yolox_s` | `yolox_l` |
|---|---|---|
| Throughput | 12.7 fps | 9.9 fps |
| Round trip, median / 95th percentile | 60 ms / 63 ms | 84 ms / 88 ms |
| Server time per frame | 54 ms | 78 ms |
| of which: JPEG decode / preprocess / engine / postprocess | 21 / 6 / 19 / 5 ms | 21 / 5 / 46 / 5 ms |

`./run.sh bench` checks a budget of 15 fps and 100 ms median latency (`--min-fps`, `--max-rtt-ms`); neither model reaches 15 fps with
this camera in this light. With default clocks the GPU idles at a low frequency between frames, so the engine is slower than a
back-to-back benchmark: `sudo jetson_clocks` pins the clocks at maximum (it resets on reboot and the board runs warmer).
JPEG decoding runs on the CPU (the torchvision build has no nvJPEG).

## Limits

- Jetson Orin on JetPack 6.0 only; the engine and the image versions are pinned to it.
- 80-class COCO YOLOX models only (the class count must match `models/coco_labels.txt`).
- FP16 only. INT8 would need a calibration set.
- One camera at a time; the UI supports several viewers but one session.
- No authentication: loopback only, by design (see Privacy and security).
- Only the top-level Python packages of the server image are version-pinned, not their dependencies.
- The page needs a modern browser with MJPEG support (any current Chromium or Firefox).

## License

Apache License 2.0, see [LICENSE](LICENSE). The YOLOX models and code this app runs come from
[Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), also Apache-2.0; their weights are downloaded by you, not
included here. Python dependencies of the server image (FastAPI, uvicorn and others, listed in server/requirements.txt) keep their own licenses.
