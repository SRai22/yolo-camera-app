#!/usr/bin/env bash
# Builds models/$NAME_fp16.engine (+ .json), default yolox_l_fp16, from the ONNX using the FULL image (it has the TensorRT builder).
# Usage: tools/build_engine.sh [fp16|fp32]     Env: FULL_IMAGE (default l4t-inference-slim:full)
set -euo pipefail
cd "$(dirname "$0")/.."
PREC=${1:-fp16}
FULL_IMAGE=${FULL_IMAGE:-l4t-inference-slim:full}
docker run --rm --runtime nvidia --user "$(id -u):$(id -g)" \
  -v "$PWD:/app:ro" -v "$PWD/models:/app/models" "$FULL_IMAGE" \
  python3 /app/tools/build_engine.py --onnx "/app/models/${ONNX:-yolox_l.onnx}" \
  --out "/app/models/${NAME:-yolox_l}_${PREC}.engine" --precision "$PREC"
