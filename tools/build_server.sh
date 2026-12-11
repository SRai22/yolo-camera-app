#!/usr/bin/env bash
# Builds the inference server image (yolo-infer-server:latest) on top of the slim image. Env: SLIM_IMAGE, FULL_IMAGE.
set -euo pipefail
cd "$(dirname "$0")/.."
docker build --network host -f server/Dockerfile -t "${SERVER_IMAGE:-yolo-infer-server:latest}" \
  --build-arg "SLIM_IMAGE=${SLIM_IMAGE:-l4t-inference-slim:r36.3.0}" --build-arg "FULL_IMAGE=${FULL_IMAGE:-l4t-inference-slim:full}" .
