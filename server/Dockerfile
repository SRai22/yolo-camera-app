# syntax=docker/dockerfile:1
# Inference server on top of the slim image. pip only exists in the FULL image, so deps are installed there and copied over.
ARG SLIM_IMAGE=l4t-inference-slim:r36.3.0
ARG FULL_IMAGE=l4t-inference-slim:full

FROM ${FULL_IMAGE} AS deps
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --target /deps -r /tmp/requirements.txt \
 && find /deps -name '__pycache__' -type d -prune -exec rm -rf {} + && rm -rf /deps/bin

FROM ${SLIM_IMAGE}
COPY --from=deps /deps /usr/local/lib/python3.10/dist-packages
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin --groups video app
COPY server/*.py /app/server/
WORKDIR /app
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    ENGINE_PATH=/models/yolox_l_fp16.engine LABELS_PATH=/models/coco_labels.txt
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status==200 else 1)"
CMD ["python3", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
