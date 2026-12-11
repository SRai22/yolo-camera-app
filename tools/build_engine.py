#!/usr/bin/env python3
"""Build a TensorRT engine from an ONNX file. Needs the TensorRT *builder* => run in the FULL image (tools/build_engine.sh).
Writes <out> and <out minus .engine>.json with the metadata the server checks at load time."""
import argparse, hashlib, json, os, sys
import tensorrt as trt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--workspace-mb", type=int, default=1024)
    a = ap.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    raw = open(a.onnx, "rb").read()
    if not parser.parse(raw):
        for i in range(parser.num_errors):
            print("ONNX parse error:", parser.get_error(i), file=sys.stderr)
        sys.exit("ONNX parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, a.workspace_mb << 20)
    if a.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            sys.exit("platform has no fast FP16")
        cfg.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        sys.exit("engine build failed")
    with open(a.out, "wb") as f:
        f.write(bytes(blob))

    inp, out = net.get_input(0), net.get_output(0)
    import torch
    meta = {
        "trt_version": trt.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "precision": a.precision,
        "input_name": inp.name, "input_shape": list(inp.shape),
        "output_name": out.name, "output_shape": list(out.shape),
        "num_classes": int(out.shape[-1]) - 5,
        "onnx_file": os.path.basename(a.onnx),
        "onnx_sha256": hashlib.sha256(raw).hexdigest(),
    }
    meta_path = os.path.splitext(a.out)[0] + ".json"
    json.dump(meta, open(meta_path, "w"), indent=2)
    print(f"wrote {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB) and {meta_path}")


if __name__ == "__main__":
    main()
