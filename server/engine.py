"""TensorRT engine wrapper (runtime only: works in the slim image, no builder needed)."""
import json, os
import tensorrt as trt
import torch


class EngineMismatch(RuntimeError):
    """Engine metadata does not match this runtime (TensorRT version / missing metadata)."""


class Engine:
    def __init__(self, engine_path, check_meta=True):
        if not os.path.exists(engine_path):
            raise FileNotFoundError(engine_path)
        self.meta = None
        if check_meta:
            meta_path = os.path.splitext(engine_path)[0] + ".json"
            if not os.path.exists(meta_path):
                raise EngineMismatch(f"metadata file missing: {meta_path} (rebuild with tools/build_engine.sh)")
            with open(meta_path) as f:
                self.meta = json.load(f)
            if self.meta["trt_version"] != trt.__version__:
                raise EngineMismatch(f"engine built with TensorRT {self.meta['trt_version']}, runtime is {trt.__version__}; "
                                     "rebuild with tools/build_engine.sh")
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        with open(engine_path, "rb") as f:
            self._engine = self._runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise EngineMismatch("failed to deserialize engine (wrong GPU or TensorRT version?)")
        self._ctx = self._engine.create_execution_context()
        self._in_idx, self._out_idx = 0, 1
        for i in range(self._engine.num_bindings):
            if self._engine.binding_is_input(i):
                self._in_idx = i
            else:
                self._out_idx = i
        self.input_shape = tuple(self._engine.get_binding_shape(self._in_idx))
        self.output_shape = tuple(self._engine.get_binding_shape(self._out_idx))
        self._out = torch.empty(self.output_shape, dtype=torch.float32, device="cuda")

    def infer(self, x):
        """x: float32 CUDA tensor with the engine's input shape. Returns the (reused) output buffer: clone() to keep it."""
        if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.float32 or tuple(x.shape) != self.input_shape:
            raise ValueError(f"expected float32 CUDA tensor {self.input_shape}, got "
                             f"{getattr(x, 'dtype', type(x))} {getattr(x, 'device', '')} {tuple(getattr(x, 'shape', ()))}")
        x = x.contiguous()
        bindings = [0] * self._engine.num_bindings
        bindings[self._in_idx] = int(x.data_ptr())
        bindings[self._out_idx] = int(self._out.data_ptr())
        if not self._ctx.execute_v2(bindings):
            raise RuntimeError("TensorRT execution failed")
        return self._out
