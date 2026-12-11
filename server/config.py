import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    engine_path: str = "/models/yolox_l_fp16.engine"
    labels_path: str = "/models/coco_labels.txt"
    max_upload_bytes: int = 5_000_000      # reject bigger request bodies (413)
    max_dimension: int = 4096              # reject JPEGs wider/taller than this before decoding (413)
    warmup: int = 3                        # inferences run at startup before /health reports ok

    @classmethod
    def from_env(cls):
        e = os.environ
        return cls(e.get("ENGINE_PATH", cls.engine_path), e.get("LABELS_PATH", cls.labels_path),
                   int(e.get("MAX_UPLOAD_BYTES", cls.max_upload_bytes)), int(e.get("MAX_DIMENSION", cls.max_dimension)),
                   int(e.get("WARMUP", cls.warmup)))
