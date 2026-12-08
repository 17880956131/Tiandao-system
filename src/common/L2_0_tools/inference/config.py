# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InferenceConfig:
    batch_size: int = 1
    max_seq_len: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    use_compile: bool = False
    compile_backend: str = "torch"   # "torch" | "openvino"（OpenVINO torchdynamo 后端）
    ov_device: str = ""              # OpenVINO 设备：""=CPU，可选 "GPU" / "NPU"
    use_kv_cache: bool = True
    use_amp: bool = True
    device: str = "auto"
