# -*- coding: utf-8 -*-
"""MOSS 资源管理类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional


class Stage(str, Enum):
    ENCODER = "encoder"
    BACKBONE = "backbone"
    HEADS = "heads"
    DECODER = "decoder"
    ANTI_CHEAT = 'ANTI_CHEAT'
    CORRECTNESS = 'CORRECTNESS'
    IMPORT = 'IMPORT'
    PERFORMANCE = 'PERFORMANCE'


@dataclass
class ModuleHandle:
    name: str
    stage: Stage
    load_fn: Callable
    unload_fn: Optional[Callable] = None
    loaded: bool = False
    memory_mb: float = 0.0
    priority: int = 0


class BackendType(str, Enum):
    TORCH = "torch"
    ONNX = "onnx"
    NUMPY = "numpy"
    TRT = "tensorrt"
    AUTO = "auto"


@dataclass
class MossBackendConfig:
    backbone_path: str = ""
    embedding_dir: str = ""
    head_dir: str = ""
    tokenizer_dir: str = ""
    audio_backend: str = "onnx"
    heads_backend: str = "auto"
    max_context: int = 32768
    batch_size: int = 512
    n_threads: int = 8
    n_gpu_layers: int = -1
    flash_attn: str = "auto"
    kv_cache_dtype: str = "f16"
    text_temperature: float = 0.8
    audio_temperature: float = 0.6
    top_p: float = 0.9
    top_k: int = 50
    low_memory: bool = False
    profiling: bool = False


__all__ = ["Stage", "ModuleHandle", "BackendType", "MossBackendConfig"]
