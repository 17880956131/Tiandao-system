# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.moss.resource_types import (
    Stage, ModuleHandle, BackendType, MossBackendConfig,
)
r"""MOSS-TTS 分阶段资源管理 + 多后端配置路由

下沉到 L4_0_engines/research/moss/ 以消除 L4→L5 反向依赖。
原位置: L5_0_core/moss/resource.py
"""

import logging
import threading
from typing import Any, Callable, Dict, List, Optional
_logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception as e:  # pragma: no cover — L8
    _logger.warning("resource 执行失败: %s", e)
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default

_l = logging.getLogger(__name__)


class StagedResourceManager(BaseModule):

    def __init__(self, max_memory_mb: float = 8192):
        self._max_mem = max_memory_mb
        self._modules: Dict[str, ModuleHandle] = {}
        self._loaded_mem = 0.0
        self._current_stage: Optional[Stage] = None
        self._lock = threading.Lock()
        self._load_count = 0
        self._unload_count = 0

    def register(self, name: str, stage: Stage,
                 load_fn: Callable, unload_fn: Callable = None,
                 memory_mb: float = 0.0, priority: int = 0):
        self._modules[name] = ModuleHandle(
            name=name, stage=stage,
            load_fn=load_fn, unload_fn=unload_fn,
            memory_mb=memory_mb, priority=priority,
        )

    def load_stage(self, stage: Stage) -> List[str]:
        with self._lock:
            if self._current_stage and self._current_stage != stage:
                self._unload_current()

            loaded = []
            stage_modules = sorted(
                [m for m in self._modules.values()
                 if m.stage == stage and not m.loaded],
                key=lambda m: m.priority,
            )

            for module in stage_modules:
                if self._loaded_mem + module.memory_mb > self._max_mem:
                    self._evict_low_priority()

                try:
                    module.load_fn()
                    module.loaded = True
                    self._loaded_mem += module.memory_mb
                    self._load_count += 1
                    loaded.append(module.name)
                except Exception as e:
                    _l.debug("TAG-MP-2: %s", e)

            self._current_stage = stage
            return loaded

    def _unload_current(self):
        for module in self._modules.values():
            if module.loaded and module.stage == self._current_stage:
                try:
                    if module.unload_fn:
                        module.unload_fn()
                    module.loaded = False
                    self._loaded_mem -= module.memory_mb
                    self._unload_count += 1
                except Exception as e:
                    _l.debug("TAG-MP-3: %s", e)

    def _evict_low_priority(self):
        loaded = [m for m in self._modules.values() if m.loaded]
        loaded.sort(key=lambda m: m.priority)
        for m in loaded[:3]:
            try:
                if m.unload_fn:
                    m.unload_fn()
                m.loaded = False
                self._loaded_mem -= m.memory_mb
                self._unload_count += 1
            except Exception as e:
                _l.debug("TAG-MP-4: %s", e)

    def unload_all(self):
        for module in self._modules.values():
            if module.loaded:
                try:
                    if module.unload_fn:
                        module.unload_fn()
                    module.loaded = False
                except Exception as e:
                    _l.debug("TAG-MP-5: %s", e)
        self._loaded_mem = 0.0
        self._current_stage = None

    @property
    def peak_memory(self) -> float:
        return self._loaded_mem

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "max_memory_mb": self._max_mem,
            "loaded_mb": round(self._loaded_mem, 1),
            "peak_ratio": self._loaded_mem / max(1, self._max_mem),
            "current_stage": self._current_stage.value if self._current_stage else "none",
            "loads": self._load_count,
            "unloads": self._unload_count,
            "modules": {m.name: m.loaded for m in self._modules.values()},
        }


class MultiBackendRouter(BaseModule):

    PRESETS = {
        "default": MossBackendConfig(
            audio_backend="onnx", heads_backend="auto",
            flash_attn="auto", n_gpu_layers=-1,
        ),
        "high_throughput": MossBackendConfig(
            audio_backend="trt", heads_backend="torch",
            flash_attn="enabled", n_gpu_layers=-1,
            text_temperature=0.6,
        ),
        "low_memory": MossBackendConfig(
            audio_backend="onnx", heads_backend="numpy",
            flash_attn="auto", n_gpu_layers=20,
            low_memory=True,
            max_context=8192, batch_size=256,
        ),
        "cpu_only": MossBackendConfig(
            audio_backend="onnx", heads_backend="numpy",
            flash_attn="disabled", n_gpu_layers=0,
            n_threads=4, max_context=4096,
        ),
    }

    def __init__(self, preset: str = "default"):
        self._config = self.PRESETS.get(preset, self.PRESETS["default"])
        self._active_backends: Dict[str, str] = {}
        self._device = resolve_device_default(None, "inference.moss")

    def auto_detect(self, available_memory_gb: float = 16,
                    has_gpu: bool = True,
                    has_trt: bool = False) -> str:
        if not has_gpu or available_memory_gb < 1:
            return "cpu_only"
        elif has_trt and available_memory_gb >= 24:
            return "high_throughput"
        elif available_memory_gb < 8:
            return "low_memory"
        return "default"

    def get_backend(self, component: str) -> str:
        if component == "audio":
            return self._config.audio_backend
        elif component == "heads":
            return self._config.heads_backend
        return "auto"

    def estimate_memory(self, model_size_gb: float) -> Dict[str, float]:
        kv_cache_nice = model_size_gb * 0.3
        runtime_overhead = 1.5

        if self._config.low_memory:
            peak = max(model_size_gb, model_size_gb * 0.6 + kv_cache_nice, 1.0)
        else:
            peak = model_size_gb + kv_cache_nice + runtime_overhead

        return {
            "model_gb": round(model_size_gb, 1),
            "kv_cache_gb": round(kv_cache_nice, 1),
            "runtime_gb": round(runtime_overhead, 1),
            "peak_estimated_gb": round(peak, 1),
            "low_memory_enabled": self._config.low_memory,
        }

    @property
    def config(self) -> MossBackendConfig:
        return self._config

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "preset": self._config.low_memory and "low_memory" or "default",
            "audio_backend": self._config.audio_backend,
            "heads_backend": self._config.heads_backend,
            "flash_attn": self._config.flash_attn,
            "n_gpu_layers": self._config.n_gpu_layers,
            "low_memory": self._config.low_memory,
        }


__all__ = [
    "Stage", "ModuleHandle", "StagedResourceManager",
    "BackendType", "MossBackendConfig", "MultiBackendRouter",
]
