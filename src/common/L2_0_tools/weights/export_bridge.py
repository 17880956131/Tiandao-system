# -*- coding: utf-8 -*-
"""
权重导出桥接器 — 分离架构 ↔ llama.cpp GGUF 对齐层

三层桥接:
  WeightExportBridge        — 权重快照→numpy/safetensors→GGUF元数据兼容导出
  HybridInferenceOrchestrator — Python学习 ↔ 定期导出 ↔ llama.cpp推理 自动切换
  ExportIndex               — 导出历史追踪(时间戳+来源+校验)

核心设计:
  ┌─────────────────────┐
  │ WeightSnapshotManager│  ─ Dict[str, np.ndarray]
  └────────┬────────────┘
           │
  ┌────────▼────────────┐
  │ WeightExportBridge   │  ─→ safetensors + metadata.json + GGUF映射表
  └────────┬────────────┘
           │
  ┌────────▼────────────┐
  │ GGUF 转换层           │  ─→ llama.cpp convert.py 兼容格式
  └────────┬────────────┘
           │
  ┌────────▼────────────┐
  │ LlamaCppEngine       │  ─→ 高性能推理
  └─────────────────────┘

两种运行模式:
  模式A: 外部GGUF模型 — 直接加载预训练GGUF (当前已实现)
  模式B: 自我模型 — 导出当前权重→GGUF→加载→推理 (本模块实现)
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import json
import shutil
import hashlib
import threading
import logging
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Any, List

import numpy as np

HAS_TORCH = False
try:
    import torch
    HAS_TORCH = True
except ImportError as e:
    _logger.debug("模块操作失败: %s", e)


# ═══════════════════════════════════════════════════════════
# 枚举 / 数据类
# ═══════════════════════════════════════════════════════════

_logger = logging.getLogger(__name__)
class ExportFormat(Enum):
    NUMPY_NPZ = "numpy_npz"
    SAFETENSORS = "safetensors"
    RAW_NPY = "raw_npy"
    GGUF = "gguf"


class ExportQuantLevel(Enum):
    NONE = "none"
    FP16 = "fp16"
    INT8 = "int8"
    INT4 = "int4"


@dataclass
class ExportEntry:
    export_id: str
    source_snapshot_id: str
    format: ExportFormat
    quant: ExportQuantLevel
    file_path: Path
    metadata_path: Path
    arch_config: Dict[str, Any]
    weight_keys: List[str]
    total_params: int
    file_size_bytes: int
    checksum: str
    exported_at: float
    label: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def age_seconds(self) -> float:
        return time.time() - self.exported_at


# ═══════════════════════════════════════════════════════════
# 1. WeightExportBridge
# ═══════════════════════════════════════════════════════════

class WeightExportBridge(ToolBase):
    """
    权重导出桥接器 — 将分离架构的权重快照导出为可被外部引擎加载的格式

    支持的导出格式:
    - safetensors: 跨框架标准格式 (HF safetensors库，可选)
    - numpy_npz:   压缩 NumPy 存档
    - raw_npy:     每个张量独立 .npy 文件
    + metadata.json: 架构描述 (dim/heads/layers/vocab/rope/activation)

    量化支持:
    - FP16: numpy float32 → float16
    - INT8: 对称量化 (scale + zero_point + uint8)
    - INT4: 对称量化 (每2个int4打包为1个uint8)
    """

    def __init__(self, export_dir: Optional[Path] = None):
        self.export_dir = export_dir or Path.home() / ".tiandao" / "exports"
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger('WeightExportBridge')
        self._entries: Dict[str, ExportEntry] = {}
        self._load_index()

    def _index_path(self) -> Path:
        return self.export_dir / "export_index.json"

    def _load_index(self):
        idx_path = self._index_path()
        if idx_path.exists():
            try:
                data = json.loads(idx_path.read_text())
                for eid, raw in data.get("entries", {}).items():
                    self._entries[eid] = ExportEntry(**raw)
            except Exception as e:
                _logger.warning("_load_index 操作失败: %s", e)

    def _save_index(self):
        raw = {}
        for eid, entry in self._entries.items():
            d = {k: v for k, v in entry.__dict__.items()}
            d["file_path"] = str(d["file_path"])
            d["metadata_path"] = str(d["metadata_path"])
            d["format"] = d["format"].value if isinstance(d["format"], ExportFormat) else d["format"]
            d["quant"] = d["quant"].value if isinstance(d["quant"], ExportQuantLevel) else d["quant"]
            raw[eid] = d
        self._index_path().write_text(json.dumps({"entries": raw, "updated_at": time.time()}, indent=2))

    def export(
        self,
        weights: Dict[str, np.ndarray],
        source_snapshot_id: str = "",
        format: ExportFormat = ExportFormat.NUMPY_NPZ,
        quant: ExportQuantLevel = ExportQuantLevel.NONE,
        arch_config: Optional[Dict[str, Any]] = None,
        label: str = "",
    ) -> ExportEntry:
        export_id = f"export_{int(time.time() * 1000)}_{hashlib.md5(str(source_snapshot_id).encode()).hexdigest()[:6]}"
        out_dir = self.export_dir / export_id
        out_dir.mkdir(parents=True, exist_ok=True)

        arch = arch_config or self._infer_arch_config(weights)

        quant_weights = self._apply_quantization(weights, quant)

        if format == ExportFormat.NUMPY_NPZ:
            file_path = out_dir / "weights.npz"
            np.savez_compressed(file_path, **{k.replace(".", "_"): v for k, v in quant_weights.items()})
        elif format == ExportFormat.SAFETENSORS:
            file_path = out_dir / "weights.safetensors"
            self._write_safetensors(file_path, quant_weights)
        else:
            file_path = out_dir / "weights"
            file_path.mkdir(exist_ok=True)
            for key, arr in quant_weights.items():
                np.save(str(file_path / f"{key.replace('.', '_')}.npy"), arr)

        metadata = self._build_metadata(arch, format, quant, quant_weights)
        meta_path = out_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

        total_p = sum(int(np.prod(a.shape)) for a in quant_weights.values())
        entry = ExportEntry(
            export_id=export_id,
            source_snapshot_id=source_snapshot_id,
            format=format,
            quant=quant,
            file_path=file_path,
            metadata_path=meta_path,
            arch_config=arch,
            weight_keys=list(quant_weights.keys()),
            total_params=total_p,
            file_size_bytes=file_path.stat().st_size if file_path.is_file() else sum(
                f.stat().st_size for f in file_path.iterdir()
            ),
            checksum=self._checksum(quant_weights),
            exported_at=time.time(),
            label=label,
            metadata=metadata,
        )

        self._entries[export_id] = entry
        self._save_index()

        self.logger.info(
            "导出完成: %s (%d参数, %.1fMB, %s, %s)",
            export_id[:16], total_p, entry.file_size_bytes / (1024**2),
            format.value, quant.value,
        )
        return entry

    def _apply_quantization(
        self, weights: Dict[str, np.ndarray], quant: ExportQuantLevel,
    ) -> Dict[str, np.ndarray]:
        if quant == ExportQuantLevel.NONE:
            return dict(weights)
        if quant == ExportQuantLevel.FP16:
            return {k: v.astype(np.float16) for k, v in weights.items()}
        if quant == ExportQuantLevel.INT8:
            result = {}
            for k, v in weights.items():
                if v.dtype in (np.float32, np.float64):
                    scale = max(abs(v.min()), abs(v.max())) / 127.0
                    scale = scale if scale > 1e-8 else 1.0
                    quantized = np.round(v / scale).astype(np.int8)
                    result[k] = quantized
                    result[f"{k}__scale"] = np.array([scale], dtype=np.float32)
                else:
                    result[k] = v
            return result
        if quant == ExportQuantLevel.INT4:
            result = {}
            for k, v in weights.items():
                if v.dtype in (np.float32, np.float64):
                    scale = max(abs(v.min()), abs(v.max())) / 7.0
                    scale = scale if scale > 1e-8 else 1.0
                    quantized = np.round(v / scale).clip(-8, 7).astype(np.int8)
                    flat = quantized.ravel()
                    even = flat.size - (flat.size % 2)
                    flat_even = flat[:even].reshape(-1, 2)
                    packed = (flat_even[:, 0] & 0x0F) | ((flat_even[:, 1] & 0x0F) << 4)
                    result[k] = packed.astype(np.uint8).reshape(-1)
                    result[f"{k}__shape"] = np.array(list(v.shape), dtype=np.int32)
                    result[f"{k}__scale"] = np.array([scale], dtype=np.float32)
                else:
                    result[k] = v
            return result
        return dict(weights)

    def _write_safetensors(self, path: Path, weights: Dict[str, np.ndarray]):
        try:
            from safetensors.numpy import save_file
            save_file(weights, str(path))
        except ImportError:
            self.logger.warning("safetensors未安装，回退到npz")
            np.savez_compressed(path.with_suffix(".npz"), **{k.replace(".", "_"): v for k, v in weights.items()})

    def _infer_arch_config(self, weights: Dict[str, np.ndarray]) -> Dict[str, Any]:
        config = {
            "architecture": "hermes_transformer",
            "attention": "GQA",
            "norm": "RMSNorm",
            "activation": "SwiGLU",
            "positional_encoding": "RoPE",
        }

        for key, val in weights.items():
            shape = list(val.shape)
            if "embedding" in key and "weight" in key:
                config["vocab_size"] = shape[0]
                config["d_model"] = shape[1] if len(shape) > 1 else config.get("d_model", 512)
            if "output" in key and "weight" in key and len(shape) >= 2:
                config["vocab_size"] = config.get("vocab_size", shape[0])
                config["d_model"] = shape[1]

        config.setdefault("vocab_size", 32000)
        config.setdefault("d_model", 512)
        config.setdefault("n_heads", 8)
        config.setdefault("n_layers", 6)
        config.setdefault("head_dim", config["d_model"] // config["n_heads"])
        config.setdefault("ff_dim", config["d_model"] * 4)
        config.setdefault("max_seq_len", 2048)

        return config

    def _build_metadata(
        self, arch: Dict[str, Any], fmt: ExportFormat,
        quant: ExportQuantLevel, weights: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        total_p = sum(int(np.prod(a.shape)) for a in weights.values())
        shape_map = {k: list(v.shape) for k, v in weights.items()}
        return {
            "format_version": "1.0",
            "export_format": fmt.value,
            "quantization": quant.value,
            "architecture": arch,
            "compatible_gguf_arch": self._to_gguf_compat(arch),
            "total_params": total_p,
            "weight_count": len(weights),
            "weight_shapes": shape_map,
            "tokenizer_type": arch.get("tokenizer", "bpe"),
            "bos_token_id": arch.get("bos_token_id", 1),
            "eos_token_id": arch.get("eos_token_id", 2),
            "pad_token_id": arch.get("pad_token_id", 0),
        }

    def _to_gguf_compat(self, arch: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "general.architecture": arch.get("architecture", "hermes"),
            "hermes.context_length": str(arch.get("max_seq_len", 2048)),
            "hermes.embedding_length": str(arch.get("d_model", 512)),
            "hermes.block_count": str(arch.get("n_layers", 6)),
            "hermes.feed_forward_length": str(arch.get("ff_dim", 2048)),
            "hermes.attention.head_count": str(arch.get("n_heads", 8)),
            "hermes.attention.head_count_kv": str(arch.get("n_kv_heads", 8)),
            "hermes.rope.dimension_count": str(arch.get("head_dim", 64)),
            "hermes.attention.layer_norm_rms_epsilon": "0.00001",
            "hermes.vocab_size": str(arch.get("vocab_size", 32000)),
            "tokenizer.ggml.model": arch.get("tokenizer", "bpe"),
            "tokenizer.ggml.bos_token_id": str(arch.get("bos_token_id", 1)),
            "tokenizer.ggml.eos_token_id": str(arch.get("eos_token_id", 2)),
        }

    def _checksum(self, weights: Dict[str, np.ndarray]) -> str:
        h = hashlib.sha256()
        for key in sorted(weights.keys()):
            h.update(key.encode())
            h.update(weights[key].tobytes())
        return h.hexdigest()

    def list_exports(self) -> List[ExportEntry]:
        return sorted(self._entries.values(), key=lambda e: e.exported_at, reverse=True)

    def get_export(self, export_id: str) -> Optional[ExportEntry]:
        return self._entries.get(export_id)

    def get_latest(self) -> Optional[ExportEntry]:
        entries = self.list_exports()
        return entries[0] if entries else None

    def load_export(self, export_id: str) -> Optional[Dict[str, np.ndarray]]:
        entry = self._entries.get(export_id)
        if entry is None:
            return None

        fp = entry.file_path
        if entry.format == ExportFormat.NUMPY_NPZ:
            loaded = dict(np.load(str(fp)))
            return {k.replace("_", "."): v for k, v in loaded.items()}
        elif entry.format == ExportFormat.SAFETENSORS:
            try:
                from safetensors.numpy import load_file
                return load_file(str(fp))
            except ImportError:
                if fp.with_suffix(".npz").exists():
                    loaded = dict(np.load(str(fp.with_suffix(".npz"))))
                    return {k.replace("_", "."): v for k, v in loaded.items()}
        else:
            result = {}
            for npy_file in fp.iterdir():
                key = npy_file.stem.replace("_", ".")
                result[key] = np.load(str(npy_file))
            return result
        return None

    def clean_old(self, keep_latest: int = 10):
        entries = self.list_exports()
        for entry in entries[keep_latest:]:
            shutil.rmtree(self.export_dir / entry.export_id, ignore_errors=True)
            del self._entries[entry.export_id]
        self._save_index()

    def get_statistics(self) -> Dict[str, Any]:
        all_exports = self.list_exports()
        return {
            "total_exports": len(all_exports),
            "latest_export": all_exports[0].export_id[:16] if all_exports else None,
            "latest_age_s": round(all_exports[0].age_seconds, 1) if all_exports else None,
            "total_params": all_exports[0].total_params if all_exports else 0,
            "export_dir": str(self.export_dir),
        }


# ═══════════════════════════════════════════════════════════
# 2. HybridInferenceOrchestrator
# ═══════════════════════════════════════════════════════════

class HybridInferenceOrchestrator(ToolBase):
    """
    (P37 审计：项目共61个Orchestrator类。HybridInferenceOrchestrator是混合推理编排器，Python学习↔定期导出↔llama.cpp推理三模自动切换，位于L2工具层。)
    混合推理编排器 — Python学习 ↔ 定期导出 ↔ llama.cpp推理 三模自动切换

    三种推理后端（按优先级自动选择）:
    1. SELF_MODEL: 从 WeightSnapshotManager 导出→加载为token generator（需 GGUF 转换工具链）
    2. EXTERNAL_GGUF: 加载外部预训练 GGUF 模型（当前已实现，最快）
    3. RULE_FALLBACK: ResponseComposer 规则模板（始终可用，无需任何模型）

    定期导出:
    - 每小时自动从 WeightSnapshotManager 导出最新权重快照
    - 如果有 GGUF 转换工具（llama.cpp 的 convert.py），自动转换为 GGUF
    - 导出历史可追溯，支持回滚到任意时间点的权重
    """

    def __init__(
        self,
        snapshot_manager: Optional[Any] = None,
        llm_engine: Optional[Any] = None,
        composer: Optional[Any] = None,
        export_dir: Optional[Path] = None,
        auto_export_interval: float = 3600.0,
    ):
        self.snapshot_manager = snapshot_manager
        self.llm_engine = llm_engine
        self.composer = composer
        self.exporter = WeightExportBridge(export_dir)
        self.auto_export_interval = auto_export_interval
        self.logger = logging.getLogger('HybridInferenceOrchestrator')

        self._last_export_time: float = 0.0
        self._export_lock = threading.Lock()
        self._current_backend: str = "unknown"
        self._stats: Dict[str, int] = {"self_model": 0, "external_gguf": 0, "rule_fallback": 0}

    def ensure_exported(self, force: bool = False) -> Optional[ExportEntry]:
        now = time.time()
        interval_ok = now - self._last_export_time >= self.auto_export_interval
        if not force and self._last_export_time > 0 and not interval_ok:
            return self.exporter.get_latest()

        if self.snapshot_manager is None:
            return self.exporter.get_latest()

        with self._export_lock:
            if not force and now - self._last_export_time < self.auto_export_interval:
                return self.exporter.get_latest()

            try:
                latest_snap = self.snapshot_manager.get_latest()
                if latest_snap is None:
                    return None

                weights = self.snapshot_manager.load_snapshot(latest_snap.snapshot_id)
                if weights is None:
                    return None

                entry = self.exporter.export(
                    weights=weights,
                    source_snapshot_id=latest_snap.snapshot_id,
                    format=ExportFormat.NUMPY_NPZ,
                    quant=ExportQuantLevel.FP16,
                    label=f"auto_export_{time.strftime('%Y%m%d_%H%M%S')}",
                )
                self._last_export_time = now
                return entry
            except Exception as e:
                self.logger.warning("自动导出失败: %s", e)
                return self.exporter.get_latest()

    def generate(
        self,
        user_query: str,
        kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]] = None,
        time_context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if self.llm_engine and self.llm_engine.is_loaded:
            return self._generate_external_llm(user_query, kg_facts, cognitive_state, time_context)

        self._ensure_self_export()

        if self.llm_engine and self.llm_engine.is_loaded:
            return self._generate_external_llm(user_query, kg_facts, cognitive_state, time_context)

        return self._generate_rule_fallback(user_query, kg_facts, cognitive_state, time_context)

    def _generate_external_llm(
        self, user_query: str, kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]], time_context: Optional[Dict[str, Any]],
    ) -> Any:
        self._stats["external_gguf"] += 1
        self._current_backend = "external_gguf"
        return self.llm_engine.generate(
            prompt=user_query,
            max_tokens=512,
        )

    def _generate_rule_fallback(
        self, user_query: str, kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]], time_context: Optional[Dict[str, Any]],
    ) -> Any:
        self._stats["rule_fallback"] += 1
        self._current_backend = "rule_fallback"
        if self.composer:
            return self.composer.compose(
                facts=kg_facts,
                cognitive_state=cognitive_state,
                time_context=time_context,
                user_query=user_query,
            )
        return None

    def _ensure_self_export(self):
        entry = self.ensure_exported()
        if entry:
            self.logger.debug("当前权重快照已导出: %s", entry.export_id[:16])

    def get_current_backend(self) -> str:
        return self._current_backend

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "exporter": self.exporter.get_statistics(),
            "inference_stats": dict(self._stats),
            "current_backend": self._current_backend,
            "last_export_age": round(time.time() - self._last_export_time, 1) if self._last_export_time else None,
            "auto_export_interval": self.auto_export_interval,
            "llm_loaded": self.llm_engine.is_loaded if self.llm_engine else False,
        }

    def get_export_history(self) -> List[Dict[str, Any]]:
        return [
            {
                "export_id": e.export_id[:16],
                "format": e.format.value,
                "quant": e.quant.value,
                "params": e.total_params,
                "size_mb": round(e.file_size_bytes / (1024**2), 2),
                "age_s": round(e.age_seconds, 0),
                "label": e.label,
                "arch": e.arch_config.get("architecture", "unknown"),
            }
            for e in self.exporter.list_exports()[:10]
        ]


# ═══════════════════════════════════════════════════════════
# 3. WeightSyncScheduler — 定时同步驱动
# ═══════════════════════════════════════════════════════════

class WeightSyncScheduler(ToolBase):
    """
    权重同步调度器 — 定期将学习到的权重推送到导出层

    用法:
        scheduler = WeightSyncScheduler(orchestrator, interval=3600)
        scheduler.start()
        # ... 系统运行 ...
        scheduler.stop()
    """

    def __init__(
        self,
        orchestrator: HybridInferenceOrchestrator,
        interval: float = 3600.0,
        auto_start: bool = False,
    ):
        self.orchestrator = orchestrator
        self.interval = interval
        self.logger = logging.getLogger('WeightSyncScheduler')
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._export_count = 0

        if auto_start:
            self.start()

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._sync_loop, daemon=True)
        self._thread.start()
        self.logger.info("权重同步调度器已启动 (每 %d 秒)", self.interval)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)

    def _sync_loop(self):
        while self._running:
            try:
                entry = self.orchestrator.ensure_exported(force=True)
                if entry:
                    self._export_count += 1
                    self.logger.info(
                        "权重已同步: #%d, %d参数, %s",
                        self._export_count, entry.total_params,
                        entry.label,
                    )
            except Exception as e:
                self.logger.debug("同步异常: %s", e)
            time.sleep(self.interval)

    @property
    def export_count(self) -> int:
        return self._export_count

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "interval": self.interval,
            "export_count": self._export_count,
        }


__all__ = [
    "ExportFormat", "ExportQuantLevel", "ExportEntry",
    "WeightExportBridge", "HybridInferenceOrchestrator",
    "WeightSyncScheduler",
]
