# -*- coding: utf-8 -*-
"""WholeBrainCheckpoint — 全脑统一检查点管理器 (L2 工具层)

职责:
  1. 单一检查点文件保存/加载全脑状态
  2. Hash 校验 + 版本管理
  3. 向下兼容: 自动识别 .pth / .safetensors / .pt

保存内容:
  - model state_dict (主模型权重)
  - extension_modules state_dict (所有扩展模块)
  - optimizer state_dict (训练状态)
  - scheduler state_dict (学习率调度器)
  - weight_meta.json (元数据: step/loss/hash/phase/timestamp)

金字塔定位:
  L2_0_tools/modeling/weights/whole_brain_checkpoint.py  ← 本文件
  用途: 工具层, 被 L4 引擎层和 L5 服务层调用
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase

logger = logging.getLogger("WholeBrainCheckpoint")

# ── 文件命名规范 ──
CHECKPOINT_PREFIX = "whole_brain"
CHECKPOINT_SUFFIX = ".wbc"        # WholeBrainCheckpoint 格式
META_SUFFIX = "_meta.json"
OPTIM_SUFFIX = "_optim.pt"

# ── safetensors 可用性 ──
_SAFETENSORS_AVAILABLE = False
try:
    import safetensors.torch
    _SAFETENSORS_AVAILABLE = True
except ImportError as e:
    logger.debug("模块操作失败: %s", e)


def _sha256_file(path: str) -> str:
    """计算文件 SHA256"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _estimate_deserialization_factor(ckpt_path: str) -> float:
    """估算反序列化内存膨胀因子。

    safetensors 通常 1.0-1.3x（原地加载），torch pickle 通常 2-4x（Python 对象开销）。
    权重文件越大，膨胀因子越大（大型张量反序列化开销更高）。
    """
    file_size_mb = os.path.getsize(ckpt_path) / 1_048_576
    base = 3.0 if ckpt_path.endswith(".wbc") and not _SAFETENSORS_AVAILABLE else 2.0
    if file_size_mb > 1000:
        base += 1.0
    elif file_size_mb > 500:
        base += 0.5
    return base


def _get_available_memory_mb() -> float:
    """获取系统可用内存（MB）。

    [P515 修复] Windows 优先 ctypes（GlobalMemoryStatusEx——psutil 在 Job
    Object 下可触发静默退出，P490 实证）；非 Windows 用 psutil。
    """
    if os.name == "nt":
        try:
            from common.L3_0_base.os_abstraction import win32_ctypes as _w32
            _st = _w32.mem_status()
            if _st:
                return _st[1] / 1_048_576
        except Exception as e:
            logger.warning("_get_available_memory_mb 操作失败: %s", e)
    try:
        import psutil
        return psutil.virtual_memory().available / 1_048_576
    except ImportError as e:
        logger.debug("_get_available_memory_mb 操作失败: %s", e)
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 1_048_576
    except Exception:
        return 4096.0  # 兜底: 假设 4GB 可用


class WholeBrainCheckpoint(ToolBase):
    """全脑统一检查点管理器

    生成文件:
      data/checkpoints/whole_brain_v{ver}_{step}.wbc     — 所有权重 (safetensors 或 torch)
      data/checkpoints/whole_brain_v{ver}_{step}_meta.json — 元数据
      data/checkpoints/whole_brain_v{ver}_{step}_optim.pt  — 优化器状态

    用法:
      ckpt = WholeBrainCheckpoint(checkpoint_dir= path_canon.canonicalize("data/checkpoints"))

      # 保存
      ckpt.save(step=1000, loss=0.35, model=model, extensions=ext_modules,
                optimizer=optimizer, scheduler=scheduler, phase="core_language")

      # 加载
      state = ckpt.load_latest()
      # state = {"model_sd": ..., "extensions": {...}, "optimizer_sd": ..., ...}

      # 列出历史
      versions = ckpt.list_checkpoints()
    """

    def __init__(self, checkpoint_dir: str = path_canon.canonicalize("data/checkpoints"),
                 max_checkpoints: int = 3, version: int = 3,
                 save_optimizer: bool = False):
        """初始化检查点管理器

        Args:
            checkpoint_dir: 检查点目录
            max_checkpoints: 最大保留数量（默认 3，防止磁盘膨胀）
            version: 检查点格式版本（v3=精简格式，不含优化器）
            save_optimizer: 是否保存优化器状态（默认 False，
                           优化器状态约占检查点 99.7% 体积）
        """
        self._dir = checkpoint_dir
        self._max = max_checkpoints
        self._version = version
        self._save_optimizer = save_optimizer
        self._last_meta: Optional[Dict] = None
        os.makedirs(self._dir, exist_ok=True)

    # ── 保存 ──

    def save(self, step: int, loss: float,
             model: Any, extensions: Optional[Dict[str, Any]] = None,
             optimizer: Any = None, scheduler: Any = None,
             phase: str = "unknown", extra_meta: Optional[Dict] = None) -> str:
        """保存全脑检查点

        Args:
            step: 训练步数
            loss: 当前损失值
            model: 主模型 (nn.Module)
            extensions: 扩展模块字典 {name: nn.Module}
            optimizer: 优化器
            scheduler: 学习率调度器
            phase: 训练阶段
            extra_meta: 额外元数据

        Returns:
            检查点文件路径
        """
        import torch

        v = self._version
        basename = f"{CHECKPOINT_PREFIX}_v{v}_{step:06d}"
        ckpt_path = os.path.join(self._dir, basename + CHECKPOINT_SUFFIX)

        # ── 1) 收集所有权重 ──
        all_state = {}
        # 主模型: 扁平化
        model_sd = model.state_dict()
        ext_state = {}
        if extensions:
            for name, ext in extensions.items():
                if hasattr(ext, 'state_dict'):
                    try:
                        sd = ext.state_dict()
                        ext_state[name] = sd
                    except Exception as e:
                        # P543-包4b: 原 debug 级裸吞 —— 扩展模块权重从 checkpoint 丢失，
                        # 重启后该扩展回到初始权重。升级为 WARNING 并记录异常。
                        logger.warning(
                            "[P543] 扩展模块 state_dict 失败，该模块权重将不落盘: name=%s err=%s",
                            name, str(e)[:120],
                        )

        # 扁平化所有权重为单一字典
        for k, v in model_sd.items():
            all_state[f"model.{k}"] = v
        for ext_name, ext_sd in ext_state.items():
            for k, v in ext_sd.items():
                all_state[f"ext.{ext_name}.{k}"] = v

        # ── 2) 写入权重文件 ──
        if _SAFETENSORS_AVAILABLE:
            safetensors.torch.save_file(all_state, ckpt_path)
            logger.info("权重已保存 (safetensors): %s", ckpt_path)
        else:
            # 降级: torch.save (兼容)
            torch.save(all_state, ckpt_path, _use_new_zipfile_serialization=True)
            logger.info("权重已保存 (torch): %s", ckpt_path)

        # ── 3) 优化器/调度器（仅当 _save_optimizer=True 时保存）──
        optim_path = os.path.join(self._dir, basename + OPTIM_SUFFIX)
        optim_state = {}
        if self._save_optimizer and optimizer is not None:
            optim_state["optimizer"] = optimizer.state_dict()
        if self._save_optimizer and scheduler is not None:
            optim_state["scheduler"] = scheduler.state_dict()
        if optim_state:
            torch.save(optim_state, optim_path)

        # ── 4) 元数据 ──
        hash_val = _sha256_file(ckpt_path)
        meta = {
            "version": 1,
            "step": int(step),
            "loss": float(loss),
            "phase": str(phase),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sha256": hash_val,
            "model_keys": int(len(model_sd)),
            "extension_modules": [str(k) for k in ext_state.keys()],
            "format": "safetensors" if _SAFETENSORS_AVAILABLE else "torch",
            "optimizer_saved": bool(optim_state),
        }
        if extra_meta:
            for k, v in extra_meta.items():
                if isinstance(v, (str, int, float, bool, list, dict, type(None))):
                    meta[str(k)] = v
        meta_path = os.path.join(self._dir, basename + META_SUFFIX)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        self._last_meta = meta
        self._cleanup()
        logger.info("检查点保存完成: step=%d loss=%.4f phase=%s hash=%s",
                     step, loss, phase, hash_val[:12])

        return ckpt_path

    # ── 加载 ──

    def load(self, step: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """加载指定步数的检查点

        Returns:
            {"model_sd": OrderedDict, "extensions": {"name": OrderedDict},
             "optimizer_sd": dict, "scheduler_sd": dict, "meta": dict}
            或 None (检查点不存在)
        """
        import torch

        meta_list = self._list_metas()
        if not meta_list:
            logger.warning("无可用检查点")
            return None

        if step is None:
            # 加载最新的
            entry = meta_list[-1]
        else:
            entry = None
            for e in meta_list:
                if e["meta"]["step"] == step:
                    entry = e
                    break
            if entry is None:
                logger.warning("检查点不存在: step=%d", step)
                return None

        meta = entry["meta"]
        basename = entry["basename"]
        ckpt_path = os.path.join(self._dir, basename + CHECKPOINT_SUFFIX)

        # ── Hash 校验 ──
        if os.path.exists(ckpt_path):
            actual_hash = _sha256_file(ckpt_path)
            expected_hash = meta.get("sha256", "")
            if expected_hash and actual_hash != expected_hash:
                logger.error("检查点 hash 不匹配! 期望=%s, 实际=%s",
                             expected_hash[:12], actual_hash[:12])
                return None

        # ── 加载前内存安全检查 ──
        file_size_bytes = os.path.getsize(ckpt_path)
        file_size_mb = file_size_bytes / 1_048_576
        est_mem_mb = file_size_mb * _estimate_deserialization_factor(ckpt_path)
        avail_mb = _get_available_memory_mb()
        logger.info("检查点加载前检查: 文件=%.1fMB, 预估内存=%.1fMB, 可用内存=%.1fMB",
                     file_size_mb, est_mem_mb, avail_mb)

        if est_mem_mb > avail_mb * 0.7:
            logger.error(
                "内存不足: 预估需要 %.1fMB > 可用 %.1fMB × 70%%=%.1fMB, "
                "拒绝全量加载以避免 OOM。请启用分片加载或释放内存后重试。",
                est_mem_mb, avail_mb, avail_mb * 0.7
            )
            return None

        # ── 加载权重 ──
        try:
            if _SAFETENSORS_AVAILABLE and meta.get("format") == "safetensors":
                all_state = safetensors.torch.load_file(ckpt_path)
            else:
                all_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except MemoryError:
            logger.critical("检查点加载 OOM: 文件 %.1fMB 超出可用内存", file_size_mb)
            import gc; gc.collect()
            return None
        except Exception as e:
            logger.error("检查点加载失败: %s", e)
            return None

        # ── 分离主模型和扩展模块 ──
        model_sd = OrderedDict()
        extensions_sd: Dict[str, Any] = {}

        import torch
        for key in list(all_state.keys()):
            if key.startswith("model."):
                model_sd[key[6:]] = all_state.pop(key)  # 去掉 "model." 前缀
            elif key.startswith("ext."):
                # "ext.vision.weight" → extensions_sd["vision"]["weight"]
                parts = key.split(".", 2)  # ["ext", "module_name", "param_name"]
                if len(parts) >= 3:
                    ext_name = parts[1]
                    param_name = parts[2]
                    if ext_name not in extensions_sd:
                        extensions_sd[ext_name] = OrderedDict()
                    extensions_sd[ext_name][param_name] = all_state.pop(key)

        # ── 加载优化器 ──
        optim_sd = {}
        scheduler_sd = {}
        optim_path = os.path.join(self._dir, basename + OPTIM_SUFFIX)
        if os.path.exists(optim_path):
            try:
                optim_state = torch.load(optim_path, map_location="cpu", weights_only=True)
                optim_sd = optim_state.get("optimizer", {})
                scheduler_sd = optim_state.get("scheduler", {})
            except Exception as e:
                logger.warning("load 操作失败: %s", e)

        logger.info("检查点已加载: step=%d loss=%.4f phase=%s",
                     meta["step"], meta["loss"], meta.get("phase", "?"))

        return {
            "model_sd": model_sd,
            "extensions": extensions_sd,
            "optimizer_sd": optim_sd,
            "scheduler_sd": scheduler_sd,
            "meta": meta,
        }

    def load_latest(self) -> Optional[Dict[str, Any]]:
        """加载最新检查点"""
        return self.load(step=None)

    # ── 恢复模型 ──

    def restore_model(self, model, step: Optional[int] = None,
                       extensions: Optional[Dict[str, Any]] = None,
                       optimizer: Any = None, scheduler: Any = None,
                       strict: bool = False) -> bool:
        """加载检查点并恢复到模型

        Returns:
            True 如果恢复成功
        """
        state = self.load(step=step)
        if state is None:
            return False

        # 恢复主模型
        model_sd = state["model_sd"]
        missing, unexpected = model.load_state_dict(model_sd, strict=strict)
        if missing:
            logger.debug("缺失参数键: %d 个", len(missing))
        if unexpected:
            logger.debug("多余参数键: %d 个", len(unexpected))

        # 恢复扩展模块
        if extensions:
            for name, sd in state["extensions"].items():
                ext = extensions.get(name)
                if ext is not None:
                    try:
                        ext.load_state_dict(sd, strict=False)
                    except Exception as e:
                        logger.debug("扩展模块 %s 恢复失败: %s", name, e)

        # 恢复优化器
        if optimizer is not None and state["optimizer_sd"]:
            try:
                optimizer.load_state_dict(state["optimizer_sd"])
            except Exception as e:
                logger.debug("优化器恢复失败: %s", e)

        # 恢复调度器
        if scheduler is not None and state["scheduler_sd"]:
            try:
                scheduler.load_state_dict(state["scheduler_sd"])
            except Exception as e:
                logger.debug("调度器恢复失败: %s", e)

        logger.info("模型已恢复: step=%d", state["meta"]["step"])
        return True

    # ── 列表/清理 ──

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """列出所有可用检查点"""
        return [e["meta"] for e in self._list_metas()]

    def _list_metas(self) -> List[Dict[str, Any]]:
        """扫描目录获取所有检查点元数据"""
        results = []
        if not os.path.isdir(self._dir):
            return results
        for fname in sorted(os.listdir(self._dir)):
            if fname.endswith(META_SUFFIX) and fname.startswith(CHECKPOINT_PREFIX):
                path = os.path.join(self._dir, fname)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    basename = fname[:-len(META_SUFFIX)]
                    ckpt_path = os.path.join(self._dir, basename + CHECKPOINT_SUFFIX)
                    results.append({
                        "basename": basename,
                        "meta": meta,
                        "exists": os.path.exists(ckpt_path),
                        "size_mb": round(
                            os.path.getsize(ckpt_path) / 1_048_576, 1
                        ) if os.path.exists(ckpt_path) else 0,
                    })
                except Exception as e:
                    logger.warning("_list_metas 操作失败: %s", e)
        return results

    def _cleanup(self):
        """清理旧检查点"""
        entries = self._list_metas()
        if len(entries) <= self._max:
            return
        for entry in entries[:-self._max]:
            basename = entry["basename"]
            for suffix in [CHECKPOINT_SUFFIX, META_SUFFIX, OPTIM_SUFFIX]:
                path = os.path.join(self._dir, basename + suffix)
                if os.path.exists(path):
                    os.remove(path)
                    logger.debug("已清理: %s", os.path.basename(path))

    @property
    def latest_meta(self) -> Optional[Dict]:
        return self._last_meta

    @property
    def checkpoint_count(self) -> int:
        return len(self._list_metas())

    @property
    def safetensors_available(self) -> bool:
        return _SAFETENSORS_AVAILABLE

