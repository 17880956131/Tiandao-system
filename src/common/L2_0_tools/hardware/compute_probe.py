# -*- coding: utf-8 -*-
"""算力探测层 — 自适应硬件算力接入机制（XPU 试点 2026-08-15）

职责（单一）：
  - 探测本机可用计算设备（xpu → cuda → mps → cpu 降级链）
  - 输出结构化激活报告（L13：设备名/显存/计算单元/降级原因）
  - 不驱动任何东西、不迁移任何模型（只回答"用什么设备"）

设计原则（项目硬约束）：
  - 硬件检测 ≠ 可用性：探测失败 → 记录原因 → 降级下一档，不 crash（L8）
  - 配置驱动：可传入显式偏好（auto/xpu/cuda/mps/cpu），显式偏好不可用时
    自动降级并记录原因（优雅降级，不硬失败）
  - 复用不重造：torch 原生能力（torch.xpu / cuda / mps），不引第三方

用法：
    from common.L2_0_tools.hardware.compute_probe import detect_compute
    info = detect_compute()          # 默认 auto
    info = detect_compute("xpu")     # 显式偏好 xpu，不可用则降级 cpu 并记录原因
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional

_logger = logging.getLogger("ComputeProbe")

# auto 自适应降级链（训练默认，首优 XPU——训练不建议抢先选 NPU）
_DEVICE_ORDER = ("xpu", "cuda", "mps", "cpu")
# 全部可识别设备（含显式 npu 偏好；感知 offload 等轻量推理专用，不进入 auto 链）
_KNOWN_DEVICES = ("npu", "xpu", "cuda", "mps", "cpu")


def _probe_xpu() -> Dict:
    """探测 Intel XPU（Arc 独显 / 核显，原生 PyTorch XPU 后端）。"""
    if os.environ.get("TIANDAO_NO_GPU") == "1":
        return {"available": False, "error": "TIANDAO_NO_GPU=1 已禁用 GPU（沙箱受限强制 CPU）"}
    try:
        import torch
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"torch import: {e}"}
    try:
        if not hasattr(torch, "xpu"):
            return {"available": False, "error": "torch 无 xpu 后端（需 xpu 版 wheel）"}
        if not torch.xpu.is_available():
            return {"available": False, "error": "torch.xpu.is_available()=False"}
        if torch.xpu.device_count() < 1:
            return {"available": False, "error": "xpu 设备数为 0"}
        props = torch.xpu.get_device_properties(0)
        return {
            "available": True,
            "device": "xpu",
            "name": str(getattr(props, "name", "unknown")),
            "total_memory_mb": round(int(getattr(props, "total_memory", 0)) / 1024 / 1024),
            "eu_count": int(getattr(props, "gpu_eu_count", 0)),
            "error": None,
        }
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"xpu 探测异常: {e}"}


def _probe_cuda() -> Dict:
    """探测 NVIDIA CUDA。"""
    if os.environ.get("TIANDAO_NO_GPU") == "1":
        return {"available": False, "error": "TIANDAO_NO_GPU=1 已禁用 GPU（沙箱受限强制 CPU）"}
    try:
        import torch
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"torch import: {e}"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "error": "cuda 不可用"}
        count = torch.cuda.device_count()
        if count < 1:
            return {"available": False, "error": "cuda 设备数为 0"}
        return {
            "available": True,
            "device": "cuda",
            "name": torch.cuda.get_device_name(0),
            "total_memory_mb": round(int(torch.cuda.get_device_properties(0).total_memory) / 1024 / 1024),
            "eu_count": count,
            "error": None,
        }
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"cuda 探测异常: {e}"}


def _probe_mps() -> Dict:
    """探测 Apple MPS。"""
    try:
        import torch
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"torch import: {e}"}
    try:
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            return {"available": False, "error": "mps 不可用"}
        return {"available": True, "device": "mps", "name": "Apple MPS",
                "total_memory_mb": 0, "eu_count": 0, "error": None}
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"mps 探测异常: {e}"}


def _probe_cpu() -> Dict:
    """探测 CPU（始终可用，兜底设备）。"""
    try:
        import os
        import multiprocessing
        cores = multiprocessing.cpu_count()
    except Exception:  # noqa: BLE001
        cores = 0
    return {"available": True, "device": "cpu", "name": "CPU",
            "total_memory_mb": 0, "eu_count": cores, "error": None}


def _probe_npu() -> Dict:
    """探测 NPU（Intel AI Boost via OpenVINO）。

    NPU 只承担感知转译/特征编码等轻量推理 offload，不进入 auto 训练默认链
    （GPU 才是训练主力）。显式请求 "npu" 时优先探测；不可用则降级 xpu→cpu。
    """
    if os.environ.get("TIANDAO_NO_GPU") == "1":
        return {"available": False, "error": "TIANDAO_NO_GPU=1 已禁用加速设备"}
    try:
        import openvino as ov
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"openvino import: {e}"}
    try:
        core = ov.Core()
        devices = list(core.available_devices)
        if "NPU" not in devices:
            return {"available": False, "error": f"OpenVINO 无 NPU 设备（可见 {devices}）"}
        return {"available": True, "device": "npu", "name": "Intel AI Boost (NPU)",
                "total_memory_mb": 0, "eu_count": 0, "error": None}
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "error": f"npu 探测异常: {e}"}


_PROBES = {
    "npu": _probe_npu,
    "xpu": _probe_xpu,
    "cuda": _probe_cuda,
    "mps": _probe_mps,    "cpu": _probe_cpu,
}

# [P524-降噪] 设备探测结果进程级缓存（一次性物理事实，不重复探测）
_PROBE_CACHE: Dict[str, Optional[Dict]] = {}


def detect_compute(explicit: str = "auto") -> Dict:
    """探测并选择计算设备。

    Args:
        explicit: 配置驱动的显式偏好（auto/xpu/cuda/mps/cpu）。
                  auto → 按降级链 xpu→cuda→mps→cpu 选第一个可用；
                  显式偏好不可用时 → 自动降级到下一可用设备并记录原因（L8）。

    Returns:
        {
          "chosen": str,           # 最终选用设备
          "explicit": str,         # 配置显式偏好（auto 表示自适应）
          "devices": {dev: 探测详情},   # 全部探测结果
          "degraded": bool,        # 是否发生降级
          "reason": Optional[str], # 降级原因（无降级为 None）
        }
    """
    if explicit and explicit != "auto":
        if explicit not in _KNOWN_DEVICES:
            _logger.warning("未知设备偏好 %r，回退自适应", explicit)
            explicit = "auto"
        else:
            # 显式偏好优先探测，其后按 auto 链补齐（npu 为轻量 offload 专用，可显式命中）
            order = [explicit] + [d for d in _DEVICE_ORDER if d != explicit]
    else:
        explicit = "auto"
        order = list(_DEVICE_ORDER)

    devices: Dict[str, Dict] = {}
    chosen: Optional[str] = None
    degraded = False
    reason: Optional[str] = None

    for dev in order:
        # [P524-降噪] 探测结果进程级缓存：设备可用性是一次性物理事实，
        # 每次 resolve 都重探测会把"xpu/cuda/mps 不可用"刷几十遍（启动期
        # 多个模块各自调用 resolve）。缓存后全程只探测一次、只警告一次
        # （WARNING 只在真实探测时打，缓存命中的不可用设备不重复警告）。
        info = _PROBE_CACHE.get(dev)
        if info is None:
            info = _PROBES[dev]()
            _PROBE_CACHE[dev] = info
            if not info.get("available"):
                _logger.warning("计算设备 %s 不可用: %s", dev, info.get("error"))
        devices[dev] = info
        if not info.get("available"):
            continue
        chosen = dev
        break

    if chosen is None:  # 理论不可达（cpu 恒可用），防御性兜底
        chosen = "cpu"
        devices["cpu"] = _probe_cpu()
        degraded = True
        reason = "所有加速设备不可用，回退 cpu"

    if explicit and explicit != "auto" and chosen != explicit:
        degraded = True
        reason = f"偏好 {explicit} 不可用（{devices.get(explicit, {}).get('error')}），降级到 {chosen}"

    return {
        "chosen": chosen,
        "explicit": explicit if explicit else "auto",
        "devices": devices,
        "degraded": degraded,
        "reason": reason,
    }


__all__ = ["detect_compute", "_DEVICE_ORDER"]
