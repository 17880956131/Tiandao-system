# -*- coding: utf-8 -*-
"""
HardwareAwareEncoder 硬件感知编码器（P561 实现）

按硬件能力动态生成编码执行方案（设备/精度/批大小/降级路径），
供训练/推理编码调度消费：GPU 可用 → GPU 算子路径；不可用 → CPU 降级。

复用原则（P326 查重）：L2 capabilities/device_role 当前为空壳（返回不可用），
本组件做最底层轻量 torch 探测（cuda/xpu/npu/cpu 依次），不重复造全量扫描；
若 L2 探测补齐，可切换为读取其结果。

P145 合规：非独立模块——挂接系统装配（_ensure_system_hardware_aware_encoder）；
配置驱动（阈值可配置，默认合理值）；异常降级 CPU。
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional
_logger = logging.getLogger(__name__)

_log = logging.getLogger(__name__)

# 默认编码方案参数（配置驱动，可经 load_hardware_aware_cfg 覆盖）
_DEFAULTS: Dict[str, Any] = {
    "gpu_min_mem_gb": 8.0,        # GPU 显存 ≥ 8GB 才用 bf16 高批
    "gpu_max_batch": 8,           # GPU 模式默认最大批
    "npu_max_batch": 4,           # NPU 模式默认最大批
    "cpu_max_batch": 4,           # CPU 模式默认最大批
    "precision_gpu": "bf16",
    "precision_npu": "fp16",
    "precision_cpu": "fp32",
    "fallback_device": "cpu",
}


def load_hardware_aware_cfg() -> Dict[str, Any]:
    """返回硬件感知编码器参数（_DEFAULTS 即默认方案，无需外部配置）。"""
    return dict(_DEFAULTS)


class HardwareAwareEncoder:
    """硬件感知编码器：按硬件能力生成编码执行方案。

    resolve_encode_plan(modal, required_batch) -> dict:
      {device, precision, max_batch, fallback, reason, modal}
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg = config or load_hardware_aware_cfg()

    # ── 探测 ──

    def _probe(self) -> Dict[str, Any]:
        """轻量硬件探测：cuda → xpu（Intel Arc）→ npu → cpu。"""
        try:
            import torch
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
            return {"device": "cpu", "reason": "torch 不可用", "mem_gb": 0.0}
        # CUDA
        try:
            if torch.cuda.is_available():
                mem = torch.cuda.get_device_properties(0).total_memory
                return {"device": "gpu", "reason": "cuda",
                        "mem_gb": round(mem / (1024 ** 3), 2)}
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
        # XPU（Intel Arc）
        try:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                return {"device": "gpu", "reason": "xpu(intel arc)",
                        "mem_gb": float(self._cfg.get("gpu_min_mem_gb", 8.0))}
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
        # NPU
        try:
            if hasattr(torch, "npu") and torch.npu.is_available():
                return {"device": "npu", "reason": "npu",
                        "mem_gb": 0.0}
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
        # CPU：系统内存粗估（psutil）
        try:
            import psutil
            mem_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
            mem_gb = 16.0
        return {"device": "cpu", "reason": "无可用加速设备", "mem_gb": mem_gb}

    # ── 方案 ──

    def resolve_encode_plan(self, modal: str = "vision",
                            required_batch: int = 1) -> Dict[str, Any]:
        """生成编码执行方案：设备/精度/批大小/降级路径。"""
        probe = self._probe()
        dev = probe["device"]
        mem_gb = probe["mem_gb"]
        cfg = self._cfg
        if dev == "gpu":
            plan = {
                "device": "gpu",
                "precision": cfg["precision_gpu"],
                "max_batch": cfg["gpu_max_batch"] if mem_gb >= cfg["gpu_min_mem_gb"]
                else max(2, cfg["gpu_max_batch"] // 2),
                "fallback": cfg["fallback_device"],
                "reason": probe["reason"] + f"({mem_gb}GB)",
            }
        elif dev == "npu":
            plan = {
                "device": "npu",
                "precision": cfg["precision_npu"],
                "max_batch": cfg["npu_max_batch"],
                "fallback": cfg["fallback_device"],
                "reason": probe["reason"],
            }
        else:
            plan = {
                "device": "cpu",
                "precision": cfg["precision_cpu"],
                "max_batch": cfg["cpu_max_batch"],
                "fallback": cfg["fallback_device"],
                "reason": probe["reason"],
            }
        # 请求批超过能力 → 截断 + 降级提示
        if required_batch > plan["max_batch"]:
            plan["batch_clamped"] = plan["max_batch"]
            plan["degraded"] = True
        else:
            plan["batch_clamped"] = required_batch
            plan["degraded"] = False
        plan["modal"] = modal
        return plan

    def get_plan(self) -> Dict[str, Any]:
        """当前环境编码方案（默认视觉，batch=1）。"""
        return self.resolve_encode_plan("vision", 1)


__all__ = ["HardwareAwareEncoder", "load_hardware_aware_cfg"]
