# -*- coding: utf-8 -*-
"""ComputeAbstractionLayer 设备探测：『检测≠可用』不变量（异构算力）

背景：configs/common/hardware/compute_capability_registry.yaml 里 intel_arc_130t 声明 status: active，
但在 CPU-only 版 torch 环境下 torch.xpu.is_available()=False。原实现信任 YAML status，
导致 get_best_device 返回不可用的 xpu 设备（torch.device('xpu:0')）→ 使用即崩。
修复：以运行时探测为准，声明 active 但不可用 → offline；非 torch 后端不纳入选择。
"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import torch

from common.L4_0_engines.hardware.compute_abstraction import ComputeAbstractionLayer

_TORCH_BACKENDS = ("xpu", "cuda", "mps", "cpu")


def test_no_active_device_is_actually_unavailable():
    """不变量：任何非 cpu 且 status=active 的设备，其 torch 后端必须真实可用。"""
    cal = ComputeAbstractionLayer()
    for d in cal.list_devices():
        if d["status"] != "active" or d["backend"] == "cpu":
            continue
        if d["backend"] == "xpu":
            assert hasattr(torch, "xpu") and torch.xpu.is_available(), \
                f"{d['name']} 虚报 active 但 torch.xpu 不可用"
        elif d["backend"] == "cuda":
            assert torch.cuda.is_available(), \
                f"{d['name']} 虚报 active 但 torch.cuda 不可用"


def test_get_best_device_returns_usable_device():
    """get_best_device 返回的设备必须真能被 torch 使用（不可用则不返回）。"""
    cal = ComputeAbstractionLayer()
    for op in ("transformer_forward", "world_model_forward", "vision_encoder_forward"):
        dev = cal.get_best_device(op)
        if dev is None or dev.backend == "cpu":
            continue
        if dev.backend == "xpu":
            assert torch.xpu.is_available()
        elif dev.backend == "cuda":
            assert torch.cuda.is_available()


def test_non_torch_backend_not_selected():
    """非 torch 后端（npu 等）不纳入 torch 设备选择（torch.device('npu:0') 无效）。"""
    cal = ComputeAbstractionLayer()
    for d in cal.list_devices():
        if d["backend"] in _TORCH_BACKENDS:
            continue
        assert d["status"] != "active", \
            f"{d['name']}({d['backend']}) 不应为 active（CAL 为 torch 调度层）"
