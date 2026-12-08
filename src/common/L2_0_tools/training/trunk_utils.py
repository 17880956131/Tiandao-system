# -*- coding: utf-8 -*-
"""
Trunk 辅助函数和内置模型

底层模块，被 trunk_pipeline 和 trunk_live_engine 共同依赖。
消除 trunk_pipeline ↔ trunk_live_engine 循环依赖。
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import importlib
import logging
from common.L1_0_definitions.brand import get_logger
import os
from typing import Any, Dict, Optional

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    _HAS_TORCH = False

_log = get_logger("trunk")


# ══════════════════════════════════════════════════════════════════
# 设备解析
# ══════════════════════════════════════════════════════════════════

def resolve_device(device_str: str) -> str:
    """解析设备字符串"""
    if not device_str:
        return "cpu"
    device_str = str(device_str).lower().strip()
    if device_str in ("cuda", "gpu", "cuda:0"):
        # [P603] "gpu" 是 OSAL/通用语义（不区分厂商）→ 走 capabilities 权威口径：
        # Arc XPU 也判定为 GPU（此前 cuda-only 会把 Intel Arc 误判为 cpu，P598 同源）。
        try:
            from common.L3_0_base.hardware.capabilities import normalize_device
            resolved = normalize_device("gpu" if device_str == "gpu" else "cuda")
            if device_str == "gpu":
                import logging
                logging.getLogger("trunk_utils").info(
                    "[P603] resolve_device('gpu') → %s（权威归一化）", resolved)
            return resolved
        except ImportError as e:
            _log.debug("resolve_device 操作失败: %s", e)
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError as e:
            _log.debug("resolve_device 操作失败: %s", e)
        return "cpu"
    # [P403] 支持xpu和auto
    if device_str in ("xpu", "auto"):
        try:
            import torch
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                return "xpu"
        except ImportError as e:
            _log.debug("resolve_device 操作失败: %s", e)
        return "cpu"
    return device_str


# ══════════════════════════════════════════════════════════════════
# 动态导入
# ══════════════════════════════════════════════════════════════════

def dynamic_import(python_path: str, class_name: str) -> Any:
    """动态导入类"""
    if not python_path or not class_name:
        return None
    try:
        module = importlib.import_module(python_path)
        return getattr(module, class_name, None)
    except Exception as e:
        _log.debug("动态导入失败: %s.%s - %s", python_path, class_name, e)
        return None


# ══════════════════════════════════════════════════════════════════
# 内置回退模型
# ══════════════════════════════════════════════════════════════════

class SimpleTrunk_Internal(nn.Module):
    """简单内置主干模型 — nn.Module 版本（支持真实训练梯度）"""

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: Any) -> Any:
        if hasattr(x, "shape") and torch.is_tensor(x):
            if x.shape[-1] != self.input_dim:
                if x.shape[-1] < self.input_dim:
                    x = torch.nn.functional.pad(x, (0, self.input_dim - x.shape[-1]))
                else:
                    x = x[..., :self.input_dim]
            return self.fc2(torch.relu(self.fc1(x)))
        # numpy fallback
        import numpy as np
        if hasattr(x, "shape"):
            if x.shape[-1] != self.input_dim:
                x = np.pad(x, ((0, 0), (0, self.input_dim - x.shape[-1])))
            x_t = torch.tensor(x, dtype=torch.float32)
            return self.forward(x_t).detach().cpu().numpy()
        return None

    def __call__(self, x: Any) -> Any:
        return self.forward(x)


class TextBranch_Internal(ToolBase):
    """内置文本分支"""

    def __init__(self, vocab_size: int = 1000, embed_dim: int = 64):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def forward(self, text: str) -> Any:
        import numpy as np
        tokens = text.lower().split()[:self.vocab_size]
        vec = np.zeros(self.embed_dim, dtype=np.float32)
        for i, t in enumerate(tokens[:self.embed_dim]):
            vec[i] = hash(t) % 100 / 100.0
        return vec

    def __call__(self, text: str) -> Any:
        return self.forward(text)


# 回退类映射
FALLBACK_CLASSES: Dict[str, Any] = {
    "SimpleTrunk_Internal": SimpleTrunk_Internal,
    "TextBranch_Internal": TextBranch_Internal,
}


__all__ = [
    "resolve_device",
    "dynamic_import",
    "SimpleTrunk_Internal",
    "TextBranch_Internal",
    "FALLBACK_CLASSES",
]