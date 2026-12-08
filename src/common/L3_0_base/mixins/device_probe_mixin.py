# -*- coding: utf-8 -*-
"""DeviceProbeMixin — 自适应算力探测（共享层）

从 WholeBrainTrainingEngine 下沉（2026-09-18），通用算力探测工具，
其他组件/系统也可继承使用。

提供：
- _resolve_device：自适应算力探测（xpu → cuda → mps → cpu 降级链）
"""
from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


class DeviceProbeMixin:
    """自适应算力探测 Mixin（共享层）

    用法：任何需要自适应选择计算设备的组件继承本 Mixin。
    """

    @staticmethod
    def _resolve_device(explicit: str = "auto") -> str:
        """自适应算力探测：xpu → cuda → mps → cpu 降级链。

        [XPU] 复用算力探测层 compute_probe（L8：探测失败记录原因降级下一档）。
        显式偏好（非 auto）不可用时同样自动降级并记录原因。
        """
        if explicit and explicit != "auto":
            try:
                from common.L2_0_tools.hardware.compute_probe import detect_compute
                return detect_compute(explicit).get("chosen", "cpu")
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("算力探测层异常(%s)，回退静态解析", e)
                if explicit in ("xpu", "cuda", "mps", "cpu"):
                    return explicit
                return "cpu"
        try:
            from common.L2_0_tools.hardware.compute_probe import detect_compute
            return detect_compute("auto").get("chosen", "cpu")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("算力探测层异常(%s)，回退静态解析", e)
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
