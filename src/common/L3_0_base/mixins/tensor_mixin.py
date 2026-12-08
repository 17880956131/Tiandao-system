# -*- coding: utf-8 -*-
"""TensorUtilsMixin — tensor 转换工具（共享层）

从 WholeBrainTrainingEngine 下沉（2026-09-18），通用 tensor 转换工具，
其他组件/系统也可继承使用。

提供：
- _batch_tensor：感知帧 → (1, ...) torch tensor（跟随 self._device）
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


class TensorUtilsMixin:
    """tensor 转换工具 Mixin（共享层）

    用法：任何需要把 numpy 帧/数组转 tensor 的组件继承本 Mixin。
    """

    def _batch_tensor(self, frame: Any) -> Optional[torch.Tensor]:
        """感知帧 → (1, ...) torch tensor（L8：None/异常 → None）
        [2026-08-20 运行效率 XPU] 输出跟随 self._device（原 torch.from_numpy
        默认 CPU，XPU 下感知帧与全脑组件设备不一致 → 全脑前向融合异常）。"""
        if frame is None:
            return None
        try:
            import numpy as np
            arr = np.asarray(frame, dtype=np.float32)
            if arr.size == 0:
                return None
            t = torch.from_numpy(arr)
            t = t.to(getattr(self, "_device", "cpu"))
            return t.unsqueeze(0) if t.dim() > 0 else t
        except Exception:  # noqa: BLE001 — L8
            return None
