# -*- coding: utf-8 -*-
"""
元认知（Meta-Cognition）基类

统一7个MetaCognition变体的共同接口：
- 自我审视（introspect）
- 置信度评估（get_confidence）
- 状态监控（monitor）

所有具体元认知变体应继承本基类，实现 introspect / get_confidence / monitor
的差异化逻辑。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule


class BaseMetaCognition(BaseModule):
    """元认知基类 — 统一7个变体的共同接口

    提供：
    - 监控维度（monitoring_dim）管理
    - 前向传播（forward）默认调用 monitor
    - 状态重置

    子类必须实现：
    - introspect(): 自我审视，返回报告字典
    - get_confidence(): 返回当前置信度 [0, 1]
    - monitor(state): 监控给定状态

    用法:
        class MyMeta(BaseMetaCognition):
            def introspect(self):
                return {"status": "ok"}
            def get_confidence(self):
                return 0.85
            def monitor(self, state):
                return {"anomaly": False}
    """

    def __init__(
        self,
        monitoring_dim: int = 128,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        self.monitoring_dim = int(monitoring_dim)
        # 上一次监控结果缓存
        self._last_report: Optional[Dict[str, Any]] = None

    # ---- 抽象方法 ----
    def introspect(self) -> dict:
        """自我审视，返回审视报告 — 子类必须实现

        Returns:
            审视报告字典，内容由子类定义

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 introspect() 方法"
        )

    def get_confidence(self) -> float:
        """返回当前置信度 — 子类必须实现

        Returns:
            置信度标量，范围 [0.0, 1.0]

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 get_confidence() 方法"
        )

    def monitor(self, state: "torch.Tensor") -> dict:
        """监控给定状态 — 子类必须实现

        Args:
            state: 待监控的状态张量

        Returns:
            监控结果字典，内容由子类定义

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 monitor(state) 方法"
        )

    # ---- 状态管理 ----
    def reset(self) -> None:
        """重置元认知状态

        覆盖 BaseModule.reset，仅清除缓存的监控报告，
        不重置模块统计信息。
        """
        self._last_report = None

    # ---- 前向传播 ----
    def forward(self, state: "torch.Tensor") -> dict:
        """前向传播 — 默认调用 monitor

        子类如需联合 introspect + monitor，可覆盖本方法。

        Args:
            state: 待监控的状态张量

        Returns:
            监控结果字典
        """
        self._last_report = self.monitor(state)
        return self._last_report


__all__ = ["BaseMetaCognition"]
