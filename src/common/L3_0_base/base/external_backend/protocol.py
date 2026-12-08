# -*- coding: utf-8 -*-
"""外部模型/计算后端统一适配接口 (ExternalBackend) — #71 收口基准。

职责
----
把异构外部后端（第三方模型 / 算法库 / 外部计算引擎 / 外部知识源）收敛到同一
生命周期、可用性、状态与配置语义；业务编排只面向本接口编程，不直接绑定
某个具体后端。后端变体差异一律走组合配置 (ExternalBackendConfig) 与注册槽，
不在接口层新增变体算法类。

分层复用
--------
- 生命周期 ``initialize / shutdown / get_status / is_healthy`` 复用
  :class:`common.L3_0_base.base.module.module.BaseModule`，本接口不重写；
- 本接口只增补“外部后端”专属契约：后端种类、外部依赖可用性、能力描述、
  降级语义、组合配置字段。

非目标
------
- 不定义跨领域统一算子签名（推理 / 仿真 / 图谱 / 执行等领域操作差异过大，
  由具体适配层按后端能力自行暴露）；
- 接口层纯抽象，**禁止 import torch / numpy / 任何第三方库**；具体依赖下沉到
  适配层（与 MathBackend 接口层约束一致）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


@dataclass
class ExternalBackendConfig:
    """外部后端槽位的组合配置 schema。

    Attributes:
        kind: 注册槽位 id（在后端注册表中映射到具体后端类路径）。
        class_path: 可选，直接 importlib 解析的 ``pkg.mod.Class`` 点分路径；
            提供时优先于注册表 kind 映射。
        enabled: False 时工厂跳过装配，返回 None。
        settings: 变体专属参数，原样透传给后端构造函数；接口层不解释其内容。
        fallback: 后端不可用时的语义：
            - ``degraded``（默认）：仍返回包装实例，调用走后端自带降级路径；
            - ``unavailable``：不可用即抛 :class:`ExternalBackendUnavailableError`。
        capabilities: 可选能力声明（领域、是否持久化、是否可训练等），
            缺省时由适配层 ``get_capabilities()`` 自报。
    """

    kind: str
    class_path: Optional[str] = None
    enabled: bool = True
    settings: Dict[str, Any] = field(default_factory=dict)
    fallback: str = "degraded"
    capabilities: Dict[str, Any] = field(default_factory=dict)


class ExternalBackendUnavailableError(RuntimeError):
    """后端不可用且配置 ``fallback=unavailable`` 时由工厂抛出。"""


class ExternalBackend(BaseModule, ABC):
    """外部后端统一抽象基类。

    适配层子类必须：
      - 设定 :attr:`BACKEND_KIND`；
      - 实现 :meth:`is_available` 与 :meth:`get_capabilities`。

    生命周期（initialize / shutdown / get_status / is_healthy）复用 BaseModule；
    领域操作由适配层按后端能力自行暴露，不在本接口强制统一签名。
    """

    #: 后端种类槽位 id，子类覆盖。
    BACKEND_KIND: str = "external"

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name or self.BACKEND_KIND, config)

    # ── 外部后端专属契约 ──────────────────────────────────────────────

    @abstractmethod
    def is_available(self) -> bool:
        """外部依赖是否就绪（第三方库 / 服务 / 权重可加载）。

        不可用时返回 False，工厂按配置 fallback 决定降级或报错；
        适配层不得在此抛异常，探测异常应内部消化并返回 False。
        """

    @abstractmethod
    def get_capabilities(self) -> Dict[str, Any]:
        """后端能力描述：输入/输出域、是否持久化、是否可训练、设备约束等。"""

    def degraded_reason(self) -> str:
        """不可用原因说明（子类可重写）；可用时返回空串。"""
        return ""

    # ── 状态汇总（复用 BaseModule 生命周期状态，叠加后端可用性）────────

    def get_status(self) -> Dict[str, Any]:
        """汇总生命周期状态 + 后端可用性/能力。"""
        status = super().get_status()
        available = self.is_available()
        status.update({
            "backend_kind": self.BACKEND_KIND,
            "available": available,
            "degraded": not available,
            "degraded_reason": "" if available else self.degraded_reason(),
            "capabilities": self.get_capabilities(),
        })
        return status
