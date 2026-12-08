# -*- coding: utf-8 -*-
"""实体 C：全脑模型（魂）薄 facade —— 被承载的计算资源

P758 阶段③ 接口隔离（薄 facade，纯转发不搬行为）。
边界规则：拥有脑区结构定义、权重张量、可训练组件子树；
**不拥有**训练循环、优化器、智能体控制流（P758 §4a）。

落点映射（盘点核验）：
- forward → SelfAssemblingModel（language_system 组件，param_group_mixin.py:108-113 兜底取）
- get_weights/load_weights → brain_fluid 聚合容器（model_system_bridge.py:263-300）
- register_brain_region → whole_brain/assembler（_regions/_reg._instances，~106 脑区）

P145：本 facade 无训练/优化器逻辑；模型实例由组合根注入（不懒取全脑装配）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

_logger = logging.getLogger(__name__)


class BrainModelFacade:
    """全脑模型（魂）对外最小接口。

    用法（组合根注入）：
        facade = BrainModelFacade(model=self_assembling_model)
        out = facade.forward(perception)
    """

    def __init__(self, model: Any) -> None:
        if model is None:
            raise ValueError(
                "BrainModelFacade 需要组合根注入 model；禁止 facade 自行装配全脑（P145/内存约束）"
            )
        self._model = model

    @property
    def model(self) -> Any:
        return self._model

    # ── 前向计算 ──

    def forward(self, perception: Dict[str, Any], **kw: Any) -> Any:
        """前向计算（转发 SelfAssemblingModel.forward/think）。"""
        fwd = getattr(self._model, "forward", None) or getattr(self._model, "think", None)
        if fwd is None:
            raise AttributeError("model 无 forward/think 方法")
        if callable(fwd):
            try:
                return fwd(perception, **kw)
            except TypeError:
                return fwd(**perception, **kw)
        return fwd

    # ── 权重（brain_fluid 聚合容器）──

    def get_weights(self) -> Dict[str, Any]:
        """导出权重 state_dict（转发 model.state_dict / 权重接口）。"""
        sd = getattr(self._model, "state_dict", None)
        if sd is not None:
            return {k: v for k, v in sd().items()}
        getter = getattr(self._model, "get_weights", None)
        if getter is not None:
            return dict(getter())
        raise AttributeError("model 无 state_dict/get_weights 方法")

    def load_weights(self, state_dict: Dict[str, Any], strict: bool = False) -> Any:
        """加载权重（转发 model.load_state_dict）。"""
        loader = getattr(self._model, "load_state_dict", None)
        if loader is not None:
            return loader(state_dict, strict=strict)
        setter = getattr(self._model, "load_weights", None)
        if setter is not None:
            return setter(state_dict)
        raise AttributeError("model 无 load_state_dict/load_weights 方法")

    # ── 脑区注册 ──

    def register_brain_region(self, region_name: str, region: Any = None,
                              **kw: Any) -> Any:
        """注册脑区（转发 assembler / model 的注册接口）。"""
        registrar = getattr(self._model, "register_brain_region", None) or \
            getattr(self._model, "add_region", None)
        if registrar is None:
            raise AttributeError("model 无 register_brain_region/add_region 方法")
        return registrar(region_name, region, **kw)
