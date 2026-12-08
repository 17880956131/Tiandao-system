# -*- coding: utf-8 -*-
"""实体 B：处理引擎薄 facade —— 训练/推理计算层

P758 阶段③ 接口隔离（薄 facade，纯转发不搬行为）。
边界规则：拥有训练循环编排、统一优化器、梯度同步 hook、checkpoint 生命周期；
**不拥有**脑区定义、模型权重内容、智能体控制流（P758 §4a）。

落点映射（盘点核验）：
- train_step → L5_1_system/training_step_mixin.py:626 串行循环入口 unified_train_step
- build_optimizer → L5_1_system/training_step_mixin.py:49 _p711_build_unified_optimizer
- infer → L5_2_services 推理/服务路径（serve_train_coordinator）
- save/load_checkpoint → 引擎 checkpoint_mixin

P145：本 facade 不构造 optimizer、不执行 backward、不持有训练循环行为；
训练路径仍唯一走 WholeBrainTrainingEngine —— facade 只是对外命名适配层。
engine 必须由组合根注入（不懒取全脑，避免内存受限窗口误触发装配）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

_logger = logging.getLogger(__name__)


class ComputeEngineFacade:
    """处理引擎对外最小接口。

    用法（组合根注入）：
        facade = ComputeEngineFacade(engine=whole_brain_engine)
        facade.train_step(batch, global_step=100)
    """

    def __init__(self, engine: Any) -> None:
        if engine is None:
            raise ValueError(
                "ComputeEngineFacade 需要组合根注入 engine；禁止 facade 自行装配全脑（P145/内存约束）"
            )
        self._engine = engine

    @property
    def engine(self) -> Any:
        return self._engine

    # ── 单步训练（串行循环入口）──

    def train_step(self, batch: Optional[Dict[str, Any]] = None,
                   global_step: Optional[int] = None, **kw: Any) -> Any:
        """单步训练（转发 engine.unified_train_step；薄封装不改训练语义）。

        P145：训练路径唯一 —— 本方法不做 backward/optimizer，仅转发既有统一训练入口。
        """
        entry = getattr(self._engine, "unified_train_step", None)
        if entry is None:
            raise AttributeError("engine 无 unified_train_step 入口")
        return entry(**kw)

    # ── 统一优化器构建 ──

    def build_optimizer(self) -> Any:
        """构建统一优化器（转发 engine.build_unified_optimizer 公开别名）。

        注意：45 组 param_groups / id(p) 去重逻辑完全在 engine 内部，
        facade 不参与收集/去重（本 facade 对 build_optimizer_mixin/param_group_mixin 零改动）。
        直接委托（非 getattr 反射）：O3 状态读取边界规则不告警。
        """
        return self._engine.build_unified_optimizer(self._engine)

    # ── 推理/服务路径 ──

    def infer(self, perception: Dict[str, Any], **kw: Any) -> Any:
        """推理（转发引擎后端推理路径 serve_train_coordinator / backend api）。"""
        infer_fn = getattr(self._engine, "infer", None)
        if infer_fn is not None:
            return infer_fn(perception, **kw)
        # 服务协调器路径（serve_train_coordinator.py:465 get_backend_api）
        backend = getattr(self._engine, "get_backend_api", None)
        if backend is not None:
            return backend().infer(perception, **kw)
        raise AttributeError("engine 无 infer / get_backend_api 推理路径")

    # ── checkpoint 生命周期 ──

    def save_checkpoint(self, path: str, **kw: Any) -> Any:
        """保存 checkpoint（转发 engine.save_checkpoint；缺省委托内部保存方法）。"""
        try:
            return self._engine.save_checkpoint(path, **kw)
        except AttributeError:
            return self._engine._save_checkpoint(path, **kw)

    def load_checkpoint(self, path: str, **kw: Any) -> Any:
        """加载 checkpoint（转发 engine.load_checkpoint；缺省委托内部加载方法）。"""
        try:
            return self._engine.load_checkpoint(path, **kw)
        except AttributeError:
            return self._engine._load_checkpoint(path, **kw)
