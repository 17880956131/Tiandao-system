# -*- coding: utf-8 -*-
"""
IIT 整合信息理论 — 重导出真实实现

从 common.L4_1_models.cognitive.iit_integration 重新导出核心类。
"""

from common.L3_0_base.models_cognitive.iit_integration import (
    CognitiveMatrixIIT, PhiComputer, MIPSearcher,
    GNNPhiEstimator, IITState, IITPartition,
)

from types import SimpleNamespace


def get_iit_integration(
    entity_dim: int = 128, time_steps: int = 50, tau: float = 15.0,
):
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    返回命名空间包含所有 IIT 核心组件。
    """
    phi = PhiComputer()
    # [P46-R7] 修复：MIPSearcher 构造需要 pc 参数（此前工厂无参调用即 TypeError）
    mip = MIPSearcher(pc=phi)
    gnn = GNNPhiEstimator()
    return SimpleNamespace(
        cognitive_matrix=phi,
        phi_computer=phi,
        mip_searcher=mip,
        gnn_estimator=gnn,
        partition_search=mip,
    )


__all__ = [
    "CognitiveMatrixIIT", "PhiComputer", "MIPSearcher",
    "GNNPhiEstimator", "IITState", "IITPartition",
    "get_iit_integration",
]
