# -*- coding: utf-8 -*-
# DEPRECATED: 本文件为 BasePlasticityRule 的重复实现，
# 已由 common.L3_0_base.base.snn.plasticity_rule.BasePlasticityRule 取代。
# 优化决策：SNN 接线图优化（BasePlasticityRule 跨目录重复）
# 保留原因：向后兼容现有 import 路径；新代码请使用
#           `from common.L4_1_models.neural.resource.based.snn import BasePlasticityRule`。
# 计划删除时间：v5.0.0 之后评估移除
"""BasePlasticityRule 薄壳重导出。

实际实现已迁移至 common.L3_0_base.base.snn.plasticity_rule.BasePlasticityRule。
本文件仅提供向后兼容的 import 路径。
"""

from common.L3_0_base.base.snn.plasticity_rule import BasePlasticityRule

__all__ = ["BasePlasticityRule"]
