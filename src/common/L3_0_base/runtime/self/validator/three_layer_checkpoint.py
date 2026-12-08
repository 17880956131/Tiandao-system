# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移 — 薄壳过渡
# 原位置: common.L5_2_services.runtime_validator.checkpoint (ThreeLayerCheckpoint 类)
# 新位置: common.L3_0_base.runtime.self.validator.three_layer_checkpoint (本文件)
# 迁移原因: ThreeLayerCheckpoint 是协调器 (无训练), 应在系统侧共享层 L3
# 过渡策略: 本文件是薄壳重导出, 实现仍在 L5_2_services
#   依赖 IntegrityChecker (L2_0_tools) + GoldenBaselineStore (L3_0_base) + RuntimeSelfValidator
#   后续可把编排实现完整迁移到 L3
r"""
ThreeLayerCheckpoint — 三层检测协调器 (薄壳重导出)

三层独立运行, 互不依赖。任一层失败独立报警。
  Layer A (完整性): IntegrityChecker → SHA256 对比基线 manifest
  Layer B (正确性): GoldenBaseline → 实际输出 vs 预存标准答案
  Layer C (一致性): RuntimeSelfValidator → 生产路径 vs 测试路径
"""
# 薄壳重导出 — 实际实现仍在 L5_2_services
from common.L5_2_services.runtime_validator.checkpoint import (
    ThreeLayerCheckpoint,
    _demo,
)

__all__ = ["ThreeLayerCheckpoint", "_demo"]
