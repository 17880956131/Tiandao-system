# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移 — 薄壳过渡
# 原位置: common.L4_0_engines.cognitive.validator.runtime.self.validator_engine (RuntimeSelfValidator 类)
# 新位置: common.L3_0_base.runtime.self.validator.runtime_self_validator_engine (本文件)
# 迁移原因: RuntimeSelfValidator 是验证器 (无训练), 应在系统侧共享层 L3
# 过渡策略: 本文件是薄壳重导出, 实现仍在 L4_0_engines (依赖 comparator + types)
#   后续可把 comparator + types 一起迁移到 L3 完成独立化
r"""
RuntimeSelfValidator — 运行时自检验证器 (薄壳重导出)

用法:
  validator = RuntimeSelfValidator()
  validator.register_module(
      "consciousness_encode",
      prod_fn=lambda x: hilbert.encode(x),
      test_fn=lambda x: hilbert.encode_v2(x),
  )
  report = validator.validate("consciousness_encode", sensory_input)
  if not report.passed:
      validator._handle_failure(report)
"""
# 薄壳重导出 — 实际实现仍在 L4_0_engines (后续可独立化迁移)
from common.L4_0_engines.cognitive.validator.runtime.self.validator_engine import (
    RuntimeSelfValidator,
    _logger,
    PROJECT_ROOT,
)

__all__ = ["RuntimeSelfValidator"]
