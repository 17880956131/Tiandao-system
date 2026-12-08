# -*- coding: utf-8 -*-
"""
@system_boundary: C4 安全链系统 (Security Chain) — uses_model=False

C4 系统职责边界:
  - 调用方向: 天网感知 → 天眼检测 → 天盾拦截 → 天牢隔离 → 天劫清洗
  - 数据流:   安全事件 → 五环管道 → 决策输出
  - 依赖模型: ✗ (纯规则引擎 + 安全策略，不依赖 L4 模型层)
"""
