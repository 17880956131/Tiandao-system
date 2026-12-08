# -*- coding: utf-8 -*-
"""
@system_boundary: C4 系统层 — 业务系统入口 (L5_2_services/c4)

C4 系统职责边界:
  - 子系统:
    * consciousness/ — 意识循环 (uses_model=True)
    * desktop/      — 桌面监控循环 (uses_model=True)
    * security/     — 安全链编排 (uses_model=False, 规则引擎)
  - 原则: 系统层通过桥接器访问模型，不直接导入模型层模块
  - 桥接器: common.L4_0_engines.bridge.model_system_bridge.get_model_system_bridge()

  依赖模型的子系统在模块顶部获取桥接器:
    bridge = get_model_system_bridge()
"""
