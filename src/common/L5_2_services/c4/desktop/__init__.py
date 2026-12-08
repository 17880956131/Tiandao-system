# -*- coding: utf-8 -*-
"""
@system_boundary: C4 桌面监控循环系统 (Desktop Monitor Loop)

C4 系统职责边界:
  - 调用方向: 桌面监控循环
  - 数据流:   虚拟屏 → 画面分析 → 动作决策
  - 依赖模型: ✅ (通过 ModelSystemBridge 调用 L4 模型层)

  本系统不直接导入模型层模块，所有模型访问通过桥接器:
    bridge = get_model_system_bridge()
"""
