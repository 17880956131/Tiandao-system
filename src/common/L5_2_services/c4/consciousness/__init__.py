# -*- coding: utf-8 -*-
"""
@system_boundary: C4 意识循环系统 (Consciousness Loop)

C4 系统职责边界:
  - 调用方向: 意识循环 (每 2Hz tick)
  - 数据流:   希尔伯特状态 → 认知矩阵 → 意识输出
  - 依赖模型: ✅ (通过 ModelSystemBridge 调用 L4 模型层)

  本系统不直接导入模型层模块，所有模型访问通过桥接器:
    bridge = get_model_system_bridge()
"""
