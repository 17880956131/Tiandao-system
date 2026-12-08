# -*- coding: utf-8 -*-
"""
src/common/L5_2_services/orchestrators/start/ — 启动模块拆分
=============================================================

[P359] 把原来 3670 行的 scripts/start.py 按功能域拆分到这里。
遵循 P168 规则：每个模块 ≤500 行，通过 Mixin 模式组合。

模块列表：
  - core.py: 核心启动流程（OSAL→硬件扫描→配置加载）
  - training.py: 训练模块（train/pretrain/adaptive）
  - inference.py: 推理服务（RealtimeInferenceService/Flask）
  - diagnose.py: 诊断/验证/导出
  - mobile.py: 移动端模式
  - utils.py: 工具函数（PID锁/日志/环境检查）

主路由在 scripts/start.py（只保留参数解析和路由，~200行）。
配置在 configs/services/start_modules.yaml。
"""
