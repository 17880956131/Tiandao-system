# -*- coding: utf-8 -*-
"""三实体薄 facade 包（P758 阶段③ 接口隔离）

边界规则（P758 §4a / 设计 §a.4）：
- 实体 A 智能体系统（魄）：控制流承载层 —— agent_system_facade.py
- 实体 B 处理引擎：训练/推理计算层 —— compute_engine_facade.py
- 实体 C 全脑模型（魂）：被承载的计算资源 —— brain_model_facade.py

P145 合规：facade 仅暴露/转发，不持有训练行为、不构造 optimizer、不执行 backward；
训练路径仍唯一走 WholeBrainTrainingEngine（组合根 = WholeBrainSystem）。
轻 import：本包模块顶层不 import 任何 L4/L5 重组件，目标类在方法内懒解析，
保证 `import` 本包不触发全脑装配（内存受限窗口可独立 import 测试）。
"""
