# -*- coding: utf-8 -*-
"""systems — C4 业务系统层（三才四层架构第4层）

所有同级独立系统的统一管理入口。

[架构-品牌分离 完整反转] 中性目录为规范入口（持真实实现），品牌目录为向后兼容薄壳:
  底层代码使用中性名路径（含 import/装配/配置），品牌目录仅兼容旧引用。

中性目录 (规范入口, 底层使用)    品牌层目录 (薄壳, 兼容)
  whole_brain_system/  (WholeBrainSystem)  tiandao/  — 天道(魄)
  perception_gateway/  (PerceptionGateway)  tianwang/ — 天网
  knowledge_engine/    (KnowledgeEngine)    tianshu/  — 天书
  execution_agency/    (ExecutionAgency)    tianbing/ — 天兵
  isolation_layer/     (IsolationLayer)     tianlao/  — 天牢
  defense_chain/       (DefenseChain)       tiandun/  — 天盾
  offense_layer/       (OffenseLayer)       tianmao/  — 天矛
  rule_engine/         (RuleEngine)         tiangui/  — 天规
  cleansing_scanner/   (CleansingScanner)   tianjie/  — 天劫
  task_builder/        (TaskBuilder)        tiangong/ — 天工
  monitoring_layer/    (MonitoringLayer)    tianyan/  — 天眼
  decision_reasoner/   (DecisionReasoner)   tianji/   — 天机(未注册)
  evolution_community/ (EvolutionCommunity) tianqun/  — 天群(未注册)

依赖方向：systems.<中性名> ← systems.<品牌层> → whole_brain → foundation
中性名映射权威表: configs/common/brand/brand_config.yaml §c4_systems
"""

# 品牌层目录(可切换,向后兼容薄壳)
__brand_dirs__ = [
    "tiandao", "tianwang", "tianshu", "tianbing",
    "tianlao", "tiandun", "tianmao", "tiangui",
    "tianjie", "tiangong", "tianyan", "tianji", "tianqun",
]

# 中性名规范入口目录(底层代码应使用这些路径)
__neutral_dirs__ = [
    "whole_brain_system", "perception_gateway", "knowledge_engine",
    "execution_agency", "isolation_layer", "defense_chain",
    "offense_layer", "rule_engine", "cleansing_scanner",
    "task_builder", "monitoring_layer",
    "decision_reasoner", "evolution_community",
]

# [P516 门禁落地 2026-10-08] 完整反转后 __all__ 应导出中性名（规范入口），而非品牌层
__all__ = __neutral_dirs__
