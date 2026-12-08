"""薄壳: self_improvement.pipeline

【语义正名 2026-11-09】原 `AutonomousSelfImprovement` 空类占位（仅 pass，无任何
方法/属性）已从 autonomous.py 删除——它冒充"自改进"实为空壳。
本包不再重导出该空类；真实调度器实现见：
    common.L4_0_engines.evolution.self.improvement.autonomous.AutonomousTrigger
（闲置调度触发器：计时器+定时任务表+状态机，确定性机械，非内驱）。
真内驱位置：common.L4_0_engines.training.learning_tree.curiosity_engine.py（未接线）。
"""

__all__ = []
