# -*- coding: utf-8 -*-
"""天道自完善记忆系统 — 包入口 + re-export

实际实现拆分至:
  - memory.py: L1-L4 记忆层 (InsightEntry, Layer1Index, Layer2Facts,
    Layer3SOP, Layer4SessionArchive)
  - engine.py: FourLayerMemory + PlanExecuteVerify
  - ../improvement/autonomous.py: AutonomousTrigger (路径 evolution.self.improvement)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)
from .memory import (
    InsightEntry, Layer1Index, Layer2Facts, Layer3SOP, Layer4SessionArchive,
    _resolve_project_root,
)
from .engine import (
    FourLayerMemory, PlanExecuteVerify,
)
from common.L4_0_engines.evolution.self.improvement.autonomous import (
    AutonomousTrigger,
)


class WholeBrainSelfImprovement(BaseModule):
    """天道自完善系统 — GenericAgent 模式顶层整合

    整合:
      - FourLayerMemory: 四层记忆 (L0元规则/L1索引/L2事实/L3SOP/L4归档)
      - PlanExecuteVerify: 三阶段执行引擎
      - AutonomousTrigger: 自主维护触发器

    提供:
      - remember(): 行动后记忆
      - plan(): 创建并执行计划
      - maintain(): 定期维护
      - inject(): 为 Agent 注入上下文
    """

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir or _resolve_project_root()
        self.memory = FourLayerMemory(root_dir)
        self.plan_engine = PlanExecuteVerify(self.memory)
        self.autonomous = AutonomousTrigger(self.memory)
        self.memory.warmup()

    def remember(self, action: str, success: bool, result: Any = None,
                 meta: dict = None):
        self.memory.remember(action, success, result, meta)

    def recall(self, query: str, **kw):
        return self.memory.recall(query, **kw)

    def inject_context(self, session_id: str) -> str:
        return self.memory.inject_context(session_id)

    def create_plan(self, plan_id: str, goal: str,
                    steps: List[str], verify: List[str] = None):
        return self.plan_engine.create_plan(plan_id, goal, steps, verify)

    def plan_progress(self, plan_id: str) -> str:
        return self.plan_engine.get_progress(plan_id)

    def heartbeat(self):
        self.autonomous.heartbeat()

    def check_autonomous(self) -> Optional[str]:
        return self.autonomous.should_trigger_autonomous()

    def maintain(self):
        self.memory.auto_maintenance()
        for task in self.autonomous.get_pending_scheduled_tasks():
            # [P743] inbox 归并复盘分发：命中 auto_inbox_merge 时执行归并服务（P145 服务注册合规）
            if task["name"] == "auto_inbox_merge":
                try:
                    from common.L5_2_services.memory.inbox_merge_service import get_inbox_merge_service
                    stats = get_inbox_merge_service().merge()
                    logger.info("[P743] 定时归并(auto_inbox_merge): %s", stats)
                except Exception as _e:  # noqa: BLE001 — L8 归并失败不阻塞维护
                    logger.warning("[P743] 定时归并失败: %s", str(_e)[:120])
            self.autonomous.mark_completed(task["name"])

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "memory": self.memory.stats,
            "idle_seconds": int(self.autonomous.idle_time_seconds),
            "is_idle": self.autonomous.is_idle(),
            "is_autonomous": self.autonomous.is_autonomous,
        }


_default_self_improvement: Optional[WholeBrainSelfImprovement] = None


def get_self_improvement() -> WholeBrainSelfImprovement:
    global _default_self_improvement
    if _default_self_improvement is None:
        _default_self_improvement = WholeBrainSelfImprovement()
    return _default_self_improvement


__all__ = [
    "WholeBrainSelfImprovement",
    "get_self_improvement",
    "FourLayerMemory",
    "PlanExecuteVerify",
    "AutonomousTrigger",
    "InsightEntry",
    "Layer1Index",
    "Layer2Facts",
    "Layer3SOP",
    "Layer4SessionArchive",
]

TiandaoSelfImprovement = WholeBrainSelfImprovement  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainSelfImprovement）
