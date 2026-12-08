from __future__ import annotations
# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
r"""天道自完善记忆系统 — 闲置调度触发器（确定性机械，非内驱/自主动机）

【语义正名 2026-11-09】本类是 GenericAgent autonomous.py + scheduler.py 移植的
**闲置调度器**：计时器 + 定时任务表 + 状态条件机，全部为确定性机械逻辑
（规则Y：低频变/错不起 → 钢印化）。

它**不是**内驱/好奇心/自主动机：
  - should_trigger_autonomous() 判定命中后返回一段**写死的固定提示载荷**，
    不参与任何数值决策、不读权重、不做泛化；
  - PRIORITY_TASKS 是 5 条人工硬编码的定时表（间隔小时数为人工常量）；
  - state_condition_trigger() 是纯 if-else 状态机拼字符串。

真内驱位置（预测误差由权重产出，景观学）：
  src/common/L4_0_engines/training/learning_tree/curiosity_engine.py
  —— 该实现当前未接线，与本调度器无调用关系。

溯源（保留）：GenericAgent autonomous.py + scheduler.py
  - autonomous.py: 每30分钟检测闲置, 触发自主任务
  - scheduler.py: 定时任务队列 (sche_tasks/*.json)
"""

import time, threading
from typing import Any, Dict, List, Optional



# ═══════════════════════════════════════════════════════
# 7. 自主模式触发器 (GenericAgent autonomous.py + scheduler)
# ═══════════════════════════════════════════════════════
class AutonomousTrigger(BaseModule):
    """闲置调度触发器 — GenericAgent autonomous.py + scheduler.py（确定性机械）

    本类提供四项机械能力，均为规则Y"钢印化"对象（阈值/定时器/状态机）：
      1. 闲置计时器：heartbeat() 记录最近活动，is_idle() 判超时
      2. 定时任务表：PRIORITY_TASKS 人工硬编码，get_pending_scheduled_tasks()
         按间隔小时数筛到期任务
      3. 状态条件机：state_condition_trigger() 按离屏/操作/前台占用拼提示文本
      4. 维护分发：WholeBrainSelfImprovement.maintain() 按任务名分发（含
         auto_inbox_merge → InboxMergeService）

    【非内驱声明】should_trigger_autonomous() 命中后返回固定中文提示载荷，
    不参与任何数值决策；真内驱见 curiosity_engine.py（未接线）。

    GenericAgent 移植规则（保留）:
      - 权限边界: 只读探测/cwd内写 OK; 改全局记忆/安装软件 → 写报告待审
      - 价值公式: "AI训练数据无法覆盖" x "对未来协作有持久收益"
      - 收尾三件事: 写报告 → complete_task() → set_todo()
    """

    DEFAULT_IDLE_SECONDS = 1800
    PRIORITY_TASKS = {
        "auto_memory_cleanup": {"interval_h": 12, "description": "记忆系统维护"},
        "auto_compress_sessions": {"interval_h": 6, "description": "会话压缩归档"},
        "auto_verify_knowledge": {"interval_h": 24, "description": "知识图谱一致性校验"},
        "auto_explore_optimization": {"interval_h": 8, "description": "探索优化机会"},
        # [P743] inbox 归并复盘（P740 设计三·3——复用本闲置调度器定时表——不新建调度器）
        "auto_inbox_merge": {"interval_h": 24, "description": "inbox 归并复盘(去重/冲突/淘汰/更新长期记忆)"},
    }

    def __init__(self, memory: FourLayerMemory = None,
                 idle_seconds: int = None):
        from common.L4_0_engines.evolution.self_improve.self.improvement.engine import FourLayerMemory
        self.memory = memory or FourLayerMemory()
        self.idle_seconds = idle_seconds or self.DEFAULT_IDLE_SECONDS
        self._last_activity = time.time()
        self._last_checks: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._autonomous_enabled = False

    def heartbeat(self):
        self._last_activity = time.time()

    def is_idle(self) -> bool:
        return (time.time() - self._last_activity) >= self.idle_seconds

    def should_trigger_autonomous(self) -> Optional[str]:
        if not self._autonomous_enabled:
            return None
        if not self.is_idle():
            return None
        return ("[AUTO] 用户已离开超过30分钟。作为自主认知系统，"
                "请执行以下优化维护任务：\n"
                "1. 检查记忆系统健康度\n"
                "2. 评估最近性能趋势\n"
                "3. 执行待处理的固化操作\n"
                "4. 生成自主行动报告")

    def get_pending_scheduled_tasks(self) -> List[dict]:
        now = time.time()
        pending = []
        for name, config in self.PRIORITY_TASKS.items():
            interval_s = config["interval_h"] * 3600
            last_check = self._last_checks.get(name, 0)
            if now - last_check >= interval_s:
                pending.append({
                    "name": name,
                    "description": config["description"],
                    "last_check": last_check,
                    "interval_h": config["interval_h"],
                })
        return pending

    def state_condition_trigger(self, state: Dict[str, Any]) -> Optional[str]:
        """[P734] 状态条件触发（interval 触发之外新增）——状态+规则 → 主动行动提示。

        Args:
            state: AgentStateAggregator.collect_state() 的聚合状态
                {offscreen, operation, emotion, user_can_act, timestamp}

        Returns:
            命中时返回主动行动提示文本；未命中返回 None。
        """
        if not self._autonomous_enabled:
            return None
        _o = state.get("offscreen")
        _op = state.get("operation")
        _u = state.get("user_can_act", True)
        if _o and _op:
            return (f"[AUTO-STATUS] 数字人状态条件触发：正在离屏工作区 [{_o['id']}] 活动"
                    f"（帧均值 {_o['frame_mean']:.1f}），最近操作「{_op}」"
                    f"——建议主动汇报/执行下一步"
                    f"（{'前台允许主动行动' if _u else '前台被用户占用——仅汇报不打扰'}）")
        if _u and _o:
            return (f"[AUTO-STATUS] 数字人状态条件触发：用户空闲 + 离屏工作区 [{_o['id']}] 活动"
                    f"——建议主动执行下一步动作")
        return None

    def mark_completed(self, task_name: str):
        with self._lock:
            self._last_checks[task_name] = time.time()

    def enable(self):
        self._autonomous_enabled = True

    def disable(self):
        self._autonomous_enabled = False

    @property
    def is_autonomous(self) -> bool:
        return self._autonomous_enabled

    @property
    def idle_time_seconds(self) -> float:
        return time.time() - self._last_activity
