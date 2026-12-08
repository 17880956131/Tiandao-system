# -*- coding: utf-8 -*-
"""
目标前沿（引擎层，P500 扩展）— 多目标前沿 + 自主重规划决策

解决"自主循环仅三态轮转，无目标前沿/重规划规则"（P500 §8.1 goal_frontier 未同步项）：
AutonomousLoop 调魂决策（decide→learn→probe）缺"当前往哪推进、何时该切换目标"的
目标管理。本模块提供**目标前沿**（候选目标集 + 当前前沿 + 推进/停滞跟踪）与
**重规划规则**（停滞/达成/长期无进展 → 建议切换目标），作为 AutonomousLoop 的
可选决策上下文（不改变现有三态决策语义，默认关零回归）。

机制（loopx goal_frontier / goal_frontier_replan_rules 思想轻量适配，非移植）：
  - register_goal    登记候选目标（priority/state/progress/updated_at）
  - update           推进目标进度（记录 progress + 时间）
  - observe          记录当前目标 tick（AutonomousLoop 决策时调用）
  - replan_decision  重规划规则决策（停滞/达成/长期停滞 → recommend_switch）

配置驱动（autonomous_loop 配置 → goal_frontier 段），默认关；L8 降级（任一环节
不可用 → 停用不 crash）。引擎分离时应随引擎搬出（引擎层决策辅助行为）。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import logging
_logger = logging.getLogger(__name__)


class GoalFrontier:
    """目标前沿 — 多目标前沿 + 自主重规划（引擎层，配置驱动，默认关）

    由 AutonomousLoop 可选装配（决策上下文辅助），非独立单例。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else {}
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))

        self.stall_ticks = max(1, int(cfg.get("stall_ticks", 5)))
        self.progress_threshold = float(cfg.get("progress_threshold", 0.05))
        self.goals_max = max(1, int(cfg.get("goals_max", 20)))
        self.accomplish_threshold = float(cfg.get("accomplish_threshold", 0.99))

        # 运行态（纯内存）
        self._goals: Dict[str, Dict[str, Any]] = {}   # goal_id -> {priority,state,progress,updated_at,no_progress_ticks}
        self._current_goal: Optional[str] = None
        self._frontier_order: List[str] = []           # 按 priority 排序的目标前沿
        self._replan_stats = {"decisions": 0, "switch_recommended": 0}
        self._stall_check_history: List[Dict[str, Any]] = []

        if not self.enabled:
            self.failed_reason = "goal_frontier.enabled=false（默认关闭，安全）"
            return
        self.ok = True

    # ---------- 目标登记与推进 ----------
    def register_goal(self, goal_id: str, priority: float = 0.5,
                      state: str = "pending") -> bool:
        """登记候选目标（若已存在则保留进度，仅更新 priority/state）。"""
        if not self.enabled:
            return False
        try:
            now = time.time()
            existing = self._goals.get(goal_id)
            if existing is not None:
                existing["priority"] = float(priority)
                existing["state"] = str(state)
                existing["updated_at"] = now
            else:
                if len(self._goals) >= self.goals_max:
                    return False  # 前沿容量满，拒绝新目标（防无限膨胀）
                self._goals[goal_id] = {
                    "priority": float(priority), "state": str(state),
                    "progress": 0.0, "updated_at": now, "no_progress_ticks": 0,
                }
                self._frontier_order.append(goal_id)
            self._rebuild_frontier()
            return True
        except Exception as e:
            _logger.warning("register_goal 执行失败: %s", e)
            return False

    def update(self, goal_id: str, progress: float) -> bool:
        """推进目标进度；无进展（delta < threshold）累计 no_progress_ticks。"""
        if not self.enabled:
            return False
        try:
            g = self._goals.get(goal_id)
            if g is None:
                return False
            prev = g["progress"]
            delta = float(progress) - prev
            g["progress"] = max(0.0, min(1.0, float(progress)))
            g["updated_at"] = time.time()
            g["no_progress_ticks"] = (
                g["no_progress_ticks"] + 1 if delta < self.progress_threshold else 0)
            return True
        except Exception as e:
            _logger.warning("update 执行失败: %s", e)
            return False

    def observe(self, goal_id: Optional[str]) -> None:
        """记录当前目标（AutonomousLoop 决策时调用；未登记的目标自动登记为低优先）。"""
        if not self.enabled or goal_id is None:
            return
        try:
            if goal_id not in self._goals:
                self.register_goal(goal_id, priority=0.3, state="active")
            self._current_goal = goal_id
        except Exception as e:
            _logger.warning("observe 执行失败: %s", e)
            return

    # ---------- 重规划规则决策 ----------
    def replan_decision(self) -> Dict[str, Any]:
        """重规划规则决策：返回是否建议切换目标及原因。

        规则（loopx GoalFrontierReplanRule 思想）：
          - 当前目标停滞（no_progress_ticks >= stall_ticks）→ recommend_switch（停滞）
          - 当前目标达成（progress >= accomplish_threshold）→ recommend_switch（达成）
          - 无当前目标或前沿仅一目标 → 维持
        """
        if not self.enabled:
            return {"recommend_switch": False, "reasons": [],
                    "current_goal": self._current_goal}
        reasons: List[str] = []
        recommend = False
        cur = self._current_goal
        if cur is None:
            reasons.append("无当前目标")
            recommend = False  # 无目标可切，先立目标
        else:
            g = self._goals.get(cur)
            if g is not None:
                if g["no_progress_ticks"] >= self.stall_ticks:
                    reasons.append(f"目标停滞（{g['no_progress_ticks']} tick 无进展）")
                    recommend = True
                if g["progress"] >= self.accomplish_threshold:
                    reasons.append("目标达成")
                    recommend = True
        self._replan_stats["decisions"] += 1
        if recommend:
            self._replan_stats["switch_recommended"] += 1
        decision = {
            "recommend_switch": recommend,
            "reasons": reasons,
            "current_goal": cur,
            "frontier": self._frontier_summary(),
        }
        if len(self._stall_check_history) >= 20:
            self._stall_check_history = self._stall_check_history[-20:]
        self._stall_check_history.append(decision)
        return decision

    # ---------- 报告 ----------
    def get_frontier_report(self) -> Dict[str, Any]:
        """目标前沿激活报告：前沿目标 / 当前目标 / 重规划统计。"""
        return {
            "enabled": self.enabled, "ok": self.ok,
            "failed_reason": self.failed_reason,
            "frontier": self._frontier_summary(),
            "current_goal": self._current_goal,
            "replan_stats": dict(self._replan_stats),
        }

    # ---------- 工具 ----------
    def _frontier_summary(self) -> List[Dict[str, Any]]:
        return [{k: v for k, v in self._goals[gid].items()}
                for gid in self._frontier_order]

    def _rebuild_frontier(self) -> None:
        """按 priority 降序重建前沿（高优先在前）。"""
        self._frontier_order.sort(
            key=lambda gid: self._goals[gid]["priority"], reverse=True)
