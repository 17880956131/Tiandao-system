# -*- coding: utf-8 -*-
"""
调度仲裁 + 状态转移规则（引擎层，P500 扩展）— 训练/服务/感知环节仲裁 + 调度状态机

解决"serve_train 仅分时，无仲裁/状态机规则"（P500 §8.1 scheduler arbitration 未同步项）：
训练-服务协调器按固定顺序分时（内存水位→让位→训练→切换），缺"本 tick 执行哪个环节"的
仲裁与"调度状态迁移合法性"的校验。本模块提供**调度仲裁**（候选环节按优先级裁决 winner）
与**状态转移规则**（调度状态集合 + 允许迁移表 + 校验），作为 ServeTrainCoordinator 的
可选调度决策辅助（不改变现有分时行为，默认关零回归）。

机制（loopx scheduler arbitration.py / state_transition_rules.py 思想轻量适配）：
  - register_candidate  登记候选环节（role/priority/state）
  - arbitrate           仲裁 winner（最高优先且非阻塞）
  - add_transition      登记允许状态迁移
  - transition_allowed  校验状态迁移合法性
  - next_states         当前状态可迁移到哪些状态

配置驱动（configs/common/infra/scheduler_arbitration.yaml → scheduler_arbitration 段），
默认关；L8 降级（任一环节不可用 → 停用不 crash）。引擎分离时应随引擎搬出。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set
import logging
_logger = logging.getLogger(__name__)


class SchedulerArbitration:
    """调度仲裁 + 状态转移规则（引擎层，配置驱动，默认关）

    由 ServeTrainCoordinator / 编排可选装配（调度决策辅助），非独立单例。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else {}
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))

        # 候选环节（role -> {priority, state}），配置驱动
        _cand = (cfg.get("candidates", {}) or {})
        self.candidates: Dict[str, Dict[str, Any]] = {
            role: {"priority": float(v.get("priority", 0.5)
                                    if isinstance(v, dict) else 0.5),
                   "state": str(v.get("state", "active")
                                if isinstance(v, dict) else "active")}
            for role, v in _cand.items()
        }

        # 调度状态机（状态集合 + 允许迁移表）
        _states = (cfg.get("states", []) or [])
        self.states: List[str] = list(_states) if _states else [
            "idle", "train", "service", "defer", "switch",
        ]
        _trans = (cfg.get("transitions", {}) or {})
        self.transitions: Dict[str, List[str]] = {
            st: list(v) for st, v in _trans.items()
        } if _trans else self._default_transitions()

        # 运行态
        self._current_state = str(cfg.get("initial_state", "idle"))
        self._arbitration_stats = {"arbitrations": 0, "winner_calls": 0,
                                   "blocked_roles": 0}
        self._last_winner: Optional[str] = None
        self._last_transition: Optional[str] = None
        self._transition_violations = 0

        if not self.enabled:
            self.failed_reason = "scheduler_arbitration.enabled=false（默认关闭，安全）"
            return
        self.ok = True

    # ---------- ① 候选环节仲裁 ----------
    def register_candidate(self, role: str, priority: float = 0.5,
                           state: str = "active") -> bool:
        """登记候选环节（priority 决定仲裁权重）。"""
        if not self.enabled:
            return False
        try:
            self.candidates[role] = {
                "priority": float(priority), "state": str(state)}
            return True
        except Exception as e:
            _logger.warning("register_candidate 执行失败: %s", e)
            return False

    def arbitrate(self, blocked: Optional[Set[str]] = None,
                  context: Optional[Dict[str, Any]] = None) -> str:
        """仲裁 winner：最高优先且非阻塞的候选环节（默认关/无候选 → 首个登记）。

        阻塞语义（loopx SchedulerDisposition 思想）：候选环节在 blocked 集 → 跳过。
        """
        self._arbitration_stats["arbitrations"] += 1
        if not self.enabled:
            return ""
        blk = set(blocked or set())
        self._arbitration_stats["blocked_roles"] += len(blk & set(self.candidates.keys()))
        winner = ""
        best = -1.0
        for role, meta in self.candidates.items():
            if role in blk:
                continue
            if meta.get("state") == "blocked":
                continue
            p = meta.get("priority", 0.5)
            if p > best:
                best = p
                winner = role
        self._last_winner = winner
        self._arbitration_stats["winner_calls"] += 1
        return winner

    # ---------- ② 状态转移规则（状态机） ----------
    def add_transition(self, from_state: str, to_state: str) -> bool:
        """登记允许的状态迁移（from -> to）。"""
        if not self.enabled:
            return False
        try:
            self.transitions.setdefault(from_state, [])
            if to_state not in self.transitions[from_state]:
                self.transitions[from_state].append(to_state)
            return True
        except Exception as e:
            _logger.warning("add_transition 执行失败: %s", e)
            return False

    def transition_allowed(self, from_state: str, to_state: str) -> bool:
        """校验状态迁移合法性（from -> to 是否在允许迁移表）。"""
        if not self.enabled:
            return True  # 默认关：不校验（零回归）
        try:
            return to_state in self.transitions.get(from_state, [])
        except Exception as e:
            _logger.warning("transition_allowed 执行失败: %s", e)
            return False

    def transition(self, to_state: str) -> bool:
        """执行状态迁移（校验合法性；非法 → 记 violation 拒绝）。"""
        if not self.enabled:
            return False
        try:
            if to_state == self._current_state:
                return True
            if not self.transition_allowed(self._current_state, to_state):
                self._transition_violations += 1
                return False
            self._current_state = to_state
            self._last_transition = to_state
            return True
        except Exception as e:
            _logger.warning("transition 执行失败: %s", e)
            return False

    def next_states(self, state: Optional[str] = None) -> List[str]:
        """当前状态可迁移到的状态列表。"""
        st = state or self._current_state
        return list(self.transitions.get(st, []))

    # ---------- 报告 ----------
    def get_arbitration_report(self) -> Dict[str, Any]:
        """调度仲裁激活报告：候选 / 当前状态 / 仲裁统计 / 迁移违规。"""
        return {
            "enabled": self.enabled, "ok": self.ok,
            "failed_reason": self.failed_reason,
            "candidates": dict(self.candidates),
            "current_state": self._current_state,
            "next_states": self.next_states(),
            "arbitration_stats": dict(self._arbitration_stats),
            "transition_violations": self._transition_violations,
        }

    # ---------- 工具 ----------
    @staticmethod
    def _default_transitions() -> Dict[str, List[str]]:
        """默认调度状态机迁移表（idle/train/service/defer/switch）。"""
        return {
            "idle": ["train", "service", "defer"],
            "train": ["idle", "service", "switch"],
            "service": ["idle", "train", "defer"],
            "defer": ["idle", "service"],
            "switch": ["idle", "train", "service"],
        }
