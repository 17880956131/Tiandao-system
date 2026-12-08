# -*- coding: utf-8 -*-
r"""
[P211 机制三] Durable Control State — 混合循环状态持久化

灵感来源: loopx (长运行 agent 不靠聊天记忆, 用 durable control state 驱动循环)
  - run-once 是原子受控事务
  - 外层 Turn Loop Controller 决定唤醒/路由/修复/重计划/停止
  - 禁止在 run-once 内嵌 sleep/cron/recurring daemon

项目适配 (混合循环 = 推理即训练):
  当前问题: FSEAM 4 支柱状态散落在多个 mixin, 循环失败后状态丢失/不一致

  解决方案:
    1. 将 FSEAM 4 支柱状态持久化为 durable control state
    2. 每次循环是原子事务 (begin → execute → commit/rollback)
    3. 失败可回退到上一个 committed 状态
    4. 禁止在循环内嵌递归子循环 (避免状态冲突)

设计原则:
  - 动态激活 (不硬编码到 ensemble)
  - 优雅降级 (失败不崩溃, 回退到上一个状态)
  - 配置驱动 (事务隔离级别可配置)
"""

from __future__ import annotations

import json
import time
import copy
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ControlStateSnapshot:
    """[P211] 控制状态快照 — 一次原子事务的状态记录"""
    step: int                                       # 步数
    timestamp: float                               # 时间戳
    pillar_outputs: Dict[str, float] = field(default_factory=dict)  # FSEAM 4支柱输出
    consistency_losses: Dict[str, float] = field(default_factory=dict)  # 一致性损失
    deep_read_stats: Dict[str, Any] = field(default_factory=dict)  # 深度阅读统计
    cache_mode: str = "inference"                   # cache 模式
    vram_ratio: float = 0.0                         # 显存占用比
    status: str = "pending"                         # pending/committed/rolled_back
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外元数据


class DurableControlState:
    """[P211] 持久化控制状态管理器

    管理混合循环 (推理即训练) 的状态持久化

    用法:
        state = DurableControlState()

        # 每次循环开始
        state.begin_transaction(step=100)

        # 执行循环 (FSEAM cycle)
        try:
            result = ensemble.fseam_cycle(perception)
            state.record_pillar_outputs(result["pillar_outputs"])
            state.record_losses(result["consistency_losses"])
            state.commit()  # 提交事务
        except Exception as e:
            state.rollback()  # 回退到上一个 committed 状态
    """

    def __init__(self, max_history: int = 100,
                 persist_path: Optional[str] = None):
        """
        Args:
            max_history: 最多保存的历史状态数 (FIFO)
            persist_path: 持久化文件路径 (None=仅内存)
        """
        self._max_history = max_history
        self._history: List[ControlStateSnapshot] = []
        self._current: Optional[ControlStateSnapshot] = None
        self._persist_path = Path(persist_path) if persist_path else None

        # 统计
        self._stats = {
            "transactions_total": 0,
            "transactions_committed": 0,
            "transactions_rolled_back": 0,
            "snapshots_persisted": 0,
        }

        logger.info("[P211] DurableControlState 初始化 (max_history=%d, persist=%s)",
                    max_history, bool(persist_path))

    def begin_transaction(self, step: int, **metadata) -> bool:
        """[P211] 开始原子事务

        Args:
            step: 当前步数
            metadata: 额外元数据
        """
        self._current = ControlStateSnapshot(
            step=step,
            timestamp=time.time(),
            metadata=metadata,
        )
        self._stats["transactions_total"] += 1
        logger.debug("[P211] 事务开始: step=%d", step)
        return True

    def record_pillar_outputs(self, pillar_outputs: Dict[str, float]) -> bool:
        """记录 FSEAM 4 支柱输出"""
        if self._current is None:
            logger.warning("[P211] 无活动事务, record_pillar_outputs 忽略")
            return False
        self._current.pillar_outputs = dict(pillar_outputs)
        return True

    def record_losses(self, losses: Dict[str, float]) -> bool:
        """记录一致性损失"""
        if self._current is None:
            return False
        self._current.consistency_losses = dict(losses)
        return True

    def record_deep_read(self, deep_read_stats: Dict[str, Any]) -> bool:
        """记录深度阅读统计"""
        if self._current is None:
            return False
        self._current.deep_read_stats = dict(deep_read_stats)
        return True

    def record_cache_mode(self, mode: str) -> bool:
        """记录 cache 模式"""
        if self._current is None:
            return False
        self._current.cache_mode = mode
        return True

    def record_vram(self, ratio: float) -> bool:
        """记录显存占用比"""
        if self._current is None:
            return False
        self._current.vram_ratio = float(ratio)
        return True

    def commit(self) -> bool:
        """[P211] 提交事务 — 将当前状态加入历史

        Returns:
            bool: True 提交成功
        """
        if self._current is None:
            logger.warning("[P211] 无活动事务, commit 忽略")
            return False

        self._current.status = "committed"
        self._history.append(self._current)

        # FIFO 限制
        if len(self._history) > self._max_history:
            self._history.pop(0)

        # 统计
        self._stats["transactions_committed"] += 1

        # 持久化
        if self._persist_path is not None:
            self._persist_snapshot(self._current)

        logger.debug("[P211] 事务提交: step=%d, pillars=%s",
                      self._current.step,
                      {k: round(v, 3) for k, v in self._current.pillar_outputs.items()})

        self._current = None
        return True

    def rollback(self) -> bool:
        """[P211] 回退事务 — 丢弃当前状态, 恢复到上一个 committed

        Returns:
            bool: True 回退成功
        """
        if self._current is None:
            logger.warning("[P211] 无活动事务, rollback 忽略")
            return False

        self._current.status = "rolled_back"
        self._stats["transactions_rolled_back"] += 1

        logger.warning("[P211] 事务回退: step=%d", self._current.step)

        self._current = None
        return True

    def get_last_committed(self) -> Optional[ControlStateSnapshot]:
        """[P211] 获取上一个 committed 状态 (用于回退参考)"""
        for snap in reversed(self._history):
            if snap.status == "committed":
                return snap
        return None

    def get_history(self, last_n: int = 10) -> List[Dict[str, Any]]:
        """获取最近 N 个 committed 状态"""
        committed = [s for s in self._history if s.status == "committed"]
        result = []
        for snap in committed[-last_n:]:
            result.append({
                "step": snap.step,
                "timestamp": snap.timestamp,
                "pillar_outputs": snap.pillar_outputs,
                "consistency_losses": snap.consistency_losses,
                "cache_mode": snap.cache_mode,
                "vram_ratio": snap.vram_ratio,
                "status": snap.status,
            })
        return result

    def _persist_snapshot(self, snapshot: ControlStateSnapshot) -> bool:
        """持久化快照到文件"""
        try:
            if self._persist_path is None:
                return False
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "step": snapshot.step,
                "timestamp": snapshot.timestamp,
                "pillar_outputs": snapshot.pillar_outputs,
                "consistency_losses": snapshot.consistency_losses,
                "deep_read_stats": snapshot.deep_read_stats,
                "cache_mode": snapshot.cache_mode,
                "vram_ratio": snapshot.vram_ratio,
                "status": snapshot.status,
            }
            with open(self._persist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
            self._stats["snapshots_persisted"] += 1
            return True
        except Exception as e:
            logger.warning("[P211] 持久化快照失败: %s", e)
            return False

    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "history_size": len(self._history),
            "has_active_transaction": self._current is not None,
            "persist_enabled": self._persist_path is not None,
        }
