# -*- coding: utf-8 -*-
"""
胼胝体门控机制 — 信息传递的三层过滤

不是所有信息都要传到对侧，胼胝体有三层门控：

    输入门控 ──→ "这条信息对侧需要吗？"
                    ↓
    强度门控 ──→ "传多少过去？全部/摘要/仅关键特征？"
                    ↓
    时序门控 ──→ "什么时候传？现在/延迟/批量？"

门控的意义（参考 SYSTEM_TREE_ARCHITECTURE.md 3.3.5）:
- 减少通讯开销（不传无用信息）
- 保持各半球的独立性（不是完全同步）
- 保护每个模型的专长领域（不被对侧干扰）

用法:
    from common.L4_0_engines.modeling.corpus_callosum import GateController

    ctrl = GateController()
    if ctrl.input_gate(data, context):
        strength = ctrl.strength_gate(data, context)
        timing = ctrl.timing_gate(data, context)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)

# 时序门控返回值常量
TIMING_NOW = "now"        # 立即传递
TIMING_DELAYED = "delayed"  # 延迟传递
TIMING_BATCH = "batch"    # 批量传递

# 合法时序值
_VALID_TIMING = {TIMING_NOW, TIMING_DELAYED, TIMING_BATCH}

# 默认强度阈值
DEFAULT_STRENGTH_THRESHOLD = 0.5


class GateController(BaseModule):
    """三层门控控制器

    对每次跨半球的信息传递执行三层门控:

    1. 输入门控 input_gate(data, context) -> bool
       判断这条信息对侧是否需要。

    2. 强度门控 strength_gate(data, context) -> float
       判断传多少（0.0 ~ 1.0，1.0 表示全量传递）。

    3. 时序门控 timing_gate(data, context) -> str
       判断何时传，返回 "now" / "delayed" / "batch"。

    用法:
        ctrl = GateController()
        if ctrl.input_gate(data, ctx):
            strength = ctrl.strength_gate(data, ctx)
            if strength > 0.0:
                timing = ctrl.timing_gate(data, ctx)
                # 按 timing 决定立即/延迟/批量传递
    """

    def __init__(
        self,
        strength_threshold: float = DEFAULT_STRENGTH_THRESHOLD,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name="gate_controller", config=config or {})

        # 强度阈值：低于此值视为不传递
        self.strength_threshold: float = strength_threshold

        # 默认时序策略
        self._default_timing: str = TIMING_NOW

        # 门控统计
        self._stats: Dict[str, int] = {
            "input_passed": 0,
            "input_blocked": 0,
            "strength_zero": 0,
            "timing_now": 0,
            "timing_delayed": 0,
            "timing_batch": 0,
        }

    # ── 第一层：输入门控 ──────────────────────────────────────────

    def input_gate(self, data: Any, context: Optional[Dict[str, Any]] = None) -> bool:
        """输入门控 — 这条信息对侧需要吗？

        判断标准:
        - 数据非空
        - 上下文允许传递（未被显式禁止）

        Args:
            data: 待传递的数据
            context: 传递上下文（可含 "force_block"=True 强制阻断）

        Returns:
            True 表示允许传递
        """
        ctx = context or {}

        # 强制阻断
        if ctx.get("force_block", False):
            self._stats["input_blocked"] += 1
            logger.debug("[胼胝体门控] 输入门控：强制阻断")
            return False

        # 空数据阻断
        if data is None:
            self._stats["input_blocked"] += 1
            logger.debug("[胼胝体门控] 输入门控：空数据阻断")
            return False

        # 空容器阻断
        if isinstance(data, (dict, list, tuple, set)) and len(data) == 0:
            self._stats["input_blocked"] += 1
            logger.debug("[胼胝体门控] 输入门控：空容器阻断")
            return False

        self._stats["input_passed"] += 1
        return True

    # ── 第二层：强度门控 ──────────────────────────────────────────

    def strength_gate(
        self,
        data: Any,
        context: Optional[Dict[str, Any]] = None,
    ) -> float:
        """强度门控 — 传多少过去？

        返回值 0.0 ~ 1.0:
        - 1.0: 全量传递
        - 0.5: 半量传递（如摘要）
        - 0.0: 不传递

        判断标准:
        - 上下文 "strength" 显式指定则用之
        - 否则按数据规模推断（大数据降权）

        Args:
            data: 待传递的数据
            context: 传递上下文

        Returns:
            强度系数 0.0 ~ 1.0
        """
        ctx = context or {}

        # 显式指定强度
        if "strength" in ctx:
            strength = float(ctx["strength"])
            strength = max(0.0, min(1.0, strength))
            if strength < self.strength_threshold:
                self._stats["strength_zero"] += 1
            return strength

        # 按数据规模推断（大数据降权）
        size = _estimate_data_size(data)
        if size > 1024:
            # 大对象：摘要传递
            strength = 0.3
        elif size > 256:
            strength = 0.6
        else:
            strength = 1.0

        if strength < self.strength_threshold:
            self._stats["strength_zero"] += 1

        return strength

    # ── 第三层：时序门控 ──────────────────────────────────────────

    def timing_gate(
        self,
        data: Any,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """时序门控 — 何时传？

        返回值:
        - "now": 立即传递
        - "delayed": 延迟传递
        - "batch": 批量传递

        判断标准:
        - 上下文 "timing" 显式指定则用之
        - 优先级高（context["priority"] >= 1）→ "now"
        - 大对象 → "batch"
        - 默认 → "now"

        Args:
            data: 待传递的数据
            context: 传递上下文

        Returns:
            时序标签
        """
        ctx = context or {}

        # 显式指定时序
        if "timing" in ctx:
            timing = str(ctx["timing"])
            if timing not in _VALID_TIMING:
                logger.warning(
                    f"[胼胝体门控] 非法时序值 {timing}, 回退到 {self._default_timing}"
                )
                timing = self._default_timing
            self._record_timing(timing)
            return timing

        # 按优先级判断
        priority = ctx.get("priority", 2)
        if priority <= 1:
            # 紧急/高优先级：立即传递
            self._record_timing(TIMING_NOW)
            return TIMING_NOW

        # 按数据规模判断
        size = _estimate_data_size(data)
        if size > 1024:
            # 大对象：批量传递
            self._record_timing(TIMING_BATCH)
            return TIMING_BATCH

        # 默认立即传递
        self._record_timing(self._default_timing)
        return self._default_timing

    # ── 综合判断 ──────────────────────────────────────────

    def evaluate(
        self,
        data: Any,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """一次性执行三层门控

        Returns:
            {
                "passed": bool,           # 是否通过输入门控
                "strength": float,        # 强度系数
                "timing": str,            # 时序
                "should_transmit": bool,  # 最终是否应该传递
            }
        """
        ctx = context or {}
        passed = self.input_gate(data, ctx)
        if not passed:
            return {
                "passed": False,
                "strength": 0.0,
                "timing": TIMING_NOW,
                "should_transmit": False,
            }

        strength = self.strength_gate(data, ctx)
        timing = self.timing_gate(data, ctx)

        # 强度过低视为不传递
        should_transmit = strength >= self.strength_threshold

        return {
            "passed": True,
            "strength": strength,
            "timing": timing,
            "should_transmit": should_transmit,
        }

    # ── 配置 ──────────────────────────────────────────

    def set_default_timing(self, timing: str) -> None:
        """设置默认时序策略"""
        if timing not in _VALID_TIMING:
            raise ValueError(
                f"无效时序: {timing}, 必须为 {sorted(_VALID_TIMING)}"
            )
        self._default_timing = timing

    # ── 统计 ──────────────────────────────────────────

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def _record_timing(self, timing: str) -> None:
        """记录时序统计"""
        if timing == TIMING_NOW:
            self._stats["timing_now"] += 1
        elif timing == TIMING_DELAYED:
            self._stats["timing_delayed"] += 1
        elif timing == TIMING_BATCH:
            self._stats["timing_batch"] += 1

    def __repr__(self) -> str:
        return (
            f"GateController(threshold={self.strength_threshold}, "
            f"default_timing={self._default_timing})"
        )


# ── 辅助函数 ──────────────────────────────────────────


def _estimate_data_size(data: Any) -> int:
    """估算数据的"规模"

    用于门控判断。简单实现：
    - 字符串/字节：长度
    - dict/list/tuple/set：元素数
    - 其他：1

    Args:
        data: 任意数据

    Returns:
        规模估计值
    """
    if data is None:
        return 0
    if isinstance(data, (str, bytes)):
        return len(data)
    if isinstance(data, (dict, list, tuple, set)):
        return len(data)
    return 1
