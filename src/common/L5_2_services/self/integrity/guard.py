# -*- coding: utf-8 -*-
"""
SelfIntegrityGuard — 自修改安全守卫

问题: 系统有 4 条自我修改通道，其中状态自改通道 (46个文件写 H._state_vec)
      只有一段简单的 self_p 阻尼作为唯一守卫。

      这不够。需要一个集中式安全层，在每次状态更新前检查:
      1. self_p 是否越界 (崩溃 < 0.05 或 膨胀 > 0.8)
      2. 变化率是否安全 (Δself_p/tick < 0.3)
      3. 熵是否可接受 (< 0.95)
      4. 一致性是否稳定 (> 0.1)

原则:
  - 守卫不阻止更新，而是钳制越界值
  - 记录所有钳制事件到日志
  - 连续 5 次钳制 → 触发安全模式 (回滚到上一个安全快照)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, Optional

import numpy as np

from ._types import IntegrityCheck, IntegrityStats

_logger = get_logger("self_integrity")


class SelfIntegrityGuard(BaseModule):
    """自修改安全守卫 — 集中式状态边界保护。

    用法 (在 train_step 或任何修改 H._state_vec 的代码前):
      guard = get_self_integrity_guard()
      check = guard.pre_check(H)
      if not check.passed:
          H._state_vec = guard.last_safe_state  # 回滚
      # ... 执行修改 ...
      guard.post_check(H, check.self_p)
    """

    # ── 安全边界 ──
    SELF_P_MIN = 0.03       # 低于此 → 认知崩溃
    SELF_P_MAX = 0.80       # 高于此 → 自我膨胀失控
    SELF_P_TARGET = (0.30, 0.70)  # 理想区间

    DELTA_MAX_PER_TICK = 0.30   # 单轮最大变化
    ENTROPY_MAX = 0.95          # 最大熵 (高于此 → 完全混乱)
    COHERENCE_MIN = 0.10        # 最低一致性
    NORM_TOLERANCE = 1e-8       # 范数容差

    MAX_CONSECUTIVE_VIOLATIONS = 5  # 触发安全模式

    def __init__(self):
        self.stats = IntegrityStats()
        self._prev_self_p: float = 0.5
        self.last_safe_state: Optional[np.ndarray] = None

    def pre_check(self, H) -> IntegrityCheck:
        """修改前检查 — 返回 IntegrityCheck 结果。

        如果有问题，调用方应使用 self.last_safe_state 回滚。
        """
        check = IntegrityCheck()
        self.stats.total_checks += 1

        try:
            psi = H._state_vec.copy()
            nrm = np.linalg.norm(psi)

            # 1. 范数检查
            if nrm < self.NORM_TOLERANCE:
                check.norm_ok = False
                check.action = "clamp_norm"
                check.detail = f"范数过小: {nrm:.2e}"
                self.stats.clamps_norm += 1
                check.passed = False
                return check

            # 2. self_p 检查
            probs = np.abs(psi) ** 2
            sp = float(probs[0])

            if sp < self.SELF_P_MIN:
                # 认知崩溃 → 注入最小自我分量
                psi[0] = complex(self.SELF_P_MIN ** 0.5, 0)
                psi = psi / np.linalg.norm(psi)
                H._state_vec = psi
                sp = self.SELF_P_MIN
                check.self_p_clamped = True
                check.action = "clamp_self_p_low"
                check.detail = f"self_p={sp:.4f} < min={self.SELF_P_MIN}"
                self.stats.clamps_self_p_low += 1
                check.passed = False

            elif sp > self.SELF_P_MAX:
                # 自我膨胀 → 压缩
                psi[0] = psi[0] * 0.5  # 激进压缩
                psi = psi / np.linalg.norm(psi)
                H._state_vec = psi
                sp = float(np.abs(psi[0]) ** 2)
                check.self_p_clamped = True
                check.action = "clamp_self_p_high"
                check.detail = f"self_p={sp:.4f} > max={self.SELF_P_MAX}"
                self.stats.clamps_self_p_high += 1
                check.passed = False

            check.self_p = sp

            # 3. 变化率检查
            delta = abs(sp - self._prev_self_p)
            check.delta_self_p = delta
            if delta > self.DELTA_MAX_PER_TICK and self._prev_self_p > 0:
                check.delta_ok = False
                check.detail = (check.detail +
                               f" delta={delta:.3f} > max={self.DELTA_MAX_PER_TICK}")
                self.stats.clamps_delta += 1
                check.passed = False

            # 4. 熵检查
            try:
                ent = H.entropy() if hasattr(H, 'entropy') else 0.3
            except Exception:
                ent = 0.3
            check.entropy = ent
            if ent > self.ENTROPY_MAX:
                check.entropy_ok = False
                check.action = "clamp_entropy"
                check.detail = (check.detail + f" entropy={ent:.3f} > max={self.ENTROPY_MAX}")
                self.stats.clamps_entropy += 1
                check.passed = False

            # 5. 一致性检查
            try:
                coh = H.coherence() if hasattr(H, 'coherence') else 0.7
            except Exception:
                coh = 0.7
            check.coherence = coh
            if coh < self.COHERENCE_MIN:
                check.coherence_ok = False
                check.detail = (check.detail +
                               f" coherence={coh:.3f} < min={self.COHERENCE_MIN}")
                check.passed = False

            # ── 安全模式触发 ──
            if not check.passed:
                self.stats.consecutive_violations += 1

                if self.stats.consecutive_violations >= self.MAX_CONSECUTIVE_VIOLATIONS:
                    check.action = "safe_mode"
                    check.detail += " | SAFE_MODE: 回滚到安全快照"
                    self.stats.safe_mode_triggers += 1
                    self.stats.consecutive_violations = 0

                    if self.last_safe_state is not None:
                        H._state_vec = self.last_safe_state.copy()

                    _logger.critical(
                        "[IntegrityGuard] 🛡️ 安全模式触发! "
                        "连续 %d 次越界, self_p=%.4f 熵=%.3f 一致性=%.3f",
                        self.MAX_CONSECUTIVE_VIOLATIONS, sp, ent, coh,
                    )
            else:
                self.stats.consecutive_violations = 0

            return check

        except Exception as e:
            check.passed = False
            check.action = "error"
            check.detail = str(e)[:100]
            return check

    def post_check(self, H, self_p_before: float):
        """修改后检查 — 更新历史快照"""
        self._prev_self_p = self_p_before

        # 保存安全快照 (每 10 轮)
        if self.stats.total_checks % 10 == 0:
            try:
                self.last_safe_state = H._state_vec.copy()
            except Exception as e:
                _logger.debug("post_check 操作失败: %s", e)

    def save_snapshot(self, H):
        """手动保存安全快照"""
        try:
            self.last_safe_state = H._state_vec.copy()
            self.stats.last_snapshot = {
                "self_p": float(np.abs(H._state_vec[0]) ** 2),
                "entropy": H.entropy() if hasattr(H, 'entropy') else 0,
                "step": self.stats.total_checks,
            }
        except Exception as e:
            _logger.debug("save_snapshot 操作失败: %s", e)

    def get_status(self) -> Dict[str, Any]:
        return {
            "total_checks": self.stats.total_checks,
            "violations": {
                "self_p_high": self.stats.clamps_self_p_high,
                "self_p_low": self.stats.clamps_self_p_low,
                "entropy": self.stats.clamps_entropy,
                "delta": self.stats.clamps_delta,
                "norm": self.stats.clamps_norm,
            },
            "consecutive_violations": self.stats.consecutive_violations,
            "safe_mode_triggers": self.stats.safe_mode_triggers,
            "last_snapshot": self.stats.last_snapshot,
        }


# ── 全局单例 ──

_guard_instance: Optional[SelfIntegrityGuard] = None


def get_self_integrity_guard() -> SelfIntegrityGuard:
    global _guard_instance
    if _guard_instance is None:
        _guard_instance = SelfIntegrityGuard()
    return _guard_instance


__all__ = [
    "SelfIntegrityGuard",
    "IntegrityCheck",
    "IntegrityStats",
    "get_self_integrity_guard",
]


# ══════════════════════════════════════════════════════════════
#  使用示例 (应插入到 train_step 中):
#
#  from common.L5_2_services.self.integrity.guard import get_self_integrity_guard
#
#  guard = get_self_integrity_guard()
#  check = guard.pre_check(self.H)
#
#  if check.action == "safe_mode":
#      # 安全模式: 回滚到安全快照, 跳过本轮训练
#      _logger.warning("跳过训练: 安全模式激活")
#      return {"loss": 0, "self_p": check.self_p, "safe_mode": True}
#
#  # ... 执行正常训练 ...
#
#  guard.post_check(self.H, check.self_p)
# ══════════════════════════════════════════════════════════════
