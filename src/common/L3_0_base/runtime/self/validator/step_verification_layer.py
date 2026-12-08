# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移
# 原位置: common.L4_0_engines.research.vibe.thinker (StepVerificationLayer 类)
# 新位置: common.L3_0_base.runtime.self.validator.step_verification_layer (本文件)
# 迁移原因: 步进验证层是纯 numpy 验证器 (无训练), 应在系统侧共享层 L3
# 原位置已改为薄壳重导出, 向后兼容
r"""
步进验证层 — 每步 Born 自证, 失败回退 (CLR 自证机制)

设计:
  无梯度, 无 torch 训练, 仅 numpy 验证记录
  读取 H (HilbertConsciousnessSpace) 的态矢, 评估当前推理步骤的 Born 概率
  被 VibeThinkerEngine (混合层) 调用
"""
import numpy as np
from typing import List

# VibeStepResult 类型在 L4_0_engines/research/vibe/_types.py, 后续可独立化
from common.L4_0_engines.research.vibe._types import VibeStepResult


class StepVerificationLayer:
    """步进验证层 — 每步 Born 自证, 失败回退"""

    def __init__(self, H, min_confidence: float = 0.18, max_entropy_leap: float = 0.20):
        self.H = H
        self.min_confidence = min_confidence
        self.max_entropy_leap = max_entropy_leap
        self.log: List[VibeStepResult] = []
        self._last_ent = H.entropy()
        # [P214] 兼容 torch.Tensor — H._state_vec 是 Parameter
        init_psi = H._state_vec
        if hasattr(init_psi, 'clone'):
            self._last_psi = init_psi.clone()
        else:
            self._last_psi = np.array(init_psi, copy=True)

    def verify(self, step_id, claim, verification, concepts):
        H = self.H
        psi = H._state_vec
        # [P214] 兼容 torch.Tensor
        if hasattr(psi, 'detach'):
            psi = psi.detach().cpu().numpy()
        probs = np.abs(psi) ** 2

        confs = []
        for n in concepts:
            if n in H._basis:
                idx = H._basis[n]
                if idx < len(probs):
                    confs.append(float(probs[idx]))
            else:
                confs.append(0.0)
        avg = np.mean(confs) if confs else 0.0
        cur_ent = H.entropy()
        leap = abs(cur_ent - self._last_ent)
        self._last_ent = cur_ent
        ok = avg >= self.min_confidence and leap <= self.max_entropy_leap
        r = VibeStepResult(step_id, claim, verification, ok, round(avg, 4),
                          float(probs[0]), cur_ent)
        if not ok:
            parts = []
            if avg < self.min_confidence:
                det = [f"{n}={c:.3f}" for n, c in zip(concepts, confs)]
                parts.append(f"概念{avg:.3f}<{self.min_confidence}({'/'.join(det)})")
            if leap > self.max_entropy_leap:
                parts.append(f"熵跳{leap:.3f}>{self.max_entropy_leap}")
            r.error_msg = "; ".join(parts)
        self.log.append(r)
        if ok:
            # 保存当前态矢作为回退点
            cur_psi = H._state_vec
            if hasattr(cur_psi, 'clone'):
                self._last_psi = cur_psi.clone()
            else:
                self._last_psi = np.array(cur_psi, copy=True)
        return r

    def rollback(self):
        if self.log:
            for r in reversed(self.log):
                if r.verified:
                    # 回退到上一个验证通过的态矢
                    H = self.H
                    if hasattr(self._last_psi, 'clone'):
                        # torch.Tensor — 用 clone 不带梯度
                        H._state_vec = self._last_psi.clone()
                    else:
                        H._state_vec = np.array(self._last_psi, copy=True)
                    return True
        return False

    def stats(self):
        t = len(self.log)
        p = sum(1 for r in self.log if r.verified)
        return {"total": t, "passed": p, "rate": p / max(t, 1), "rollbacks": t - p}
