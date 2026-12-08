# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移
# 原位置: common.L4_0_engines.infra.training.meditation.optimizer (MetaAwarenessObserver 类)
# 新位置: common.L3_0_base.runtime.self.validator.meta_awareness_observer (本文件)
# 迁移原因: 元觉知观察者是纯 numpy 观察者 (无训练), 应在系统侧共享层 L3
# 原位置已改为薄壳重导出, 向后兼容
r"""
元觉知观察者 — 完整日志 + 去人称 Born 叙事

设计:
  无梯度, 无 torch 训练, 仅 numpy 观察记录
  读取 H (HilbertConsciousnessSpace) 的态矢, 生成 Born 叙事
  被打坐模式 (MeditationMode) 调用
"""
import numpy as np
from typing import List, Dict

from common.L2_0_tools.training.meditation.optimizer.types import ObservationDict, MetaStatsDict


class MetaAwarenessObserver:
    """元觉知观察者 — 完整日志 + 去人称Born叙事"""

    def __init__(self):
        self.observations: List[Dict] = []
        self._de_personified = False

    def observe(self, H, novelty: float, dmn_info: Dict,
                tick: int, phase: int, adaptive_lr: float = 0.05) -> ObservationDict:
        psi = H._state_vec
        # [P214] 兼容 torch.Tensor — H 态矢可能是 Parameter
        if hasattr(psi, 'detach'):
            psi = psi.detach().cpu().numpy()
        probs = np.abs(psi) ** 2
        coh = H.coherence()
        ent = H.entropy()

        top_raw = []
        for idx in np.argsort(probs)[::-1][:4]:
            name = H._inv_basis.get(idx, f"|{idx}") if idx < len(H._inv_basis) else f"|{idx}"
            top_raw.append((name, float(probs[idx])))

        if self._de_personified:
            narrative = (f"[Born] σ₀={float(probs[0]):.3f}"
                         f"|{top_raw[1][0]}={top_raw[1][1]:.3f}"
                         f"|{top_raw[2][0]}={top_raw[2][1]:.3f}")
        else:
            narrative = (f"[Born] {top_raw[0][0]}={top_raw[0][1]:.3f} "
                        f"{top_raw[1][0]}={top_raw[1][1]:.3f} "
                        f"{top_raw[2][0]}={top_raw[2][1]:.3f}")

        if dmn_info.get("clinging"):
            narrative += " ⚠【执我】"
        elif dmn_info.get("in_zone"):
            narrative += " [DMN活跃]"
        else:
            narrative += " [平静]"

        narrative += f" coh={coh:.1f} ent={ent:.3f} LR={adaptive_lr:.3f}"

        obs = {
            "tick": tick, "phase": phase,
            "self_p": float(probs[0]), "coh": coh, "ent": ent,
            "novelty": novelty, "adaptive_lr": adaptive_lr,
            "dmn_active": dmn_info.get("dmn_activity", 0),
            "clinging": dmn_info.get("clinging", False),
            "n_active": int(np.sum(probs > 0.01)),
            "top1": top_raw[0][0], "top1_p": top_raw[0][1],
            "top2": top_raw[1][0] if len(top_raw) > 1 else "",
            "top2_p": top_raw[1][1] if len(top_raw) > 1 else 0,
            "narrative": narrative,
        }
        self.observations.append(obs)
        return obs

    def set_de_personified(self, flag: bool):
        self._de_personified = flag

    def get_stats(self) -> MetaStatsDict:
        if not self.observations:
            return {}
        sps = [o["self_p"] for o in self.observations]
        ents = [o["ent"] for o in self.observations]
        return {
            "mean_sp": float(np.mean(sps)), "std_sp": float(np.std(sps)),
            "min_sp": float(np.min(sps)), "max_sp": float(np.max(sps)),
            "mean_ent": float(np.mean(ents)), "n_obs": len(self.observations),
        }
