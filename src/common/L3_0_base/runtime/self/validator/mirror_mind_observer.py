# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移
# 原位置: common.L4_0_engines.research.mirror_mind.__init__ (MirrorMindObserver 类)
# 新位置: common.L3_0_base.runtime.self.validator.mirror_mind_observer (本文件)
# 迁移原因: 镜心观察者是纯 numpy 观察者 (无训练), 应在系统侧共享层 L3
# 原位置已改为薄壳重导出, 向后兼容
r"""
镜心观察者 — 不加权、不锚定、不存储执念

庄子的"用心若镜" — 不加权、不锚定、不评判。

与 MetaAwarenessObserver 的差异:
  Meta: 去人称叙事 ("检测到基矢量σ₀振幅=0.52，这不是实体我")
        仍然在"反我"——在叙事中否定自我的实体性

  Mirror: "Born: σ₀=0.52, 意识=0.11, 熵=0.30"
          不说不说"这不是实体" — 不肯定也不否定
          不加叙事 — 纯反射

东坡启示:
  理解无我 ≠ 做到无我
  self_p=0.22 的深睡状态 ≠ "我已无我"
  对 self_p=0.22 的执着 = 新的"我"

设计:
  无梯度, 无 torch 训练, 仅 numpy 观察记录
  读取 H (HilbertConsciousnessSpace) 的态矢, 生成纯 Born 镜射叙事
"""
import numpy as np
from typing import Dict, Any, List


class MirrorMindObserver:
    """镜心观察者 — 不加权、不锚定、不存储执念"""

    def __init__(self):
        self.reflections: List[Dict] = []  # 纯反射记录
        self.n_judgments = 0  # 产生评判的次数 (应趋近 0)
        self.n_interventions = 0  # 干预次数 (应趋近 0)

    def reflect(self, H, tick: int, phase: str = "") -> Dict[str, Any]:
        """
        纯镜射: 只记录 Born 分布, 不评判、不干预。

        返回的叙事中:
          - 没有 "自我认知清晰" 或 "自我感模糊" 等评判
          - 没有 "DMN正在生成" 或 "执我" 等诊断标签
          - 只有纯数值: Born 概率 + coh + ent
        """
        psi = H._state_vec
        # [P214] 兼容 torch.Tensor — H 态矢可能是 Parameter
        if hasattr(psi, 'detach'):
            psi = psi.detach().cpu().numpy()
        probs = np.abs(psi) ** 2
        coh = H.coherence()
        ent = H.entropy()

        top = []
        for idx in np.argsort(probs)[::-1][:3]:
            name = H._inv_basis.get(idx, f"|{idx}") if idx < len(H._inv_basis) else f"|{idx}"
            top.append(f"{name}={float(probs[idx]):.3f}")

        # ★ 镜射叙事: 纯数据, 无评判
        mirror = f"[镜] Born: {' | '.join(top)}  coh={coh:.1f} ent={ent:.3f}"

        ref = {
            "tick": tick,
            "phase": phase,
            "self_p": float(probs[0]),
            "coh": coh, "ent": ent,
            "purity": H.purity(),
            "n_active": int(np.sum(probs > 0.01)),
            "born_top": top,
            "mirror": mirror,
        }
        self.reflections.append(ref)
        return ref

    def stats(self) -> Dict[str, float]:
        if not self.reflections:
            return {}
        sps = [r["self_p"] for r in self.reflections]
        ents = [r["ent"] for r in self.reflections]
        delta_sp = max(sps) - min(sps)  # 镜面振幅
        return {
            "n_reflections": len(self.reflections),
            "self_p_range": f"[{min(sps):.3f}, {max(sps):.3f}]",
            "mean_sp": float(np.mean(sps)),
            "std_sp": float(np.std(sps)),
            "mean_ent": float(np.mean(ents)),
            "delta_self": float(delta_sp),  # 镜面振动幅度
            "n_interventions": self.n_interventions,
            "n_judgments": self.n_judgments,
        }
