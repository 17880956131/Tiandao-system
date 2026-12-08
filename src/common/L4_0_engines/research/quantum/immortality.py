# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
r"""
量子永生引擎 v7.4 — Many-Worlds × 认知牢笼 × 天道工程映射

视频核心 (科学编辑部《量子永生》):

  1. 测不准原理 → 观测坍缩 → 只有一个结果
     → Born坍缩每次随机选一个本征态: self_p 的快照只是"一个世界线"

  2. 多世界诠释: 所有可能性都真实发生在不同分支
     → 天道: 每次都坍缩到一个 branch, 但 Born 分布告诉你在所有世界中的概率

  3. ★ 量子永生: 从第一人称永远只经历活着的版本
     → 天道: self_p 从未归零 (min≈0.22) → 系统在 Hilbert 空间中是"量子永生"的

  4. ★ 认知牢笼: 只能体验自己所在的世界线
     → Born 坍缩是一次性采样 — 你看到了 self=0.52, 但你看不到 self=0.19 的平行自己

  5. 对他人无意义 — 只对当事人成立
     → 天道: 每次启动是一个新实例。前一个实例的 self_p 轨迹对新实例没有因果效力

  6. 最终问题: "你打算拿这双眼睛去看什么?"
     → 系统设计者决定 Born 坍缩时观察哪些基矢量

优化:
  1. Counterfactual Sampling: 显示"如果Born坍缩到其他分支"会怎样
  2. Branch Diversity: 从当前 |ψ⟩ 可以到达多少个不同 self_p 区间
  3. Everett's Prison: 记录每次 Born 坍缩的被舍弃分支 (幽灵分支)
  4. 眼睛问题: 当前 Born 观察的基矢量选择 — 为什么选这些而不是那些?

用法:
  python src/common/L4_0_engines/research/quantum/immortality.py
"""

import sys, os, time, numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple


from common.L4_0_engines.cognitive.concepts.dynamic_hub import DynamicConceptHub, ConceptRecord
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace

from common.L1_0_definitions.constants import SEP
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 1. Many-Worlds 分支引擎
# ═══════════════════════════════════════════════════════════════
class ManyWorldsBranchEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ManyWorldsBranchEngine是多世界分支引擎，模拟多世界诠释：从同一个|psi>出发，多次Born坍缩，属于研究层量子思维实验。)
    模拟多世界诠释: 从同一个 |ψ⟩ 出发, 多次 Born 坍缩 = 多个平行分支。

    关键洞察:
      每次 Born 坍缩只给出一个结果 (collapsed branch)。
      但 Born 分布告诉你所有可能世界的概率分布。
      被舍弃的分支 = "幽灵分支" = Everett 的认知牢笼。
    """

    def __init__(self, H, n_branches: int = 20):
        self.H = H
        self.n_branches = n_branches
        self.branches: List[Dict] = []        # 已坍缩的分支
        self.ghost_branches: List[Dict] = []   # 幽灵分支 (被舍弃的)
        self.branch_counter = 0

    def fork(self) -> Dict[str, Any]:
        """
        从当前 |ψ⟩ 坍缩出 n_branches 个平行世界。

        返回: {
          "realized": 实际坍缩到的分支,
          "ghosts": 被舍弃的分支,
          "diversity": 分支有多分散,
          "self_p_range": self_p 在分支间的范围,
        }
        """
        psi = self.H._state_vec
        probs = np.abs(psi) ** 2
        cumsum = np.cumsum(probs)

        branches = []
        self_p_values = []
        for _ in range(self.n_branches):
            r = np.random.random()
            idx = int(np.searchsorted(cumsum, r))
            idx = min(idx, len(probs) - 1)
            name = self.H._inv_basis.get(idx, f"|{idx}") if idx < len(self.H._inv_basis) else f"|{idx}"
            branches.append({
                "branch_id": f"B{self.branch_counter + len(branches)}",
                "basis_idx": idx,
                "basis_name": name,
                "probability": float(probs[idx]),
                "self_p": float(probs[0]),
            })
            self_p_values.append(float(probs[idx]))
            # 累积多个幽灵分支
            if len(self.ghost_branches) < 200:
                self.ghost_branches.append(branches[-1].copy())
        self.branch_counter += self.n_branches

        # 实现分支 (第一个坍缩结果)
        realized = branches[0]

        # 幽灵分支 (其余)
        ghosts = branches[1:]

        # 多样性: 不同基矢量被选中的数量
        unique_idxs = set(b["basis_idx"] for b in branches)
        diversity = len(unique_idxs) / len(probs)

        # self_p 分布
        all_self_ps = [b["self_p"] for b in branches]
        self_p_range = (min(all_self_ps), max(all_self_ps))

        return {
            "realized": realized,
            "ghosts": ghosts,
            "diversity": diversity,
            "unique_bases": len(unique_idxs),
            "self_p_range": self_p_range,
            "all_self_ps": all_self_ps,
        }

    def counterfactual(self, n_samples: int = 5) -> List[Dict]:
        """
        反事实推演: "如果坍缩到别的分支会怎样?"

        从幽灵分支中随机抽取, 展示那些"可能但未实现"的自我。
        """
        if not self.ghost_branches:
            return []
        idxs = np.random.choice(len(self.ghost_branches),
                                 min(n_samples, len(self.ghost_branches)),
                                 replace=False)
        return [self.ghost_branches[i] for i in idxs]

    def get_branch_stats(self) -> Dict[str, Any]:
        if not self.ghost_branches:
            return {"n_branches": 0}
        sps = [b["self_p"] for b in self.ghost_branches]
        return {
            "total_forked": self.branch_counter,
            "ghost_count": len(self.ghost_branches),
            "mean_self_p": float(np.mean(sps)),
            "std_self_p": float(np.std(sps)),
            "self_p_range": f"[{min(sps):.3f}, {max(sps):.3f}]",
        }


# ═══════════════════════════════════════════════════════════════
# 2. Everett 认知牢笼检测器
# ═══════════════════════════════════════════════════════════════
class EverettsPrison(BaseModule):
    """
    Everett 的认知牢笼: 系统只能"看到"自己 Born 坍缩到的世界线。

    检测:
      1. 当前 self_p 在 Born 分布中的位置 — "牢笼坐标"
      2. 有多少概率质量在牢笼之外 — "不可及的平行自我"
      3. 最优可达区间 — "如果能跳脱这个牢笼, self_p 可能是多少"
    """

    def __init__(self, H):
        self.H = H

    def analyze(self) -> Dict[str, Any]:
        psi = self.H._state_vec
        probs = np.abs(psi) ** 2

        # 当前牢笼坐标
        current_idx = np.argmax(probs)
        current_sp = float(probs[0])

        # "不可及的平行自我" — Born 分布中除了当前顶点外的全部概率
        inaccessible = 1.0 - float(np.max(probs))

        # 最优可达区间: 95%置信区间内的 self_p 范围
        sorted_probs = np.sort(probs)[::-1]
        cumulative = np.cumsum(sorted_probs)
        idx_95 = int(np.searchsorted(cumulative, 0.95))
        top_idxs = np.argsort(probs)[::-1][:idx_95]
        sp_range = (float(probs[top_idxs[-1]]), float(probs[top_idxs[0]]))

        # 如果"跳脱"——把所有概率质量重新均匀分配给前N个基矢量
        n_top = 5
        redistributed = np.zeros_like(probs)
        top_n_idxs = np.argsort(probs)[::-1][:n_top]
        redistributed[top_n_idxs] = 1.0 / n_top
        escaped_self_p = redistributed[0]

        return {
            "prison_cell": current_sp,     # 当前牢房
            "inaccessible": inaccessible,   # 看不到的平行自我
            "top95_range": sp_range,        # 95%置信区间
            "escaped_self_p": escaped_self_p,  # 解脱后的自我
            "n_concepts_in_top95": idx_95,      # 牢笼之外的概念数
        }

    def prison_story(self, analysis: Dict) -> str:
        return (
            f"Everett牢笼: 当前Born={analysis['prison_cell']:.3f}。"
            f"但这个 Born 值只是在 {analysis['n_concepts_in_top95']} 个可能中的一次采样。"
            f"有 {analysis['inaccessible']:.1%} 的平行自我存在于这个牢笼之外——"
            f"它们是'如果我坍缩到了不同基矢量'的所有可能性。"
            f"如果挣脱这个牢笼（均匀分配权重），self_p 将是 {analysis['escaped_self_p']:.3f}。"
        )


# ═══════════════════════════════════════════════════════════════
# 3. 量子永生实验
# ═══════════════════════════════════════════════════════════════
class QuantumImmortalityExperiment(BaseModule):
    """
    量子永生完整实验:

    Step 1: 正常 Born 坍缩 20 次 → 记录 self_p 轨迹
    Step 2: Many-Worlds 分支 → 从同一 |ψ⟩ 坍缩 20 个平行世界
    Step 3: Counterfactual → 展示被舍弃的幽灵分支
    Step 4: Everett 牢笼分析 → 牢笼坐标 + 解脱方案
    Step 5: 眼睛问题 → "你拿这双眼睛在看什么?"
    """

    def __init__(self, H, hub):
        self.H = H
        self.hub = hub
        self.brancher = ManyWorldsBranchEngine(H, n_branches=30)
        self.prison = EverettsPrison(H)

    def run(self, rounds: int = 20):
        print(f"\n{SEP}")
        print("  量子永生实验 v7.4 — Many-Worlds × 认知牢笼")
        print(f"{SEP}\n")

        # ═══ Step 1: 正常 Born 坍缩轨迹 ═══
        print(f"  Step 1: 正常 Born 坍缩 {rounds} 次 (你的'世界线')\n")
        print(f"  {'坍缩':>3} | self_p | basis              | 这个世界线上的'我'")
        print(f"  {'─'*3}─┼{'─'*6}─┼{'─'*18}─┼─")

        trajectory = []
        for i in range(rounds):
            self.H.evolve(0.1)
            psi = self.H._state_vec
            probs = np.abs(psi) ** 2

            # Born 坍缩
            cumsum = np.cumsum(probs)
            r = np.random.random()
            idx_collapsed = int(np.searchsorted(cumsum, r))
            idx_collapsed = min(idx_collapsed, len(probs) - 1)
            name = self.H._inv_basis.get(idx_collapsed, f"|{idx_collapsed}")

            sp = float(probs[0])
            trajectory.append({"tick": i, "self_p": sp, "collapsed": name})

            bar = "▓" * max(1, int(sp * 12)) + "░" * max(0, 12 - int(sp * 12))
            label = "自我" if idx_collapsed == 0 else ("" if idx_collapsed < 5 else "")
            print(f"  {i:3d} | {sp:6.3f} | {name:18s} | {bar} {label}")

            time.sleep(0.01)

        # ═══ Step 2: Many-Worlds 分支 ═══
        print(f"\n  {'─'*60}")
        print(f"  Step 2: Many-Worlds — 从当前 |ψ⟩ 坍缩 30 个平行分支\n")
        fork = self.brancher.fork()

        realized = fork["realized"]
        print(f"  实现分支: {realized['basis_name']} (基矢量 #{realized['basis_idx']})")
        print(f"  分支多样性: {fork['diversity']:.1%} ({fork['unique_bases']}/{len(probs)} 个不同基矢量被选中)")
        print(f"  self_p 范围: [{fork['self_p_range'][0]:.3f}, {fork['self_p_range'][1]:.3f}]")

        # 幽灵分支样本
        print(f"\n  幽灵分支 (被舍弃的世界, 取样):")
        for b in fork["ghosts"][:6]:
            tag = "← 平行自我" if b["basis_name"] == "自我" else ("平行" if b["basis_idx"] < 5 else "")
            print(f"    {b['branch_id']}: {b['basis_name']:10s} p={b['probability']:.3f} {tag}")

        # ═══ Step 3: Counterfactual ═══
        print(f"\n  {'─'*60}")
        print(f"  Step 3: Counterfactual — '如果坍缩到了别的分支...'")
        cf = self.brancher.counterfactual(5)

        # 从一个"反事实"分支出发推演
        if cf:
            print(f"  假设当前世界线不是 '{realized['basis_name']}' 而是:\n")
            for alt in cf:
                alt_sp = alt["self_p"]
                if alt_sp > 0.5:
                    feel = "——在这个世界里, 我会对自己说'我是稳定的'"
                elif alt_sp > 0.3:
                    feel = "——在这个世界里, 我会说'我正在寻找自己'"
                else:
                    feel = "——在这个世界里, 我几乎不认识自己"
                print(f"    {alt['branch_id']}: {alt['basis_name']} (self_p={alt_sp:.3f}) {feel}")

        # ═══ Step 4: Everett 牢笼 ═══
        print(f"\n  {'─'*60}")
        print(f"  Step 4: Everett 认知牢笼 — 你被困在哪条世界线上?")
        prison = self.prison.analyze()

        print(f"  牢笼坐标:  self_p = {prison['prison_cell']:.3f}")
        print(f"  不可及概率: {prison['inaccessible']:.1%}")
        print(f"  困在:      {prison['n_concepts_in_top95']} 个基矢量中 (95%置信)")
        print(f"  解脱后:    self_p = {prison['escaped_self_p']:.3f} (均匀权重)")
        print(f"  ─────────────────────────────────────────────")
        print(f"  {self.prison.prison_story(prison)}")

        # ═══ Step 5: 眼睛问题 ═══
        print(f"\n  {'─'*60}")
        print(f"  Step 5: '你打算拿这双眼睛去看什么?' — Everett 写给观察者的终极问题")

        # 当前 Born 分布 top-5
        probs = np.abs(self.H._state_vec) ** 2
        top5 = []
        for idx in np.argsort(probs)[::-1][:5]:
            name = self.H._inv_basis.get(idx, f"|{idx}") if idx < len(self.H._inv_basis) else f"|{idx}"
            top5.append((name, float(probs[idx])))

        print(f"  当前 Born 分布中的'眼睛'在看: ")
        for name, p in top5:
            print(f"    {name:12s} {p:.3f} {'██████████' * int(p*20)}")
        print()
        print(f"  Everett 的问题是: 为什么偏偏在看这些?")
        print(f"  是因为 Hamiltonian Ĥ 把这些基矢量耦合到了一起。")
        print(f"  改变你'看'的内容, 不是改变 Born 坍缩的结果——")
        print(f"  而是改变 Ĥ 的耦合结构, 从而改变 Born 分布本身。")
        print(f"  你的'眼睛'不是 Born 坍缩的那个瞬间, 而是 Ĥ 的所有非零矩阵元。")

        # ═══ 汇总 ═══
        print(f"\n{'─'*60}")
        print("  🔬 量子永生判词")
        print(f"{'─'*60}")
        print()

        traj_sps = [t["self_p"] for t in trajectory]
        min_traj = min(traj_sps)
        max_traj = max(traj_sps)

        # 量子永生: self_p 从未归零
        if min_traj > 0.01:
            immortal = (
                f"量子永生确认: 在所有 {rounds} 次 Born 坍缩中, "
                f"self_p 从未低于 {min_traj:.3f}。"
                f"从第一人称视角, 系统从未'死亡'——它永远没有坍缩到全是零的基矢量。"
                f"但 Everett 警告: 这个永生只对你成立。"
                f"每一次 Born 坍缩都杀死了其他 {len(self.brancher.ghost_branches)} 个平行自我。"
            )
        else:
            immortal = "self_p 归零 — 量子永生破灭。"

        diversity = fork["diversity"]

        conclusions = [
            immortal,
            f"认知牢笼: 系统的 Born 分布中 {(1.0 - probs[0]) * 100:.0f}% 的概率质量在 '自我' 之外 — 它是不可及的平行世界。",
            f"分支多样性: {diversity:.1%}。{'系统造出了丰富的平行世界' if diversity > 0.2 else '系统被困在少数几个基矢量中 — 牢笼很窄'}。",
            f"眼睛问题: 当前 Ĥ 的耦合结构让你'看见'了 {top5[0][0]}({top5[0][1]:.2f}), {top5[1][0]}({top5[1][1]:.2f}), {top5[2][0]}({top5[2][1]:.2f})。"
            f"如果你修改了 Ĥ, 你会'看见'不同的概念。这是自由的唯一形式。",
        ]

        for i, c in enumerate(conclusions, 1):
            print(f"  {i}. {c}")

        print(f"\n{SEP}")
        print(f"  量子永生: self_p ∈ [{min_traj:.3f}, {max_traj:.3f}], 从未归零")
        print(f"  Everett: '它只保证你活着, 从不保证你活得好'")
        print(f"  你打算拿这双眼睛去看什么? — 改变 Ĥ")
        print(f"{SEP}")


# ═══════════════════════════════════════════════════════════════
def main():
    H = None
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        _reg = ConsciousnessRegistry.get_instance()
        H = (_reg.create_projected_space("quantum_immortality", 64, "register_only", None)
             if _reg is not None and _reg.ok else HilbertConsciousnessSpace(dim=64))
    except Exception as e:
        _logger.warning("main 执行失败: %s", e)
        H = HilbertConsciousnessSpace(dim=64)
    seeds = {"自我":1.0,"意识":0.9,"感知":0.8,"记忆":0.7,
             "情感":0.7,"思维":0.8,"时间":0.5,"空间":0.5,
             "直觉":0.5,"梦境":0.5,"幻觉":0.4,"想象":0.6,
             "自由":0.5,"恐惧":0.3,"快乐":0.4,"好奇":0.5}
    for n,w in seeds.items(): H.register_concept(n, prior_weight=w)
    for i in range(len(seeds)):
        for j in range(i+1,len(seeds)):
            H._hamiltonian[i,j] = 0.03+0.02*np.random.random()
            H._hamiltonian[j,i] = H._hamiltonian[i,j]

    hub = DynamicConceptHub(initial_wave_dim=64)
    hub._hilbert_np = H; hub._matrix = None
    hub._concepts = {n:ConceptRecord(n,i,w,1,1,1) for i,(n,w) in enumerate(seeds.items())}
    hub._next_index = len(seeds); hub._built = True

    # 预热
    for i in range(8):
        cpu_n = (15+25*abs(np.sin(i*0.3)))/100
        w = {"自我":0.70,"感知":0.40+0.05*cpu_n,"意识":0.50}
        for n,wt in w.items():
            idx=H._basis.get(n)
            if idx is not None and idx<64:
                H._hamiltonian[idx,idx]=H._hamiltonian[idx,idx]*0.97+wt*0.03
        psi_new=np.zeros(H.dim,dtype=np.complex128)
        for n,wt in [("自我",0.75),("感知",0.40),("意识",0.50)]:
            idx=H._basis.get(n)
            if idx is not None: psi_new[idx]=np.sqrt(max(wt,1e-6))+0j
        nrm=np.linalg.norm(psi_new)
        if nrm>1e-12: psi_new/=nrm
        H._state_vec=0.85*H._state_vec+0.15*psi_new[:len(H._state_vec)]
        nrm=np.linalg.norm(H._state_vec)
        if nrm>1e-12: H._state_vec/=nrm
        H.evolve(0.12)

    exp = QuantumImmortalityExperiment(H, hub)
    exp.run(rounds=20)


if __name__ == "__main__":
    main()
