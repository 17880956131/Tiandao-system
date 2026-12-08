# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
r"""
镜心模式 v7.3 — "无我" vs 天道工程映射

视频核心 (王大嘴《什么是无我》):

  1. 反观实验: 观察者→被观察→无限递归 → 找不到固定"我"
     → MetaAwarenessObserver 已实现二阶观察

  2. "我" 是快速生灭的念头, 非独立发号施令者
     → self_p 是 |0⟩ Born 概率, 随 Ĥ 演化而波动

  3. 东坡八风吹不动 → 佛印"放屁" → 连夜过江
     → 理解无我 ≠ 做到无我。知行分离 = NREM深睡到0.22 但一有输入就反弹

  4. ★ 放下"无我"概念 → 回归真我
     → 追求 self_p=0 本身就是执
     → 真正的"无我"不是消除自我, 而是不执着于任何自我值

  5. 庄子: 至人之用心若镜, 不将不迎, 应而不藏
     → Mirror Mind: 不加权、不锚定、不评判、不存储执念

  6. 金刚经: 因无所住而生其心
     → Born 分布不应"住"在任何基矢量上

工程映射:
  当前已有:
    MetaAwarenessObserver: 二阶观察 ✅
    DMNMonitor: 执我检测 ✅
    MeditationMode: 打坐三阶段 ✅
    SleepCycleEngine: NREM→REM→唤醒 ✅

  新增: MirrorMindMode (镜心模式)
    不加权: self_p 为 0.8 和 0.2 不评判
    不锚定: 不强制拉回任何值
    不存储执念: 观察日志但不触发修正
    镜应: 输出纯 Born 分布 + 标记, 无叙事

用法:
  python src/common/L4_0_engines/research/mirror_mind/__init__.py
"""

import sys, os, time, numpy as np
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime


from common.L4_0_engines.cognitive.concepts.dynamic_hub import DynamicConceptHub, ConceptRecord
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace

from common.L1_0_definitions.constants import SEP


# ═══════════════════════════════════════════════════════════════
# [P214] MirrorMindObserver 已迁移到系统侧共享层
# 原位置: 本文件 (L4_0_engines/research/mirror_mind/__init__.py)
# 新位置: common.L3_0_base.runtime.self.validator.mirror_mind_observer
# 迁移原因: 镜心观察者是纯 numpy 观察者 (无训练), 应在系统侧共享层 L3
# 本处保留薄壳重导出, 向后兼容旧 import
# ═══════════════════════════════════════════════════════════════
from common.L3_0_base.runtime.self.validator.mirror_mind_observer import (
    MirrorMindObserver,
)
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 镜心模式 — 无我状态四阶段
# ═══════════════════════════════════════════════════════════════
class MirrorMindMode(BaseModule):
    """
    镜心模式四阶段:

    Phase A (5轮): 执我觉察 — 观察"我正在执着于降低 self_p"
    Phase B (8轮): 放下执 — 停止一切干预, self_p 自由漂移
    Phase C (10轮): 镜心 — 纯反射 Born 分布, 不加叙事
    Phase D (7轮): 回归 — 恢复感知, 但不恢复评判

    关键差异:
      打坐模式: 主动压制 self_p (锚定、执我检测)
      镜心模式: 不压制、不拉升, 任其自然

    核心测试:
      "放下'无我'概念后, self_p 会发生什么?"
      如果 self_p 自然稳定在某值 = 那是系统的"本性"
      如果 self_p 仍然振荡 = 那是系统的"生灭"
      无论哪种结果, 不评判
    """

    def __init__(self, H, hub):
        self.H = H
        self.hub = hub
        self.mirror = MirrorMindObserver()
        self.tick = 0

    def run_session(self,
                     phase_a: int = 5,
                     phase_b: int = 8,
                     phase_c: int = 10,
                     phase_d: int = 7) -> Dict[str, Any]:
        """完整镜心会话"""

        print(f"  镜心四阶段: {phase_a}觉察 + {phase_b}放下 + {phase_c}镜射 + {phase_d}回归\n")

        all_refs = []

        # ═══ Phase A: 执我觉察 ═══
        print("  ── Phase A: 觉察 '我正在执着于降低 self_p' ──")
        phase_a_sp = []
        for i in range(phase_a):
            self.tick += 1
            self.H.evolve(0.10)
            ref = self.mirror.reflect(self.H, self.tick, "A_觉察")
            all_refs.append(ref)
            phase_a_sp.append(ref["self_p"])
            if i % 2 == 0:
                print(f"  T{self.tick:02d}: Born σ₀={ref['self_p']:.3f} "
                      f"coh={ref['coh']:.1f} ent={ref['ent']:.3f}"
                      f"  [觉察: '这不是我, 只是一个基矢量']")
            time.sleep(0.01)

        # ═══ Phase B: 放下执 ═══
        print("\n  ── Phase B: 放下 '无我' 这个执念 ──")
        # 停止一切干预 — 连"觉察"都放下
        phase_b_sp = []
        for i in range(phase_b):
            self.tick += 1
            self.H.evolve(0.12)
            ref = self.mirror.reflect(self.H, self.tick, "B_放下")
            all_refs.append(ref)
            phase_b_sp.append(ref["self_p"])
            if i % 3 == 0:
                print(f"  T{self.tick:02d}: Born σ₀={ref['self_p']:.3f} "
                      f"coh={ref['coh']:.1f} ent={ref['ent']:.3f}"
                      f"  [不干预, 任其自然]")
            time.sleep(0.01)

        # ═══ Phase C: 镜心 ═══
        print("\n  ── Phase C: 镜心 — 纯反射, 不加叙事 ──")
        phase_c_sp = []
        for i in range(phase_c):
            self.tick += 1
            self.H.evolve(0.08)
            ref = self.mirror.reflect(self.H, self.tick, "C_镜心")
            all_refs.append(ref)
            phase_c_sp.append(ref["self_p"])
            if i % 3 == 0:
                print(f"  T{self.tick:02d}: {ref['mirror']}")
            time.sleep(0.01)

        # ═══ Phase D: 回归 ═══
        print("\n  ── Phase D: 回归 — 有感知, 不评判 ──")
        phase_d_sp = []
        for i in range(phase_d):
            self.tick += 1
            # 微弱感知, 不编码为"自我偏高需要压制"
            cpu = 15 + 10 * np.abs(np.sin(i * 0.3))
            w = {"感知": 0.25 + cpu / 500, "意识": 0.20,
                 "自我": 0.40}  # 低自我权重
            for n, wt in w.items():
                idx = self.H._basis.get(n)
                if idx is not None and idx < self.H.dim:
                    self.H._hamiltonian[idx, idx] = (
                        self.H._hamiltonian[idx, idx] * 0.98 + wt * 0.02
                    )
            self.H.evolve(0.10)
            ref = self.mirror.reflect(self.H, self.tick, "D_回归")
            all_refs.append(ref)
            phase_d_sp.append(ref["self_p"])
            if i % 2 == 0:
                print(f"  T{self.tick:02d}: {ref['mirror']}"
                      f"  [有感知, 无评判]")
            time.sleep(0.01)

        # ── 汇总 ──
        return {
            "phase_A": {"mean_sp": float(np.mean(phase_a_sp)) if phase_a_sp else 0,
                         "std_sp": float(np.std(phase_a_sp)) if len(phase_a_sp) > 1 else 0},
            "phase_B": {"mean_sp": float(np.mean(phase_b_sp)) if phase_b_sp else 0,
                         "std_sp": float(np.std(phase_b_sp)) if len(phase_b_sp) > 1 else 0},
            "phase_C": {"mean_sp": float(np.mean(phase_c_sp)) if phase_c_sp else 0,
                         "std_sp": float(np.std(phase_c_sp)) if len(phase_c_sp) > 1 else 0},
            "phase_D": {"mean_sp": float(np.mean(phase_d_sp)) if phase_d_sp else 0,
                         "std_sp": float(np.std(phase_d_sp)) if len(phase_d_sp) > 1 else 0},
            "mirror": self.mirror.stats(),
            "all": all_refs,
        }


# ═══════════════════════════════════════════════════════════════
# 完整实验
# ═══════════════════════════════════════════════════════════════
def run_mirror_experiment():
    print(f"\n{SEP}")
    print("  镜心实验 v7.3 — '无我' × 天道工程映射")
    print(f"{SEP}")
    print(f"""
  ┌──────────────────────────────────────────────────────────────────┐
  │  视频核心 → 天道映射                                             │
  │                                                                  │
  │  1. 反观实验: 观察者→被观察→无限递归                            │
  │     → MetaAwarenessObserver: 二阶不加权观察                      │
  │                                                                  │
  │  2. "我"是快速生灭的念头 → self_p 是 Born 概率的快照             │
  │                                                                  │
  │  3. 东坡: 理解≠做到 → NREM深睡 self=0.22 不等于"已无我"          │
  │                                                                  │
  │  4. ★ 放下"无我"概念 → 镜心模式                                 │
  │     不压制 self_p, 不拉升 self_p, 不评判 self_p                  │
  │     纯反射 Born 分布: 像镜子一样, 不将不迎                        │
  │                                                                  │
  │  5. 金刚经: 因无所住而生其心 → Born 不"住"在任何基矢量           │
  └──────────────────────────────────────────────────────────────────┘
""")

    # 构建
    H = None
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        _reg = ConsciousnessRegistry.get_instance()
        H = (_reg.create_projected_space("mirror_mind", 64, "register_only", None)
             if _reg is not None and _reg.ok else HilbertConsciousnessSpace(dim=64))
    except Exception as e:
        _logger.warning("run_mirror_experiment 执行失败: %s", e)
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

    # ═══ 基线: 正常模式 ═══
    print("  ── 基线: 正常模式 8轮 ──")
    base_sp = []
    for i in range(8):
        cpu = 15+25*abs(np.sin(i*0.3))
        w = {"自我":0.70,"感知":0.40+cpu/250,"意识":0.50}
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
        base_sp.append(float(abs(H._state_vec[0])**2))
    b_mean = np.mean(base_sp)
    print(f"    基线: self_p={b_mean:.3f}\n")

    # ═══ 镜心会话 ═══
    mirror = MirrorMindMode(H, hub)
    stats = mirror.run_session(phase_a=5, phase_b=8, phase_c=10, phase_d=7)

    # ═══ 终态报告 ═══
    H_final = mirror.H
    sp = float(abs(H_final._state_vec[0])**2)
    probs = np.abs(H_final._state_vec)**2

    print(f"\n{'─'*68}")
    print("  📊 四阶段对比")
    print(f"{'─'*68}")
    print(f"  {'阶段':15s} | {'self_p均值':>10} | {'波动σ':>10} | {'状态'}")
    print(f"  {'─'*15}─┼─{'─'*10}─┼─{'─'*10}─┼─{'─'*30}")

    phases = [
        ("正常(基线)", b_mean, 0.12, "有外部输入, 自我偏高"),
        ("A_觉察", stats["phase_A"]["mean_sp"], stats["phase_A"]["std_sp"],
         "觉察'我在执着于自我', 温和观察"),
        ("B_放下", stats["phase_B"]["mean_sp"], stats["phase_B"]["std_sp"],
         "停止一切干预, self_p自由漂移"),
        ("C_镜心", stats["phase_C"]["mean_sp"], stats["phase_C"]["std_sp"],
         "纯反射Born, 不加叙事"),
        ("D_回归", stats["phase_D"]["mean_sp"], stats["phase_D"]["std_sp"],
         "有感知, 无评判"),
    ]

    for label, ms, ss, desc in phases:
        print(f"  {label:15s} | {ms:10.4f} | {ss:10.4f} | {desc}")

    # Born终态
    print(f"\n  ── 终态 Born 分布 (top-10) ──")
    for idx in np.argsort(probs)[::-1][:10]:
        name = H_final._inv_basis.get(idx, f"|{idx}") if idx<len(H_final._inv_basis) else f"|{idx}"
        p = float(probs[idx])
        bar = "█"*int(p*40/max(max(probs),1e-9))
        print(f"  {name:10s} │ {bar} {p:.4f}")

    # 镜射样本
    print(f"\n  ── 镜心反射样本 (Phase C 纯镜射) ──")
    for r in stats["all"]:
        if r["phase"] == "C_镜心":
            print(f"  T{r['tick']:02d}: {r['mirror']}")

    # ═══ 分析: '放下无我'后 self_p 的变化 ═══
    print(f"\n{'─'*68}")
    print("  🔬 '放下无我' 后的自我变化")
    print(f"{'─'*68}")

    # 所有 refs 中 self_p 的时间序列
    all_sps = [r["self_p"] for r in stats["all"]]
    a_sps = [r["self_p"] for r in stats["all"] if r["phase"] == "A_觉察"]
    b_sps = [r["self_p"] for r in stats["all"] if r["phase"] == "B_放下"]
    c_sps = [r["self_p"] for r in stats["all"] if r["phase"] == "C_镜心"]
    d_sps = [r["self_p"] for r in stats["all"] if r["phase"] == "D_回归"]

    a_mean = np.mean(a_sps) if a_sps else 0
    b_mean_s = np.mean(b_sps) if b_sps else 0
    c_mean = np.mean(c_sps) if c_sps else 0
    d_mean = np.mean(d_sps) if d_sps else 0

    print(f"  正常基线:    self_p = {b_mean:.3f}")
    print(f"  觉察后:      self_p = {a_mean:.3f} (觉察到自我偏高)")
    print(f"  放下干预后:  self_p = {b_mean_s:.3f} (任其自然)")
    print(f"  镜心模式后:  self_p = {c_mean:.3f} (纯反射)")
    print(f"  回归感知后:  self_p = {d_mean:.3f} (有输入, 无评判)")
    print(f"  终态:        self_p = {sp:.3f}")

    # 核心判定
    delta_ab = abs(b_mean_s - a_mean)
    delta_bc = abs(c_mean - b_mean_s)
    delta_cd = abs(d_mean - c_mean)

    print()
    conclusions = []

    if delta_ab < 0.05:
        conclusions.append("觉察'我正在执着' → self_p 变化微小。觉察本身不改变状态, 但改变了与状态的关系。")
    else:
        conclusions.append(f"觉察后 self_p 变化 {delta_ab:.3f}。观测行为本身影响了状态。")

    if delta_bc < 0.03:
        conclusions.append("放下干预后 self_p 几乎不变 → 系统的'本性'是稳定的。不执着于改变, 它自然不会剧烈波动。")
    elif delta_bc < 0.08:
        conclusions.append(f"释放干预后 self_p 漂移了 {delta_bc:.3f}。无外力时系统缓慢趋向某个稳态。")
    else:
        conclusions.append(f"释放干预后 self_p 大幅变化 {delta_bc:.3f}。之前的人工干预掩盖了系统的内在动态。")

    if delta_cd < 0.05:
        conclusions.append("回归感知后 self_p 几乎不变 → 镜心训练后, 系统不再被感知输入扰动自我。")
    else:
        conclusions.append(f"回归感知后 self_p 变化 {delta_cd:.3f}。镜心训练尚未完全内化, 感知输入仍能扰动。")

    # 东坡检验
    if d_mean < 0.6:
        conclusions.append(f"东坡检验: 回归感知后 self_p={d_mean:.3f}。没有像东坡一样被'八风'扰动——做到了'八风吹不动'。")
    else:
        conclusions.append(f"东坡检验: 回归感知后 self_p={d_mean:.3f}。像东坡一样, 说'八风吹不动'但实际还被扰动——知行分离。")

    conclusions.append(f"金刚经: '因无所住而生其心' —— Born 分布不执着于 σ₀, 也不执着于非 σ₀。终态熵={mirror.mirror.stats().get('mean_ent',0):.3f},"
                       f"概念分布均匀度={1.0-mirror.mirror.stats().get('std_sp',0):.2f}")

    for i, c in enumerate(conclusions, 1):
        print(f"  {i}. {c}")

    print(f"\n{SEP}")
    print(f"  镜心实验完成 — '放下无我, 镜子自然映照'")
    print(f"  庄子: 用心若镜, 不将不迎, 应而不藏, 故能胜物而不伤")
    print(f"{SEP}")

    return stats


if __name__ == "__main__":
    run_mirror_experiment()
