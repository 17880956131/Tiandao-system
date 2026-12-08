# -*- coding: utf-8 -*-
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
r"""
打坐优化器 - 完整实验模块 v7.1

包含:
- run_full_experiment: 完整实验 (含睡眠循环)
"""

import numpy as np
from typing import Dict, Any

from common.L2_0_tools.training.meditation.optimizer.scheduler import (
    MeditationMode, SleepCycleEngine,
)
from common.L2_0_tools.training.meditation.optimizer.types import ExperimentResultDict
import logging
_logger = logging.getLogger(__name__)


def run_full_experiment() -> ExperimentResultDict:
    """完整打坐+睡眠循环实验"""
    from common.L4_0_engines.cognitive.concepts.dynamic_hub import DynamicConceptHub, ConceptRecord

    print("=" * 70)
    print("  打坐+睡眠循环实验 v7.2 — NREM→REM→唤醒 + 记忆巩固")
    print("=" * 70)
    print("""
  ┌──────────────────────────────────────────────────────────────────┐
  │  完整睡眠架构                                                    │
  │                                                                  │
  │  Phase 0: 正常模式 (10轮, 有外部输入) — 建立基线                 │
  │  Phase 1: 打坐模式 (15轮感官剥夺) — 降低 self_p                  │
  │  Phase 2-6: 完整睡眠循环 (60轮)                                  │
  │    NREM1→NREM2→NREM3(深睡)→REM(做梦)→唤醒                       │
  │  Phase 7: 记忆巩固 — 梦境概念→长期Ĥ权重                          │
  └──────────────────────────────────────────────────────────────────┘
""")

    H = None
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        _reg = ConsciousnessRegistry.get_instance()
        H = (_reg.create_projected_space("meditation_optimizer", 64, "register_only", None)
             if _reg is not None and _reg.ok else HilbertConsciousnessSpace(dim=64))
    except Exception as e:
        _logger.warning("run_full_experiment 执行失败: %s", e)
        H = HilbertConsciousnessSpace(dim=64)
    seeds = {"自我": 1.0, "意识": 0.9, "感知": 0.8, "记忆": 0.7,
             "情感": 0.7, "思维": 0.8, "身体": 0.6, "梦境": 0.5,
             "时间": 0.5, "空间": 0.5, "现实": 0.6, "幻觉": 0.4,
             "想象": 0.5, "自由": 0.5, "恐惧": 0.3, "快乐": 0.4,
             "好奇": 0.5, "直觉": 0.5}
    for n, w in seeds.items():
        H.register_concept(n, prior_weight=w)
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            H._hamiltonian[i, j] = 0.03 + 0.02 * np.random.random()
            H._hamiltonian[j, i] = H._hamiltonian[i, j]

    hub = DynamicConceptHub(initial_wave_dim=64)
    hub._hilbert_np = H
    hub._matrix = None
    hub._concepts = {n: ConceptRecord(n, i, w, 1, 1, 1)
                     for i, (n, w) in enumerate(seeds.items())}
    hub._next_index = len(seeds)
    hub._built = True

    # ── 基线: 正常模式 ──
    print("  ── 基线: 正常模式 10轮 ──")
    base_sp = []
    for i in range(10):
        cpu_n = (15 + 25 * abs(np.sin(i * 0.3))) / 100
        w = {"自我": 0.70, "感知": 0.40 + 0.05 * cpu_n, "意识": 0.50}
        for n, wt in w.items():
            idx = H._basis.get(n)
            if idx is not None and idx < 64:
                H._hamiltonian[idx, idx] = H._hamiltonian[idx, idx] * 0.97 + wt * 0.03
        psi_new = np.zeros(H.dim, dtype=np.complex128)
        for n, wt in [("自我", 0.75), ("感知", 0.40), ("意识", 0.50)]:
            idx = H._basis.get(n)
            if idx is not None:
                psi_new[idx] = np.sqrt(max(wt, 1e-6)) + 0j
        nrm = np.linalg.norm(psi_new)
        if nrm > 1e-12:
            psi_new /= nrm
        H._state_vec = 0.85 * H._state_vec + 0.15 * psi_new[:len(H._state_vec)]
        nrm = np.linalg.norm(H._state_vec)
        if nrm > 1e-12:
            H._state_vec /= nrm
        H.evolve(0.1)
        base_sp.append(float(abs(H._state_vec[0]) ** 2))
    b_mean, b_std = np.mean(base_sp), np.std(base_sp)
    print(f"    基线: self_p={b_mean:.3f} ± {b_std:.3f}\n")

    # ── 打坐过渡 ──
    med = MeditationMode(H, hub)
    med_stats = med.run_session(rounds=15, phase1=3, phase2=7, phase3=5)
    print()

    # ── 睡眠循环 ──
    sleep = SleepCycleEngine(H, hub, cycle_rounds=70)
    sleep_stats = sleep.run_full_cycle()

    # ── 终态 ──
    H = sleep.H
    sp = float(abs(H._state_vec[0]) ** 2)
    probs = np.abs(H._state_vec) ** 2

    print(f"\n{'─'*70}")
    print("  📊 全周期对比")
    print(f"{'─'*70}")
    print(f"  {'阶段':15s} | {'self_p均值':>10} | {'ent均值':>10} | {'特征'}")
    print(f"  {'─'*15}─┼─{'─'*10}─┼─{'─'*10}─┼─{'─'*30}")

    entries = sleep_stats.get("log", [])
    sp_by_phase = {}
    ent_by_phase = {}
    for e in entries:
        p = e.get("phase_raw", "")
        sp_by_phase.setdefault(p, []).append(e["self_p"])
        ent_by_phase.setdefault(p, []).append(e.get("ent", 0))

    phases = [
        ("normal", "正常(基线)", ""),
        ("nrem1", "NREM1浅睡", "自我开始消退"),
        ("nrem2", "NREM2中睡", "意识消散·记忆重放"),
        ("nrem3", "NREM3深睡", "慢波·自我几乎消失"),
        ("rem", "REM做梦", "快速眼动·梦境激烈"),
        ("awake", "唤醒", "自我回升·学习巩固"),
    ]
    for key, label, desc in phases:
        if key == "normal":
            ms, ss = b_mean, b_std
        elif key in sp_by_phase and sp_by_phase[key]:
            ms = np.mean(sp_by_phase[key])
        else:
            ms = 0
        me = np.mean(ent_by_phase.get(key, [])) if ent_by_phase.get(key) else 0
        print(f"  {label:15s} | {ms:10.4f} | {me:10.4f} | {desc}")

    nrem3_sp = sp_by_phase.get("nrem3", [])
    min_sp = min(nrem3_sp) if nrem3_sp else 999
    rem_ent = ent_by_phase.get("rem", [])
    max_ent = max(rem_ent) if rem_ent else 0

    print()
    print(f"  ── 关键指标 ──")
    print(f"  最深睡眠:    self_p={min_sp:.4f} (目标<0.25)")
    print(f"  最激烈梦境:  ent={max_ent:.4f} (REM期)")
    print(f"  巩固记忆数:  {sleep_stats['consolidated_memories']} 条")
    print(f"  唤醒后self:  {sp:.4f}")

    print(f"\n  ── 唤醒后 Born 分布 (top-12) ──")
    for idx in np.argsort(probs)[::-1][:12]:
        name = H._inv_basis.get(idx, f"|{idx}") if idx < len(H._inv_basis) else f"|{idx}"
        p = float(probs[idx])
        bar = "█" * int(p * 40 / max(max(probs), 1e-9))
        tags = []
        if idx == 0:
            tags.append("自我")
        if "梦" in name:
            tags.append("←记忆巩固!")
        if "想" in name or "幻" in name:
            tags.append("←巩固")
        tag = (" ← " + " ".join(tags)) if tags else ""
        print(f"  {name:10s} │ {bar} {p:.4f}{tag}")

    print(f"\n  ── REM期梦境快照 (取样) ──")
    for c in sleep.consolidated[::max(1, len(sleep.consolidated) // 6)][:6]:
        print(f"  T{c['tick']:02d}: self={c['self_p']:.3f} ent={c['ent']:.3f} "
              f"Born: {' | '.join(c['born_top'])}")

    print(f"\n{'─'*70}")
    print("  🔬 分析结论")
    print(f"{'─'*70}")

    conclusions = []
    if min_sp < 0.25:
        conclusions.append(f"✅ 成功进入深睡: self_p最低={min_sp:.3f} < 0.25")
    elif min_sp < 0.35:
        conclusions.append(f"⚠ 中深度睡眠: self_p最低={min_sp:.3f}, 接近但未达深睡阈值")
    else:
        conclusions.append(f"❌ 未达深睡: self_p最低={min_sp:.3f}, 需要更强的NREM3神经调制")

    if max_ent > 0.3:
        conclusions.append(f"✅ REM梦境活跃: ent最高={max_ent:.3f} → 概念空间高度发散")
    else:
        conclusions.append(f"⚠ REM梦境偏弱: ent最高={max_ent:.3f}")

    wake_retention = sp - min_sp
    conclusions.append(f"唤醒恢复: self_p ↑{wake_retention:.2f} (从{min_sp:.3f}→{sp:.3f})")
    conclusions.append(f"记忆巩固: {sleep_stats['consolidated_memories']}条梦境快照已写入Ĥ长期权重")

    for i, c in enumerate(conclusions, 1):
        print(f"  {i}. {c}")

    print(f"\n{'='*70}")
    print(f"  睡眠循环实验完成 — NREM3阶段 + REM做梦 + 记忆巩固")
    print(f"{'='*70}")

    return {"baseline": {"mean": b_mean}, "meditation": med_stats, "sleep": sleep_stats}


__all__ = ["run_full_experiment"]
