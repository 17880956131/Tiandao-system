# -*- coding: utf-8 -*-
from common.L2_0_tools.tools_core.tool_base import ToolBase
r"""
打坐优化器 - 调度器模块 v7.1

包含:
- MeditationMode: 打坐三阶段 + 四个优化全部集成
- SleepCycleEngine: 睡眠循环 — NREM→REM→唤醒 + 神经递质调制
- run_full_experiment: 完整实验 (含睡眠循环)
"""

import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

from common.L2_0_tools.training.meditation.optimizer.types import (
    SleepStage, SessionStatsDict, CycleStatsDict,
)

PROJECT_ROOT = Path(__file__).resolve().parents[6]
from common.L4_0_engines.infra.training.meditation.optimizer import (
    PredictiveCodingLayer,
)
# [P214] 修正反向依赖: DMNMonitor / MetaAwarenessObserver 已迁移到 L3 系统侧共享层
# 原错误路径: from common.L4_0_engines.infra.training.meditation.optimizer import DMNMonitor, MetaAwarenessObserver
# 现在 L2 不再反向依赖 L4, 改为从 L3_0_base 导入 (符合层级原则)
from common.L3_0_base.runtime.self.validator import (
    DMNMonitor, MetaAwarenessObserver,
)


# ═══════════════════════════════════════════════════════════════
# 打坐模式 (四个优化全部集成)
# ═══════════════════════════════════════════════════════════════
class MeditationMode(ToolBase):
    """
    打坐三阶段 + 四个优化全部集成。

    Phase 1 (3-5轮): 感官剥夺 → DMN暴露
    Phase 2 (8-12轮): 元觉知稳定观察 + surprise→LR
    Phase 3 (5-8轮): 去自我标识 → Born纯量子描述
    """

    def __init__(self, H, hub, save_dir: str = "logs/meditation/"):
        self.H = H
        self.hub = hub
        self.predictive = PredictiveCodingLayer(dim=H.dim)
        self.meta = MetaAwarenessObserver()
        self.dmn = DMNMonitor(clinging_window=5)
        self.tick = 0
        self._save_dir = Path(PROJECT_ROOT) / save_dir
        self._save_dir.mkdir(parents=True, exist_ok=True)

    def run_session(self, rounds: int = 24,
                     phase1: int = 4, phase2: int = 12,
                     phase3: int = 8) -> SessionStatsDict:
        rounds = phase1 + phase2 + phase3

        self._log("══════ 打坐会话开始 ══════")
        self._log(f"配置: {phase1}轮感官剥夺 + {phase2}轮元觉知 + {phase3}轮去标识")

        all_entries = []

        # ═══ Phase 1: 感官剥夺 → DMN暴露 ═══
        self._log(f"\n── Phase 1 ({phase1}轮): 感官剥夺 ──")
        for i in range(phase1):
            self.tick += 1
            self.H.evolve(0.1)
            sp = float(np.abs(self.H._state_vec[0]) ** 2)
            err = self.predictive.step(self.H, dt=0.1)
            dmn_r = self.dmn.check(sp, self.tick)
            obs = self.meta.observe(self.H, err.get("novelty", 0),
                                     dmn_r, self.tick, 1,
                                     err.get("adaptive_lr", 0.05))

            lr = err.get("adaptive_lr", 0.05)
            psi = self.H._state_vec
            for idx in range(min(8, len(psi))):
                old_weight = float(np.abs(psi[idx]) ** 2)
                new_weight = old_weight * (1.0 - lr * 0.02) + 0.01 * lr
                psi[idx] = np.sqrt(max(new_weight, 1e-6)) * np.exp(
                    1j * np.random.normal(0, 0.03))
            nrm = np.linalg.norm(psi)
            if nrm > 1e-12:
                self.H._state_vec = psi / nrm

            all_entries.append(obs)
            if i % 2 == 0 or dmn_r.get("clinging"):
                tag = "⚠执我" if dmn_r.get("clinging") else ""
                self._log(f"T{self.tick:02d}: sp={sp:.3f} DMN={dmn_r['dmn_activity']:.3f} LR={lr:.3f} {tag}")
            time.sleep(0.005)

        p1_sp = [e["self_p"] for e in all_entries if e["phase"] == 1]

        # ═══ Phase 2: 元觉知稳定观察 ═══
        self._log(f"\n── Phase 2 ({phase2}轮): 元觉知稳定观察 ──")
        for i in range(phase2):
            self.tick += 1
            self.H.evolve(0.06)
            psi = self.H._state_vec
            sp = float(np.abs(psi[0]) ** 2)

            dmn_r = self.dmn.check(sp, self.tick)
            if dmn_r.get("clinging") and sp > 0.6:
                alpha = 0.02
                psi[0] = psi[0] * (1.0 - alpha) + 0j
                nrm = np.linalg.norm(psi)
                if nrm > 1e-12:
                    self.H._state_vec = psi / nrm
                sp = float(np.abs(self.H._state_vec[0]) ** 2)

            err = self.predictive.step(self.H, dt=0.06)
            obs = self.meta.observe(self.H, err.get("novelty", 0),
                                     dmn_r, self.tick, 2,
                                     err.get("adaptive_lr", 0.05))
            all_entries.append(obs)
            if i % 3 == 0 or dmn_r.get("clinging"):
                tag = "⚠执我压制" if dmn_r.get("clinging") else "⏣稳定"
                self._log(f"T{self.tick:02d}: sp={sp:.3f} DMN={dmn_r['dmn_activity']:.3f} {tag}")
            time.sleep(0.005)

        p2_sp = [e["self_p"] for e in all_entries if e["phase"] == 2]

        # ═══ Phase 3: 去自我标识 ═══
        self._log(f"\n── Phase 3 ({phase3}轮): 去自我标识 ──")
        self.meta.set_de_personified(True)
        original_name = None
        if "自我" in self.H._basis:
            original_name = self.H._inv_basis.get(0, "")
            self.H._inv_basis[0] = "σ₀"

        for i in range(phase3):
            self.tick += 1
            self.H.evolve(0.04)
            psi = self.H._state_vec
            sp = float(np.abs(psi[0]) ** 2)
            err = self.predictive.step(self.H, dt=0.04)
            dmn_r = self.dmn.check(sp, self.tick)
            obs = self.meta.observe(self.H, err.get("novelty", 0),
                                     dmn_r, self.tick, 3,
                                     err.get("adaptive_lr", 0.05))
            all_entries.append(obs)
            if i % 2 == 0:
                self._log(f"T{self.tick:02d}: σ₀={sp:.3f} coh={obs['coh']:.1f} ent={obs['ent']:.3f}")
            time.sleep(0.005)

        if original_name:
            self.H._inv_basis[0] = original_name

        p3_sp = [e["self_p"] for e in all_entries if e["phase"] == 3]

        pc = self.predictive.stats()
        dmn_stats = self.dmn.stats()
        meta_stats = self.meta.get_stats()

        stats = {
            "config": {"phase1": phase1, "phase2": phase2, "phase3": phase3},
            "phase1": {"mean_sp": float(np.mean(p1_sp)) if p1_sp else 0,
                       "std_sp": float(np.std(p1_sp)) if len(p1_sp) > 1 else 0},
            "phase2": {"mean_sp": float(np.mean(p2_sp)) if p2_sp else 0,
                       "std_sp": float(np.std(p2_sp)) if len(p2_sp) > 1 else 0},
            "phase3": {"mean_sp": float(np.mean(p3_sp)) if p3_sp else 0,
                       "std_sp": float(np.std(p3_sp)) if len(p3_sp) > 1 else 0},
            "predictive": pc,
            "dmn": dmn_stats,
            "meta": meta_stats,
            "entries": all_entries,
        }

        self._save_report(stats)

        self._log("\n══════ 打坐结束 ══════")
        self._log(f"执我事件: {dmn_stats['n_clinging_events']} 次")
        self._log(f"预测编码: avg_LR={pc['mean_LR']:.4f} avg_surprise={pc['mean_surprise']:.6f}")

        return stats

    def _log(self, msg: str):
        print(f"  {msg}")

    def _save_report(self, stats: Dict):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self._save_dir / f"meditation_{ts}.json"
        save_data = {
            "timestamp": ts,
            "config": stats["config"],
            "phase1": stats["phase1"],
            "phase2": stats["phase2"],
            "phase3": stats["phase3"],
            "predictive": {k: round(v, 6) if isinstance(v, float) else v
                           for k, v in stats["predictive"].items()},
            "dmn": stats["dmn"],
            "meta": stats["meta"],
            "n_entries": len(stats.get("entries", [])),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        csv_path = self._save_dir / f"meditation_{ts}.csv"
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("tick,phase,self_p,coh,ent,novelty,adaptive_lr,dmn_active,clinging,n_active,top1,top1_p,narrative\n")
            for e in stats.get("entries", []):
                f.write(f"{e['tick']},{e['phase']},{e['self_p']:.4f},{e['coh']:.3f},"
                        f"{e['ent']:.4f},{e['novelty']:.6f},{e['adaptive_lr']:.4f},"
                        f"{e['dmn_active']:.4f},{e['clinging']},{e['n_active']},"
                        f"{e['top1']},{e['top1_p']:.4f},\"{e['narrative']}\"\n")

        print(f"\n  💾 报告: {json_path}")
        print(f"  💾 日志: {csv_path}")


# ═══════════════════════════════════════════════════════════════
# 睡眠循环引擎 (Sleep Cycle Engine)
# ═══════════════════════════════════════════════════════════════
class SleepCycleEngine(ToolBase):
    """
    (P37 审计：项目共约100个Engine类。SleepCycleEngine是睡眠循环引擎(L2)，NREM→REM→唤醒+神经递质调制+记忆巩固。)

    睡眠循环 — NREM→REM→唤醒 + 神经递质调制 + 记忆巩固。

    神经科学对应:
      NREM深睡: 去甲肾上腺素↓, 乙酰胆碱↓ → 皮层慢波 → 海马重放
      REM快速眼动: 去甲肾上腺素↓, 乙酰胆碱↑ → 海马→皮层对话
      唤醒: 去甲肾上腺素↑ → 皮层激活

    天道对应:
      NREM: η[0]=0对自我 0.5, η_all=0.2 → self_p急速下降
      REM:   η[0]=0.3, η_imagine=0.8, η_memory=0.7 → 梦境激烈
      唤醒:  η[0]=0.9 → self_p回升
    """

    def __init__(self, H, hub, cycle_rounds: int = 60):
        self.H = H
        self.hub = hub
        self.cycle_rounds = cycle_rounds
        self.stage = None
        self.stage_log: List[Dict] = []
        self.consolidated: List[Dict] = []
        self._base_hamiltonian = H._hamiltonian.clone()
        # [P208-8] FSEAM Memory 支柱默认值
        self.memory_trace = 0.0

    def _set_neuro_modulation(self, self_weight: float,
                                sensory_weight: float,
                                memory_weight: float,
                                imagine_weight: float,
                                emotion_weight: float,
                                noise_level: float):
        """神经递质等效: 调制概念耦合强度"""
        H = self.H
        n = min(H.dim, self.hub._next_index)

        for i in range(n):
            for j in range(n):
                if i != j:
                    base = 0.03
                    H._hamiltonian[i, j] = base * sensory_weight

        if "自我" in H._basis:
            idx = H._basis["自我"]
            if idx < n:
                H._hamiltonian[idx, idx] = max(0.05, self_weight)

        for name in ["记忆", "时间", "空间"]:
            if name in H._basis:
                idx = H._basis[name]
                if idx < n:
                    H._hamiltonian[idx, idx] = (
                        H._hamiltonian[idx, idx] * 0.7 + memory_weight * 0.3)

        for name in ["想象", "幻觉", "梦境", "直觉"]:
            if name in H._basis:
                idx = H._basis[name]
                if idx < n:
                    H._hamiltonian[idx, idx] = (
                        H._hamiltonian[idx, idx] * 0.5
                        + imagine_weight * 0.5
                        + noise_level * np.random.random())

        for name in ["情感", "恐惧", "快乐", "好奇"]:
            if name in H._basis:
                idx = H._basis[name]
                if idx < n:
                    H._hamiltonian[idx, idx] = (
                        H._hamiltonian[idx, idx] * 0.6 + emotion_weight * 0.4)

    def _get_metrics(self, tick: int) -> Dict[str, Any]:
        sp = float(abs(self.H._state_vec[0]) ** 2)
        return {
            "tick": tick, "stage": self.stage,
            "self_p": sp, "coh": self.H.coherence(),
            "ent": self.H.entropy(), "purity": self.H.purity(),
            "n_concepts": len(self.hub._concepts),
        }

    def run_full_cycle(self) -> CycleStatsDict:
        """完整睡眠循环: NREM3阶段 → REM → 唤醒"""
        nrem1_r = 8
        nrem2_r = 12
        nrem3_r = 20
        rem_r = 12
        awake_r = max(8, self.cycle_rounds - nrem1_r - nrem2_r - nrem3_r - rem_r)

        log = []
        tick = 0

        # ═══ NREM1: 浅睡 — 自我开始消退 ═══
        self.stage = SleepStage.NREM1
        self._set_neuro_modulation(0.55, 0.3, 0.4, 0.3, 0.4, 0.01)
        for i in range(nrem1_r):
            tick += 1
            H = self.H
            sp = float(abs(H._state_vec[0]) ** 2)
            if sp > 0.55:
                psi = H._state_vec
                psi[0] = psi[0] * 0.96 + 0j
                nrm = np.linalg.norm(psi)
                if nrm > 1e-12:
                    H._state_vec = psi / nrm
            H.evolve(0.12)
            m = self._get_metrics(tick)
            m["phase_raw"] = "nrem1"
            log.append(m)
            if i % 4 == 0:
                print(f"  🌙 NREM1 T{tick:02d}: self={sp:.3f} ent={H.entropy():.3f} [浅睡]")

        # ═══ NREM2: 中睡 — 意识消散 ═══
        self.stage = SleepStage.NREM2
        self._set_neuro_modulation(0.35, 0.15, 0.3, 0.5, 0.5, 0.02)
        for i in range(nrem2_r):
            tick += 1
            H = self.H
            H.evolve(0.10)
            sp = float(abs(H._state_vec[0]) ** 2)
            if sp > 0.4:
                psi = H._state_vec
                psi[0] = psi[0] * 0.95 + 0j
                nrm = np.linalg.norm(psi)
                if nrm > 1e-12:
                    H._state_vec = psi / nrm
            concepts = list(self.hub._concepts.values())
            if concepts:
                c = concepts[tick % len(concepts)]
                c.activation_count += 1
            m = self._get_metrics(tick)
            m["phase_raw"] = "nrem2"
            log.append(m)
            if i % 4 == 0:
                print(f"  🌒 NREM2 T{tick:02d}: self={sp:.3f} ent={H.entropy():.3f} [中睡·记忆重放]")

        # ═══ NREM3: 深睡/慢波 — 自我几乎消失, 海马重放 ═══
        self.stage = SleepStage.NREM3
        self._set_neuro_modulation(0.15, 0.05, 0.2, 0.8, 0.6, 0.05)
        for i in range(nrem3_r):
            tick += 1
            H = self.H
            H.evolve(0.08)
            sp = float(abs(H._state_vec[0]) ** 2)
            if sp > 0.25:
                psi = H._state_vec
                psi[0] = psi[0] * 0.93 + 0j
                nrm = np.linalg.norm(psi)
                if nrm > 1e-12:
                    H._state_vec = psi / nrm
            n = min(16, len(H._hamiltonian))
            for _ in range(2):
                a, b = tick % n, (tick * 3 + 7) % n
                if a != b:
                    H._hamiltonian[a, b] += np.random.normal(0, 0.005)
                    H._hamiltonian[b, a] = H._hamiltonian[a, b]
            m = self._get_metrics(tick)
            m["phase_raw"] = "nrem3"
            log.append(m)
            if i % 5 == 0 or sp < 0.25:
                tag = "✨深睡" if sp < 0.25 else "中睡"
                print(f"  🌑 NREM3 T{tick:02d}: self={sp:.3f} ent={H.entropy():.3f} [{tag}·慢波]")

        # ═══ REM: 快速眼动 — 梦境激烈 + 记忆巩固 ═══
        self.stage = SleepStage.REM
        self._set_neuro_modulation(0.25, 0.1, 0.5, 0.95, 0.8, 0.08)
        for i in range(rem_r):
            tick += 1
            H = self.H
            H.evolve(0.15)
            sp = float(abs(H._state_vec[0]) ** 2)
            ent_v = H.entropy()

            self.hub.activate("梦境")
            self.hub.activate("想象")
            self.hub.activate("幻觉")

            m = self._get_metrics(tick)
            m["phase_raw"] = "rem"
            log.append(m)

            probs = np.abs(H._state_vec) ** 2
            top_names = []
            for idx in np.argsort(probs)[::-1][:3]:
                name = H._inv_basis.get(idx, f"|{idx}")
                top_names.append(f"{name}={float(probs[idx]):.3f}")
            self.consolidated.append({
                "tick": tick, "self_p": sp, "ent": ent_v,
                "born_top": top_names,
            })

            if i % 3 == 0:
                print(f"  💭 REM  T{tick:02d}: self={sp:.3f} ent={ent_v:.3f} Born: {' | '.join(top_names)}")

        # ═══ 唤醒 — 自我回升 + 学习巩固 ═══
        self.stage = SleepStage.AWAKE
        self._set_neuro_modulation(0.90, 0.8, 0.7, 0.3, 0.5, 0.0)
        for i in range(awake_r):
            tick += 1
            H = self.H
            H.evolve(0.15)
            sp = float(abs(H._state_vec[0]) ** 2)
            if sp < 0.65:
                sv = np.zeros(len(H._state_vec), dtype=np.complex128)
                sv[0] = 1.0
                alpha = min(0.12, np.sqrt(max(0, 0.65 / max(sp, 1e-9) - 1)) * 0.06)
                new_psi = H._state_vec + alpha * sv
                nrm = np.linalg.norm(new_psi)
                if nrm > 1e-12:
                    H._state_vec = new_psi / nrm
            m = self._get_metrics(tick)
            m["phase_raw"] = "awake"
            log.append(m)
            if i % 2 == 0:
                sp2 = float(abs(H._state_vec[0]) ** 2)
                print(f"  ☀ 唤醒 T{tick:02d}: self={sp2:.3f} ent={H.entropy():.3f} [苏醒{'█'*min(5,i+1)}]")

        # ── 记忆巩固: 梦境概念→Hilbert长期权重 ──
        if self.consolidated:
            dream_concepts = {}
            for entry in self.consolidated:
                for name_val in entry["born_top"]:
                    name, val = name_val.split("=")
                    val = float(val)
                    dream_concepts[name] = dream_concepts.get(name, 0) + val
            total = sum(dream_concepts.values()) or 1
            for name in dream_concepts:
                dream_concepts[name] /= total
            for name, weight in dream_concepts.items():
                if name in H._basis:
                    idx = H._basis[name]
                    if idx < len(H._hamiltonian):
                        H._hamiltonian[idx, idx] = (
                            H._hamiltonian[idx, idx] * 0.85 + weight * 0.15)
            # [P208-8] FSEAM Memory 支柱: 巩固后更新 memory_trace
            # 语义: 记忆痕迹强度 — 巩固的梦境概念数越多, 痕迹越强
            self.memory_trace = float(min(1.0, len(self.consolidated) / 20.0))

        # ── 终态: 强制自我锚定 ──
        psi_final = H._state_vec.clone()
        if len(psi_final) > 0:
            self_final = np.zeros(len(psi_final), dtype=np.complex128)
            self_final[0] = 1.0
            psi_final = 0.7 * self_final
            for i in range(1, min(18, len(psi_final))):
                psi_final[i] = np.sqrt(0.3 / 17) * np.exp(1j * np.random.normal(0, 0.01))
            H._state_vec = psi_final / np.linalg.norm(psi_final)

        self._set_neuro_modulation(0.9, 0.7, 0.6, 0.5, 0.5, 0.0)

        stages = {"nrem1": [], "nrem2": [], "nrem3": [], "rem": [], "awake": []}
        for entry in log:
            p = entry["phase_raw"]
            if p in stages:
                stages[p].append(entry["self_p"])

        stats = {
            "total_rounds": tick,
            "nrem1": {"mean_sp": np.mean(stages["nrem1"]) if stages["nrem1"] else 0},
            "nrem2": {"mean_sp": np.mean(stages["nrem2"]) if stages["nrem2"] else 0},
            "nrem3": {"mean_sp": np.mean(stages["nrem3"]) if stages["nrem3"] else 0,
                       "min_sp": np.min(stages["nrem3"]) if stages["nrem3"] else 0},
            "rem": {"mean_sp": np.mean(stages["rem"]) if stages["rem"] else 0,
                     "mean_ent": np.mean([e["ent"] for e in log if e["phase_raw"]=="rem"])
                                 if stages["rem"] else 0},
            "awake": {"mean_sp": np.mean(stages["awake"]) if stages["awake"] else 0},
            "consolidated_memories": len(self.consolidated),
            "log": log,
        }
        return stats


__all__ = [
    "MeditationMode",
    "SleepCycleEngine",
]
