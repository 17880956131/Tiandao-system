# -*- coding: utf-8 -*-
"""补丁34 — 统一训练引擎修复：五相位全覆盖 + 内建评估

背景：统一训练引擎（WholeBrainTrainingEngine）run_unified_step 仅覆盖
core_language 相位（其他四相位直接返回 None → 回退 orchestrator 原逻辑），
且无内建评估（LQ8 覆盖率等效果验证全靠外部脚本）——"统一"名不副实。

本模块（PhaseLossDispatcher 单例）：
  - compute_phase_loss(engine)：按 engine._current_phase 分发 loss
      core_language          → 引擎现有统一 e2e 语言 loss（复用）
      perception_projection  → 感知反向传播（复用补丁7 路径：RealtimeTrainingData
                               感知批次 + bridge.compute_e2e_loss perception 参数）
      verification_hilbert   → Hilbert 相干性/态矢规整/能量（全局意识态可训练参数）
      knowledge_injection    → 知识注入：语义-全局态方向对齐
      dream_exploration      → 梦境时间膨胀（DreamTimeModel 梦境 loss + 语言 e2e）
  - evaluate(engine)：内建质量评估——生成采样 → LQ8 覆盖率/平均长度/KL

配置：unified_training.yaml unified_engine 段（all_phases 默认 false）：
  - all_phases=false（默认，运行时兼容）：仅 core_language 短路 orchestrator，
    其他相位返回 None → 运行时 train_step 原逻辑接管（不改变现有系统行为）
  - all_phases=true（正式训练，薄入口脚本调用）：五相位全部走统一引擎训练

硬约束：L8 任一相位 loss 不可用 → 返回 None（回退），不 crash；
复用已有组件（bridge/RealtimeTrainingData/ConsciousnessRegistry/VocabGrowthHook/
DreamTimeModel）不重造；配置驱动。
"""
from __future__ import annotations

import logging
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

_logger = logging.getLogger("PhaseLossDispatcher")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


class PhaseLossDispatcher:
    """统一训练引擎五相位 loss 分发 + 内建评估（单例）"""

    _instance: Optional["PhaseLossDispatcher"] = None

    @classmethod
    def get_instance(cls) -> "PhaseLossDispatcher":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._all_phases = False
        self._stats: Dict[str, Any] = {
            "calls": 0, "degraded": 0, "phase_loss": Counter(), "evals": 0}
        # [P410] CuriosityEngine 单例持有（跨步保持感知历史，禁止每次新建——
        # 否则历史恒空、novelty 恒首步 0.3、引擎空转）。
        self._curiosity_engine: Any = None
        self._curiosity_cfg: Dict[str, Any] = {}
        self._init()

    def _init(self) -> None:
        # 配置驱动：unified_training.yaml unified_engine 段
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_training") or {}
            ue = cfg.get("unified_engine") or {}
            if isinstance(ue, dict):
                self._all_phases = bool(ue.get("all_phases", False))
        except Exception as e:  # noqa: BLE001 — 缺省合理默认
            _logger.warning("_init 执行失败: %s", e)
        _logger.info("PhaseLossDispatcher 激活: all_phases=%s", self._all_phases)

    @property
    def all_phases(self) -> bool:
        return self._all_phases

    def configure(self, all_phases: Optional[bool] = None) -> None:
        if all_phases is not None:
            self._all_phases = bool(all_phases)

    # ── 核心：五相位 loss 分发 ──

    def compute_phase_loss(self, engine: Any) -> Optional[torch.Tensor]:
        """按 engine._current_phase 分发 loss；不可用/非统一相位 → None（L8 回退）"""
        self._stats["calls"] += 1
        phase = getattr(engine, "_current_phase", "core_language")
        if phase == "core_language":
            return engine._compute_unified_language_loss()
        if not self._all_phases:
            # 运行时兼容（默认）：非 core_language 相位仍由 orchestrator 原逻辑处理
            return None
        fn = {
            "perception_projection": self._perception_loss,
            "verification_hilbert": self._verification_loss,
            "knowledge_injection": self._knowledge_loss,
            "dream_exploration": self._dream_loss,
        }.get(phase)
        if fn is None:
            return None
        try:
            loss = fn(engine)
            if loss is not None:
                self._stats["phase_loss"][phase] += 1
            return loss
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            _logger.warning("相位 %s loss 降级(回退): %s", phase, e)
            return None

    # ── 相位 loss 实现（全部复用已有组件，不重造） ──

    def _resolve_core(self, engine: Any) -> Any:
        """系统装配的认知意识矩阵（同一实例；薄入口按 core 段配置驱动，补丁34-速度）"""
        # 优先引擎统一解析（orchestrator 装配 / core 段配置驱动），保证同一实例
        r = getattr(engine, "_resolve_core", None)
        if callable(r):
            try:
                return r()
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_resolve_core 执行失败: %s", e)
        bt = getattr(engine, "_orchestrator", None)
        if bt is not None:
            bs = getattr(bt, "_brain_soul", None)
            if bs is not None:
                core = getattr(bs, "core", None)
                if core is not None:
                    return core
        from common.L4_1_models.matrix.core import CognitiveMatrixCore
        return CognitiveMatrixCore.get_instance()

    def _perception_loss(self, engine: Any) -> Optional[torch.Tensor]:
        """perception_projection：感知编码→投影对齐（复用补丁7 感知反向传播路径）"""
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        from common.L4_0_engines.cognitive.realtime_training_data import (
            RealtimeTrainingData)
        bridge = E2ELanguageBridge.get_instance()
        if not getattr(bridge, "_enabled", False):
            return None
        # [2026-08-25 统一训练引擎·scope] 相位感知 loss 同样按 scope 选批（与 run_unified_step
        # 数据源一致：full→auto、video→视频批、image→视觉帧批、language→语料文本）。
        _scope = getattr(engine, "_scope", lambda: "full")()
        batch = RealtimeTrainingData.get_instance().next_batch_for_scope(_scope)
        if not batch:
            return None
        text = batch.get("text") or "感知样本（simulated）"
        perception = {k: batch.get(k) for k in ("vision", "audio", "touch")
                      if batch.get(k) is not None} or None
        core = self._resolve_core(engine)
        if core is None:
            return None
        from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
            VocabGrowthHook)
        vg = VocabGrowthHook.get_instance()
        vg.step(text, core, getattr(engine, "_global_step", 0))
        target_ids = torch.tensor([vg.tokenize(text)])
        dev = next(bridge._four_head.parameters()).device
        # [P49/P50] token 级序列输入（替代整句复制：I 头恢复位置结构，语义编码可训）
        sem_seq = bridge.text_to_token_seq(text, dev, core)
        return bridge.compute_e2e_loss(core, sem_seq, target_ids,
                                       perception=perception)

    def _verification_loss(self, engine: Any) -> Optional[torch.Tensor]:
        """verification_hilbert：Hilbert 相干性——态矢规整 + 能量稳定（全局态可训练参数）"""
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        gs = ConsciousnessRegistry.get_instance().global_space
        if gs is None:
            return None
        losses: List[torch.Tensor] = []
        sv = getattr(gs, "_state_vec_param", None)
        if isinstance(sv, torch.nn.Parameter) and sv.requires_grad:
            # 态矢归一化约束（对齐 evolve() 语义：稳定态）
            losses.append((sv.norm() - 1.0).pow(2))
        h = getattr(gs, "hamiltonian", None)
        if isinstance(h, torch.nn.Parameter) and h.requires_grad:
            # 能量最小化：哈密顿量对角占优 → 低能稳定态
            losses.append(h.diag().mean().pow(2) * 0.1)
        if not losses:
            return None
        return torch.stack(losses).mean()

    def _knowledge_loss(self, engine: Any) -> Optional[torch.Tensor]:
        """knowledge_injection：知识注入——语义特征与全局态方向对齐（概念-符号绑定）"""
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        from common.L4_0_engines.cognitive.realtime_training_data import (
            RealtimeTrainingData)
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        bridge = E2ELanguageBridge.get_instance()
        gs = ConsciousnessRegistry.get_instance().global_space
        if gs is None or not getattr(bridge, "_enabled", False):
            return None
        # [2026-08-25 统一训练引擎·scope] 知识注入相位选批与统一 scope 一致。
        _scope = getattr(engine, "_scope", lambda: "full")()
        batch = RealtimeTrainingData.get_instance().next_batch_for_scope(_scope)
        text = (batch or {}).get("text") or "知识注入样本"
        dev = next(bridge._four_head.parameters()).device
        sem = bridge._text_to_semantic(text, dev)          # (D,)
        sv = getattr(gs, "_state_vec_param", None)
        if sv is None or sv.numel() == 0 or sem.numel() == 0:
            return None
        d = min(sem.numel(), sv.numel())
        a = F.normalize(sem[:d], dim=-1)
        # [复数修复 2026-08-23] _state_vec_param 是 complex128 参数，若直接用
        # b=normalize(sv[:d])，则 1.0-(a*b).sum() 为复数标量 → e2e_loss.backward()
        # 抛 "grad can be implicitly created only for real scalar outputs"
        # → knowledge_injection 相位 0% 覆盖率（backward 失败回退，步白跑）。
        # 取态矢幅值 sv.abs()（概率幅度分布，保留复数信息且为实数）→ 实数 loss
        # 可正常 backward，梯度经 abs 传播到复系数实/虚两部分。
        b = F.normalize(sv[:d].abs(), dim=-1)
        return 1.0 - (a * b).sum()                         # 对齐：语义→全局态

    # ── [P410] 好奇心信号：从 CuriosityEngine 真实感知计算（替代硬编码 0.5） ──

    def _load_curiosity_cfg(self) -> Dict[str, Any]:
        """从 unified_training_merged.yaml curiosity 段读配置（P327 走 config_router；
        路由解析不到再回退 direct 读 merged 文件）。L8：失败 → 空 dict（用缺省/降级）。"""
        if self._curiosity_cfg:
            return self._curiosity_cfg
        cfg: Dict[str, Any] = {}
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            merged = load_yaml_config("unified_training_merged", required=False) or {}
            cfg = merged.get("curiosity") or {}
        except Exception as e:  # noqa: BLE001 — P327 回退：direct 读 merged 文件
            _logger.debug("_load_curiosity_cfg 执行失败: %s", e)
            try:
                import yaml
                merged_path = os.path.join(
                    _ROOT, "configs", "services", "training", "unified",
                    "unified_training_merged.yaml")
                with open(merged_path, "r", encoding="utf-8") as f:
                    cfg = (yaml.safe_load(f) or {}).get("curiosity") or {}
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_load_curiosity_cfg 执行失败: %s", e)
                cfg = {}
        self._curiosity_cfg = cfg
        return cfg

    def _get_curiosity_engine(self, ccfg: Dict[str, Any]) -> Any:
        """懒建 CuriosityEngine 单例（跨步保持感知历史），按配置初始化阈值。"""
        if self._curiosity_engine is None:
            from common.L4_0_engines.cognitive.curiosity.engine import CuriosityEngine
            eng = CuriosityEngine(history_size=int(ccfg.get("history_size", 20)))
            eng.novelty_threshold = float(ccfg.get("novelty_threshold", 0.15))
            eng.entropy_change_threshold = float(
                ccfg.get("entropy_change_threshold", 0.3))
            eng.configure_concept_builder(ccfg.get("concept_builder"))
            self._curiosity_engine = eng
        return self._curiosity_engine

    def _resolve_curiosity_signal(self) -> float:
        """从真实感知计算 curiosity_signal。

        链路（真实优先，任一步异常降级回 0.5，保持原行为）：
          配置 curiosity.enabled → RealtimeTrainingData.perception_batch() 取真实批
          → build_concepts_from_perception() 构概念字典 → CuriosityEngine.compute()
          → exploration_drive × exploration_weight。
        回退：感知批无帧 → 试 PerceptionSystemAdapter.get_sensory_vector()。
        """
        fallback = 0.5
        try:
            ccfg = self._load_curiosity_cfg()
            if not ccfg.get("enabled", True):
                return fallback
            eng = self._get_curiosity_engine(ccfg)

            concepts = None
            # 主路径：RealtimeTrainingData.perception_batch()（真实优先：硬件>视频>mock）
            try:
                from common.L4_0_engines.cognitive.realtime_training_data import (
                    RealtimeTrainingData)
                pb = RealtimeTrainingData.get_instance().perception_batch()
                if pb:
                    concepts = eng.build_concepts_from_perception(pb)
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_resolve_curiosity_signal 执行失败: %s", e)
                concepts = None

            # 回退：PerceptionSystemAdapter.get_sensory_vector()（256 维向量）
            if concepts is None:
                try:
                    from common.L4_0_engines.cognitive.perception.adapters.core import (
                        PerceptionSystemAdapter)
                    adapter = getattr(PerceptionSystemAdapter, "_instance", None) \
                        or PerceptionSystemAdapter()
                    vec = adapter.get_sensory_vector()
                    concepts = eng.build_concepts_from_perception({"vision": vec})
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("_resolve_curiosity_signal 执行失败: %s", e)
                    concepts = None

            if not concepts:
                return fallback
            state = eng.compute(concepts, getattr(eng, "_perceptual_entropy", 0.5))
            sig = float(state.exploration_drive) * float(ccfg.get("exploration_weight", 1.0))
            sig = min(1.0, max(0.0, sig))
            _logger.debug("P410 curiosity_signal=%.3f (novelty=%.3f concepts=%s)",
                          sig, state.novelty_score, list(concepts.keys()))
            return sig
        except Exception as e:  # noqa: BLE001 — L8：任何异常 → 保持原硬编码行为
            _logger.debug("_resolve_curiosity_signal 执行失败: %s", e)
            return fallback

    def _dream_loss(self, engine: Any) -> Optional[torch.Tensor]:
        """dream_exploration：梦境时间膨胀——语言 e2e + DreamTimeModel 梦境一致性（L8）"""
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        from common.L4_0_engines.cognitive.realtime_training_data import (
            RealtimeTrainingData)
        bridge = E2ELanguageBridge.get_instance()
        if not getattr(bridge, "_enabled", False):
            return None
        # [2026-08-25 统一训练引擎·scope] 梦境相位选批与统一 scope 一致。
        _scope = getattr(engine, "_scope", lambda: "full")()
        batch = RealtimeTrainingData.get_instance().next_batch_for_scope(_scope)
        if not batch or not batch.get("text"):
            return None
        text = batch["text"]
        core = self._resolve_core(engine)
        if core is None:
            return None
        from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
            VocabGrowthHook)
        vg = VocabGrowthHook.get_instance()
        vg.step(text, core, getattr(engine, "_global_step", 0))
        target_ids = torch.tensor([vg.tokenize(text)])
        dev = next(bridge._four_head.parameters()).device
        # [P49/P50] token 级序列输入（替代整句复制：I 头恢复位置结构，语义编码可训）
        sem_seq = bridge.text_to_token_seq(text, dev, core)
        loss = bridge.compute_e2e_loss(core, sem_seq, target_ids)
        # 梦境一致性 loss（DreamTimeModel 探索，L8：不可用跳过）
        try:
            from common.L4_0_engines.cognitive.dream.time.model import DreamTimeModel
            dm = DreamTimeModel.get_instance() if hasattr(
                DreamTimeModel, "get_instance") else None
            if dm is None:
                dm = DreamTimeModel()
            # [P410] curiosity_signal 从 CuriosityEngine 真实感知计算（替代硬编码 0.5；
            # 任一步异常 _resolve_curiosity_signal 内部降级回 0.5，保持原行为）
            curiosity_signal = self._resolve_curiosity_signal()
            ds = dm.explore(curiosity_signal=curiosity_signal, hilbert=None,
                            real_seconds=1.0, forced=False)
            dloss = getattr(ds, "dream_loss", None)
            if (dloss is not None and isinstance(dloss, torch.Tensor)
                    and dloss.requires_grad and loss is not None):
                loss = loss + 0.3 * dloss
        except Exception as e:  # noqa: BLE001 — L8
            # P543-包4b: 原裸吞 pass —— DreamTimeModel 想象损失未并入主 loss。
            # 设计内降级（注释自承"保持原行为"），warning 让运维可见。
            _logger.warning(
                "[P543] DreamTimeModel 想象损失未并入 degraded=no_dream_loss impact=loss_missing_dream_component err=%s",
                str(e)[:160])
        return loss

    # ── 内建评估（修复3：LQ8 覆盖率/平均长度/KL 随训练产出） ──

    def evaluate(self, engine: Any, n_samples: int = 8, max_len: int = 64,
                 temperature: float = 0.5, top_k: int = 10) -> Dict[str, Any]:
        """生成采样 → LQ8 覆盖率（生成字符∩语料）/平均长度/KL vs 语料

        复用 LQ 指标逻辑（_tmp_lang_quality_train LQ5/LQ6）；
        L8：bridge/core/语料不可用 → {"ok": False}，不 crash。
        """
        self._stats["evals"] += 1
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        from common.L4_0_engines.cognitive.realtime_training_data import (
            RealtimeTrainingData)
        bridge = E2ELanguageBridge.get_instance()
        core = self._resolve_core(engine)
        if (not getattr(bridge, "_enabled", False) or core is None
                or not hasattr(core, "concept_decoder")):
            return {"ok": False, "reason": "bridge/core 不可用"}
        rtd = RealtimeTrainingData.get_instance()
        corpus = getattr(rtd, "_corpus_lines", None) or []
        texts = corpus[:n_samples] if corpus else []
        if not texts:
            for _ in range(n_samples):
                b = rtd.next_batch()
                if b and b.get("text"):
                    texts.append(b["text"])
        if not texts:
            return {"ok": False, "reason": "无语料样本"}
        with torch.no_grad():
            gen_texts: List[str] = []
            for t in texts:
                r = bridge.generate_with_intent(core, t, max_len=max_len,
                                                temperature=temperature,
                                                top_k=top_k)
                if r:
                    gen_texts.append(r["text"])

        def _dist(text: str) -> Dict[str, float]:
            d: Dict[str, float] = {}
            for ch in text:
                if ch in " \n":
                    continue
                d[ch] = d.get(ch, 0) + 1
            total = sum(d.values()) or 1
            return {k: v / total for k, v in d.items()}

        corpus_dist = _dist("".join(texts))
        gen_dist = _dist("".join(gen_texts))
        gen_chars = set(gen_dist)
        corpus_chars = set(corpus_dist)
        coverage = (len(gen_chars & corpus_chars)
                    / max(1, len(gen_chars)))
        common_chars = gen_chars & corpus_chars
        kl = 0.0
        if common_chars:
            for ch in common_chars:
                p = gen_dist.get(ch, 0) + 1e-10
                q = corpus_dist.get(ch, 0) + 1e-10
                kl += p * math.log(p / q)
        avg_len = (float(sum(len(t) for t in gen_texts)) / max(1, len(gen_texts))
                   if gen_texts else 0.0)
        return {
            "ok": True,
            "n_gen": len(gen_texts),
            "coverage": round(coverage, 3),        # LQ8：生成字符来自语料
            "avg_len": round(avg_len, 2),          # LQ6：平均生成长度
            "kl": round(kl, 4),                    # 生成分布 vs 语料
            "samples": gen_texts[:4],
        }

    def get_stats(self) -> Dict[str, Any]:
        return {"all_phases": self._all_phases,
                "calls": self._stats["calls"],
                "degraded": self._stats["degraded"],
                "evals": self._stats["evals"],
                "phase_loss": dict(self._stats["phase_loss"])}


__all__ = ["PhaseLossDispatcher"]

