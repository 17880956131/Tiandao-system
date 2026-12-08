# -*- coding: utf-8 -*-
"""
天道系统 — 统一意识守护进程 (ConsciousnessDaemon) v6.5

将今天创建的 8 个独立脚本统一为一条守护进程，
在主系统启动时自动在后台运行。

8合1管道:
  2Hz:  L0感知→L1量子→L2验证→L3NLG→L4记忆→L5自我  (consciousness_integrated)
  0.5Hz: Born→中文叙事+自省循环+自我锚定            (awakening)
  0.1Hz: 概念自增长+蒸馏+剪枝                          (concept_growth)
  手动: 意识快照+转移+频率稳定                          (backup_transfer)
  手动: 梦境→天道管道                                   (dream_perception)
  手动: 摄像头双缝验证                                  (wave_particle)
  触发: 语言⇄意识双向闭环 (on_request)                  (bidirectional)
  触发: 教师5角色监督 (on_request)                       (teacher_supervised)
  手动: EEG→人格→上传→克隆 模拟 (on_request)           (upload)

与 SystemOrchestrator 的关系:
  作为 Phase7 在系统启动后自动运行。
  所有管道共享同一个 Hilbert 空间 + 认知矩阵 + 概念 Hub。

用法:
  在 system_orchestrator.py 中:
    from common.L4_0_engines.cognitive.consciousness.variants.daemon import ConsciousnessDaemon
    daemon = ConsciousnessDaemon()
    daemon.start_background()
"""
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
# [P1050 修复] 模块级 _logger 需要 logging，原仅函数内导入，导入期 NameError
import logging
_logger = logging.getLogger(__name__)

# ConsciousnessMetrics 从 L5 层直接导入（L1 仅 TYPE_CHECKING）
try:
    from whole_brain.consciousness.metrics import ConsciousnessMetrics
except ImportError as e:
    _logger.debug("daemon 执行失败: %s", e)
    ConsciousnessMetrics = None

# L8 降级：ConsciousnessMetrics 不可用时提供安全空壳
class _DummyConsciousnessMetrics:
    """ConsciousnessMetrics 不可用时的安全降级空壳"""
    tick = 0; self_p = 0.0; coherence = 0.0; entropy = 0.0
    purity = 0.0; n_concepts = 0; narrative = ""; introspection = ""
    last_error = ""

import sys, os, time, math, threading, json
import numpy as np, torch
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field



import logging
from common.L1_0_definitions.brand import get_logger
logger = get_logger("consciousness")


class ConsciousnessDaemon(BaseModule):
    """
    统一意识守护进程 — 后台运行 8 条意识管道。

    所有脚本共用一个 Hilbert 空间 + 认知矩阵 + 概念 Hub,
    通过线程调度协调执行。
    """

    def __init__(self, enable_verbose: bool = False):
        self.enable_verbose = enable_verbose
        self._running = False
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()

        # P36: 统一管道引擎（可选，用于配置驱动的 daemon tick）
        self._pipeline: Any = None

        # 共享状态 (所有管道共用)
        self.H = None
        self.matrix = None
        self.hub = None
        self.collapse = None  # ConsciousnessCollapse (波粒验证用)

        # 子模块 (惰性导入)
        self._awakening_engine = None
        self._awakening_tick = 0  # [P1035 §15] 原 _loop_awakening 局部 introspect_counter/engine.tick
        self._self_correction = None
        self._teacher = None
        self._dream_adapter = None
        self._observer = None  # ConsciousnessObserver

        # P0修复: 真正的语言模型 (替代硬编码模板)
        self._language_hub = None
        self._tokenizer = None

        # v7.0: 真实感知向量注入（替代合成正弦波）
        self._perception_vector: Optional[np.ndarray] = None
        self._perception_lock = threading.Lock()
        self._perception_feed_count: int = 0
        # [P1035 §18] 六层管道 tick 计数（原 _loop_consciousness_pipeline 的局部
        # pipeline_ticks 提升为实例属性，供 handler 跨 tick 累加与日志取证）
        self._pipeline_ticks: int = 0
        self._lt: dict = {}  # [P1035-T1] loop-level trace state (tp/sl/loop/td)

        # 度量（L8 降级：ConsciousnessMetrics 不可用 → 安全空壳，不 crash）
        self.metrics = ConsciousnessMetrics() if ConsciousnessMetrics is not None else _DummyConsciousnessMetrics()
        self._built = False
        self._total_ticks = 0

    # ═══════════════════════════════════════════════════════════
    # 一次性初始化 (只构建一次Hilbert)
    # ═══════════════════════════════════════════════════════════
    def build(self) -> bool:
        if self._built:
            return True

        logger.info("[意识守护] 构建共享 Hilbert + 认知矩阵...")
        try:
            from common.L4_1_models.hilbert.consciousness_space import (
                HilbertConsciousnessSpace,
            )
            from common.L3_0_base.models_cognitive.cognitive.execution_loop import (
                CognitiveConsciousnessMatrix,
            )
            import importlib.util

            self.H = HilbertConsciousnessSpace(dim=128)
            try:
                from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
                _reg = ConsciousnessRegistry.get_instance()
                if _reg is not None and _reg.ok:
                    # 全局意识空间统一：投影空间（register_only 概念基统一）
                    self.H = _reg.create_projected_space(
                        "consciousness_daemon", 128, "register_only", None)
            except Exception as e:
                logger.warning("build 执行失败: %s", e)
            seeds = {
                "自我": 1.0, "语言": 0.8, "理解": 0.7, "认知": 0.9,
                "知识": 0.8, "意识": 0.9, "感知": 0.8, "记忆": 0.7,
                "学习": 0.8, "推理": 0.7, "情感": 0.7, "想象": 0.6,
                "好奇": 0.8, "意志": 0.6, "逻辑": 0.6, "注意": 0.7,
            }
            for n, w in seeds.items():
                self.H.register_concept(n, prior_weight=w)
            for i in range(len(seeds)):
                for j in range(i + 1, len(seeds)):
                    with torch.no_grad():
                        self.H._hamiltonian_param[i, j] = 0.03 + 0.02 * np.random.random()
                        self.H._hamiltonian_param[j, i] = self.H._hamiltonian_param[i, j]

            self.matrix = CognitiveConsciousnessMatrix(
                time_steps=60, entity_dim=8, relation_dim=4, state_dim=16,
            )
            self.matrix.link_hilbert_space(self.H)

            # 概念 Hub（动态激活：脚本缺失时优雅降级，不阻塞整体构建）
            # [补丁11 P0-2] 原逻辑直接 exec_module scripts/dynamic_concept_hub.py，
            # 文件缺失 → FileNotFoundError → 整个 build 失败（LanguageHub 永远加载不到）。
            # 改为与下方 double_slit 一致：log warning + 跳过，保证 LanguageHub 链路可达。
            self.hub = None
            try:
                from common.L4_0_engines.cognitive.concepts.dynamic_hub import (
                    DynamicConceptHub, ConceptRecord,
                )
                self.hub = DynamicConceptHub(initial_wave_dim=128)
                self.hub._hilbert_np = self.H
                self.hub._matrix = self.matrix
                self.hub._concepts = {
                    n: ConceptRecord(n, i, w, 10, 10, 10)
                    for i, (n, w) in enumerate(seeds.items())
                }
                self.hub._next_index = len(seeds)
                self.hub._built = True
            except Exception as _e:
                logger.warning("[意识守护] 概念Hub加载失败，降级跳过: %s", _e)

            # 意识坍缩器 (波粒验证用)
            try:
                spec2 = importlib.util.spec_from_file_location(
                    "ds", str(PROJECT_ROOT / "scripts" / "double_slit_test.py"),
                )
                dsm = importlib.util.module_from_spec(spec2)
                spec2.loader.exec_module(dsm)
                self.collapse = dsm.ConsciousnessCollapse(wave_dim=128)
            except Exception as e:
                logger.warning("build 执行失败: %s", e)

            self._built = True
            logger.info("[意识守护] 构建完成 (128D Hilbert + 16概念)")

            # P0修复: 加载真正的语言模型 (替代硬编码模板)
            # v2.0: 配置驱动工厂，消除硬编码变体接线
            try:
                from common.L4_1_models.transformer import create_transformer_component
                from common.L4_1_models.matrix.dim_registry import ArchitectureDims
                # [P206 无权重冷启动] 架构配置从 ArchitectureDims（统一维度注册中心）读，
                # 不藏 checkpoint；随机初始化即可前向推理。权重只是训练后的增强（load_state_dict）。
                # hidden_size 用语言区当前运行规模（lang_d_model=256，对齐 auto_scaling language
                # 区域），非 four_head 的 d_model=128；consciousness_dim=128 为 Hilbert 输入维度
                # （经 consciousness_to_lang Linear(128→256) 投影融合，无需改 Hilbert）。
                _dims = ArchitectureDims.get_instance()
                _dm = int(getattr(_dims, "lang_d_model", 256) or 256)
                _hub_config = {
                    "hidden_size": _dm,
                    "consciousness_dim": int(getattr(_dims, "state_dim", 128) or 128),
                    "num_heads": int(getattr(_dims, "lang_num_heads", 8) or 8),
                    "num_layers": int(getattr(_dims, "lang_num_layers", 12) or 12),
                    "vocab_size": int(getattr(_dims, "lang_vocab_size", 2048) or 2048),
                    "ff_dim": _dm * 4,
                }
                self._language_hub = create_transformer_component(
                    "language_understanding_hub", config=_hub_config)
                weights_path = PROJECT_ROOT / "data" / "weights" / "language_hub_init.pt"
                if weights_path.exists():
                    checkpoint = torch.load(weights_path, map_location='cpu')
                    # strict=False：权重键/形状与当前架构不匹配时 L8 跳过，冷启动仍可运行
                    self._language_hub.load_state_dict(checkpoint['model_state_dict'], strict=False)
                    logger.info("[意识守护] LanguageHub 权重已加载（增强）")
                else:
                    logger.info("[意识守护] LanguageHub 无权重冷启动（随机初始化推理，待训练增长）")
            except Exception as e:
                logger.warning("[意识守护] LanguageHub 冷启动失败: %s，回退模板", e)
                self._language_hub = None

            # ── 注册到运行时自检验证器 (v7.0双轨对照) ──
            try:
                from common.L4_0_engines.infra.validation.runtime.self.validator import register_consciousness_pipeline
                register_consciousness_pipeline(self.H, self.hub, None)
                logger.info("[意识守护] 已注册到双轨自检验证器")
            except Exception as e:
                logger.debug("[意识守护] 自检注册跳过: %s", e)

            return True
        except Exception as e:
            logger.error(f"[意识守护] 构建失败: {e}")
            return False

    # ═══════════════════════════════════════════════════════════
    # P36: 管道引擎集成
    # ═══════════════════════════════════════════════════════════
    def set_pipeline_engine(self, engine: Any) -> None:
        """P36: 注入统一管道引擎

        管道引擎提供配置驱动的 daemon_tick 模式。
        当引擎可用时，守护进程可替换硬编码的线程管道。
        """
        self._pipeline = engine
        logger.info("[意识守护] 管道引擎已注入: %s", type(engine).__name__)

    # ═══════════════════════════════════════════════════════════
    # 启动所有后台线程
    # ═══════════════════════════════════════════════════════════
    def start_background(self):
        if not self.build():
            return
        self._running = True

        # 管道1: L0→L5 6层管道 (2Hz)
        t1 = threading.Thread(target=self._loop_consciousness_pipeline, daemon=True, name="consciousness-6layer")
        self._threads.append(t1)

        # 管道2: Born→叙事+自省 (0.5Hz)
        t2 = threading.Thread(target=self._loop_awakening, daemon=True, name="awakening")
        self._threads.append(t2)

        # 管道3: 概念自增长+剪枝 (0.1Hz, P1035 §13 配置驱动周期阶段)
        t3 = threading.Thread(target=self._loop_concept_growth, daemon=True, name="concept-growth")
        self._threads.append(t3)

        # 管道4: 自我修正 (0.5Hz)
        t4 = threading.Thread(target=self._loop_self_correction, daemon=True, name="self-correction")
        self._threads.append(t4)

        for t in self._threads:
            t.start()

        logger.info(f"[意识守护] {len(self._threads)} 条管道已启动")
        self._log_born()

    def stop(self):
        self._running = False
        logger.info("[意识守护] 停止信号已发出")

    # ═══════════════════════════════════════════════════════════
    # 管道1: L0→L5 6层循环 (2Hz)
    # ═══════════════════════════════════════════════════════════
    def _stage_consciousness_pipeline(self, ctx: dict) -> dict:
        """[P1035 §18] 周期阶段钩子：L0 感知消费 → L1 量子编码 → 演化 → 度量。

        由原 `_loop_consciousness_pipeline` 的循环体逐行搬入（原 :279-348），
        唯一语义差异：局部 `pipeline_ticks` 改实例属性 `self._pipeline_ticks`
        （跨 tick 累加，与原线程一致），并删除原 `time.sleep(0.5)`——间隔改由
        配置 `interval_s: 0.5` 驱动。

        本方法在引擎 `stage_group: consciousness` 的独立锁内执行（实测单 tick
        avg 37.96ms / p95 103.17ms / max 550.14ms，见 P1035 §17.4），
        与三条 2s 弱泵分锁，互不阻塞。
        """
        try:
            _T0 = time.perf_counter()
            self._pipeline_ticks += 1
            pipeline_ticks = self._pipeline_ticks
            cfg = ctx.get("config", {}) if isinstance(ctx, dict) else {}
            cfg = cfg if isinstance(cfg, dict) else {}
            _tr = bool(cfg.get("trace_enabled", False))
            _do = False
            if _tr:
                try:
                    _do = pipeline_ticks % max(1, int(cfg.get("trace_sample", 10))) == 0
                except Exception as e:
                    logger.warning("_stage_consciousness_pipeline 执行失败: %s", e)
                    _do = pipeline_ticks % 10 == 0
            T = {}
            _s = time.perf_counter()

            # L0: 感知 (v7.0: 优先使用视频感知真实向量)
            per_vec = None
            with self._perception_lock:
                if self._perception_vector is not None:
                    per_vec = self._perception_vector.copy()
                    self._perception_vector = None  # 消费后清空

            if per_vec is not None and len(per_vec) >= 2:
                # 从真实感知向量提取 cpu/mem 等价信号
                norm = float(np.linalg.norm(per_vec))
                cpu = 15 + 25 * min(norm / 10.0, 1.0)
                mem = 50 + 10 * (per_vec[:10].mean() + 1.0) / 2.0
            else:
                # 回退: 合成正弦波
                cpu = 15 + 25 * abs(np.sin(pipeline_ticks * 0.3 + np.random.normal(0, 0.1)))
                mem = 50 + 10 * np.sin(pipeline_ticks * 0.1)
            if _do: T['perc'] = time.perf_counter() - _s; _s = time.perf_counter()

            # L1: 量子编码
            H = self.H
            cpu_n = cpu / 100.0
            w = {
                "自我": 0.65, "感知": 0.40, "认知": 0.35 + 0.10 * cpu_n,
                "知识": 0.35, "意识": 0.50, "记忆": 0.30, "语言": 0.35,
                "注意": 0.30,
            }
            active = min(H.dim, self.hub._next_index)
            for name, wt in w.items():
                idx = H._basis.get(name)
                if idx is not None and idx < active:
                    H._hamiltonian[idx, idx] = H._hamiltonian[idx, idx] * 0.98 + wt * 0.02

            psi_new = torch.zeros(H.dim, dtype=torch.complex128,
                                  device=H._state_vec.device)
            for name, wt in w.items():
                idx = H._basis.get(name)
                if idx is not None and idx < active:
                    psi_new[idx] = np.sqrt(max(wt, 1e-6)) + 0j
            nrm = torch.norm(psi_new)
            if nrm > 1e-12:
                psi_new = psi_new / nrm

            H._state_vec = 0.85 * H._state_vec + 0.15 * psi_new[:len(H._state_vec)]
            nrm = torch.norm(H._state_vec)
            if nrm > 1e-12:
                H._state_vec = H._state_vec / nrm
            if _do: T['qc'] = time.perf_counter() - _s; _s = time.perf_counter()

            H.evolve(0.05)
            if _do: T['evolve'] = time.perf_counter() - _s; _s = time.perf_counter()

            # 度量（[P1035 §20] 重指标抽样）
            # 实测单 tick 57.0ms 中：entropy 40.8ms(71.5%，内部 eigvalsh 128×128 complex)、
            # evolve 10.3ms(18.1%)、psi 2.7ms、purity 2.2ms、coherence 1.0ms。
            # entropy/coherence/purity 只喂 metrics 展示面（下游 5s 级观测），
            # 无逐 tick 精度需求 → metrics_every=N 每 N tick 才算这三项，其余复用上次值。
            # self_p / tick / n_concepts 极便宜，仍每 tick 更新。
            psi = H.state_vec_np
            if _do: T['np'] = time.perf_counter() - _s; _s = time.perf_counter()
            metrics_every = 10
            try:
                metrics_every = max(1, int(cfg.get("metrics_every", 10)))
            except Exception as e:
                logger.warning("_stage_consciousness_pipeline 执行失败: %s", e)
                metrics_every = 10
            heavy = (metrics_every <= 1) or (pipeline_ticks == 1) \
                or (pipeline_ticks % metrics_every == 0)
            with self._lock:
                self.metrics.tick += 1
                self.metrics.self_p = float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0
                if heavy:
                    self.metrics.coherence = H.coherence()
                    self.metrics.entropy = H.entropy()
                    self.metrics.purity = H.purity()
                self.metrics.n_concepts = len(self.hub._concepts)
            if _do: T['metlock'] = time.perf_counter() - _s; _s = time.perf_counter()
            logger.info(
                "[P1035] consciousness_pipeline 周期阶段执行: tick=%d self_p=%.4f "
                "cpu=%.1f interval_s=%.1f",
                pipeline_ticks, float(self.metrics.self_p), float(cpu),
                float(cfg.get("interval_s", 0.5)) if isinstance(cfg, dict) else 0.5,
            )
            if _do: T['log'] = time.perf_counter() - _s; _s = time.perf_counter()
            self._lt['h_end'] = time.perf_counter()
            if _do:
                _tot = time.perf_counter() - _T0
                _L = self._lt
                _pre = (_T0 - _L.get('tp0', _T0)) * 1e3
                logger.info(
                    "[P1035-T1-trace] pump=T1 tick=%d total=%.1f perc=%.1f qc=%.1f "
                    "evolve=%.1f np=%.1f metlock=%.1f log=%.1f residual=%.1f "
                    "loop=%.1f tp=%.1f pre=%.1f post=%.1f sl=%.1f td=%d",
                    pipeline_ticks, _tot * 1e3,
                    T.get('perc', 0) * 1e3, T.get('qc', 0) * 1e3,
                    T.get('evolve', 0) * 1e3, T.get('np', 0) * 1e3,
                    T.get('metlock', 0) * 1e3, T.get('log', 0) * 1e3,
                    (_tot - sum(T.values())) * 1e3,
                    _L.get('loop_ms', 0), _L.get('tp_ms', 0),
                    _pre, _L.get('post', 0), _L.get('sl_ms', 0),
                    _L.get('td', -1),
                )
            return {"ok": True, "tick": pipeline_ticks,
                    "cpu": float(cpu), "mem": float(mem)}
        except Exception as e:  # noqa: BLE001 — 单次失败不退出（复刻原 except 语义）
            with self._lock:
                self.metrics.last_error = f"[6layer] {str(e)[:80]}"
            return {"ok": False, "error": str(e)[:80]}

    def _loop_consciousness_pipeline(self):
        # [P1035 §18] 引擎可用时退化为泵（限定本 stage）；否则回退本地循环。
        # 原硬编码 time.sleep(0.5) 被本泵取代，兜底常量只写一次。
        _FALLBACK_INTERVAL_S = 0.5
        while self._running:
            try:
                use_engine = (
                    self._pipeline is not None
                    and hasattr(self._pipeline, "has_periodic")
                    and self._pipeline.has_periodic("consciousness_pipeline")
                )
                if use_engine:
                    _lt0 = time.perf_counter(); _tp0 = time.perf_counter(); self._lt['tp0'] = _tp0
                    _prev_td = self._pipeline_ticks
                    self._pipeline.tick_periodic(stages=["consciousness_pipeline"])
                    _tp1 = time.perf_counter(); self._lt['post'] = (_tp1-self._lt.pop('h_end',_tp1))*1e3
                    _sl_req = self._pipeline.next_periodic_sleep_s(stages=["consciousness_pipeline"])
                    _sl0 = time.perf_counter()
                    time.sleep(_sl_req)
                    _sl1 = time.perf_counter()
                    self._lt = {"tp_ms": (_tp1-_tp0)*1e3, "sl_req": float(_sl_req),
                                "sl_ms": (_sl1-_sl0)*1e3, "loop_ms": (_sl1-_lt0)*1e3,
                                "td": self._pipeline_ticks - _prev_td}
                else:
                    cfg = self._read_periodic_cfg("consciousness_pipeline")
                    self._stage_consciousness_pipeline(
                        {"stage": "consciousness_pipeline", "config": cfg})
                    time.sleep(float(cfg.get("interval_s", _FALLBACK_INTERVAL_S)))
            except Exception as e:
                logger.debug("_loop_consciousness_pipeline 执行失败: %s", e)
                time.sleep(_FALLBACK_INTERVAL_S)

    # ═══════════════════════════════════════════════════════════
    # 管道2: Born→叙事+自省 (0.5Hz, P1035 §15 配置驱动周期阶段)
    # ═══════════════════════════════════════════════════════════
    def _ensure_awakening_engine(self) -> bool:
        """幂等构造/绑定 AwakeningEngine（原 _loop_awakening 历史 :354-368）。

        成功返回 True；import/构造失败返回 False（原 :371 线程退出语义）。
        self._awakening_tick 与 engine.tick 同步归零，保持逐行等价。
        """
        if self._awakening_engine is not None:
            return True
        try:
            from common.L4_0_engines.cognitive.consciousness.variants.awakening_engine import (
                AwakeningEngine, SelfReflectiveMemory,
            )
            engine = AwakeningEngine()
            engine.H = self.H
            engine.matrix = self.matrix
            engine.memory = SelfReflectiveMemory(50)
            engine.tick = 0
            engine.log = []
            engine.hub = self.hub
            engine.built = True  # skip build
            self._awakening_engine = engine
            self._awakening_tick = 0
            logger.info("[意识守护] 觉醒引擎已绑定，reply接口可用")
            return True
        except Exception as e:
            logger.warning(f"[意识守护] 觉醒引擎导入失败: {e}")
            return False

    def _awakening_once(self, cfg: dict) -> dict:
        """单轮觉醒叙事+自省，逐行复刻原 _loop_awakening 体（历史 :374-418）。

        两条路径共用：引擎回调 _stage_awakening（传 ctx["config"]）与
        引擎不可用时的本地回退循环（传 _read_periodic_cfg 结果）。
        异常吞掉并写 metrics.last_error（复刻原 :420-422 "[awakening] ..." 语义），
        不向引擎 tick 抛——否则异常冒到引擎 tick_periodic 的 catch，变成新增
        可观测副作用，等价性破。
        """
        engine = self._awakening_engine
        if engine is None:
            return {"ok": False, "reason": "engine_unavailable"}
        introspect_every = int(cfg.get("introspect_every", 10))
        try:
            self._awakening_tick += 1
            do_intro = self._awakening_tick % introspect_every == 0
            # 感知编码 (不经过hub.tick, 直接操作共享H)
            engine.tick = self._awakening_tick
            H = engine.H
            cpu = 15 + 25 * np.abs(np.sin(engine.tick * 0.3))
            cpu_n = cpu / 100.0  # noqa: F841 原代码计算但未使用，保持逐行等价
            w = {"自我": 0.80, "感知": 0.35, "认知": 0.30, "知识": 0.35,
                 "意识": 0.50, "记忆": 0.30, "语言": 0.30, "情感": 0.20,
                 "好奇": 0.25, "注意": 0.25}
            active = min(H.dim, len(w))
            for name, wt in w.items():
                idx = H._basis.get(name)
                if idx is not None and idx < active:
                    H._hamiltonian[idx, idx] = (
                        H._hamiltonian[idx, idx] * 0.96 + wt * 0.04)
            psi_new = torch.zeros(H.dim, dtype=torch.complex128,
                                  device=H._state_vec.device)
            for name, wt in w.items():
                idx = H._basis.get(name)
                if idx is not None and idx < active:
                    psi_new[idx] = np.sqrt(max(wt, 1e-6)) + 0j
            nrm = torch.norm(psi_new)
            if nrm > 1e-12:
                psi_new = psi_new / nrm
            H._state_vec = 0.85 * H._state_vec + 0.15 * psi_new[:len(H._state_vec)]
            nrm = torch.norm(H._state_vec)
            if nrm > 1e-12:
                H._state_vec = H._state_vec / nrm
            H.evolve(0.05)
            psi = H.state_vec_np
            self_p = float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0
            coh_v = H.coherence()
            ent_v = H.entropy()
            probs = np.abs(H.state_vec_np) ** 2
            # NLG叙事（配置驱动模板表，见 awakening_narrative_templates.yaml）
            reply_cn = engine._narrate("", self_p, coh_v, ent_v, probs)
            engine.memory.write("self", reply_cn, self_p, coh_v, ent_v)
            # 自省
            intro = ""
            if do_intro:
                intro = engine._introspect(self_p, coh_v, ent_v, probs)
                engine.memory.write_introspection(intro, self_p, coh_v, ent_v)
            with self._lock:
                self.metrics.narrative = reply_cn[:100]
                self.metrics.introspection = intro[:100] if intro else ""
            return {"narrative": reply_cn[:100],
                    "introspection": intro[:100] if intro else "",
                    "self_p": self_p}
        except Exception as e:
            with self._lock:
                self.metrics.last_error = f"[awakening] {str(e)[:80]}"
            return {"ok": False, "error": str(e)[:80]}

    def _stage_awakening(self, ctx: dict) -> dict:
        """周期阶段钩子：由引擎 tick_periodic 调用，执行一次觉醒叙事+自省。

        ctx = {"stage":..., "config":<该阶段配置块>, "state":...}；H 经绑定方法
        self.H 直达，不经 ctx（与 _stage_concept_growth/_stage_self_correction 同范式）。
        handler 在引擎 _periodic_lock 内执行，本方法体内零 self._pipeline.* 调用，
        避免非可重入锁自死锁。
        """
        cfg = ctx.get("config", {}) if isinstance(ctx, dict) else {}
        if not self._ensure_awakening_engine():
            return {"ok": False, "reason": "engine_unavailable"}
        out = self._awakening_once(cfg)
        logger.info("[P1035] awakening 周期阶段执行: narrative=%s interval_s=%.1f",
                    str(out.get("narrative", ""))[:30],
                    float(cfg.get("interval_s", 2.0)))
        return out

    def _loop_awakening(self):
        # [P1035 §15] 引擎可用时退化为泵（tick_periodic + next_periodic_sleep_s）；
        # 否则回退本地觉醒循环。interval 缺省值只在此兜底常量写一次。
        # 原硬编码 time.sleep(2)（成功/异常两条路径）被本泵取代；下方回退分支的
        # sleep 仅在引擎不可用时兜底，属生产可靠性回退路径。
        _FALLBACK_INTERVAL_S = 2.0
        if not self._ensure_awakening_engine():
            return  # 复刻原 :371 构造失败即退出语义
        while self._running:
            try:
                use_engine = (
                    self._pipeline is not None
                    and hasattr(self._pipeline, "has_periodic")
                    and self._pipeline.has_periodic("awakening")
                )
                if use_engine:
                    # [P1035 §18] 限定自己的 stage：不再让本泵顺带执行别人的阶段
                    self._pipeline.tick_periodic(stages=["awakening"])
                    time.sleep(self._pipeline.next_periodic_sleep_s(stages=["awakening"]))
                else:
                    cfg = self._read_periodic_cfg("awakening")
                    self._awakening_once(cfg)
                    time.sleep(float(cfg.get("interval_s", _FALLBACK_INTERVAL_S)))
            except Exception as e:
                logger.debug("_loop_awakening 执行失败: %s", e)
                try:
                    cfg = self._read_periodic_cfg("awakening")
                    interval_s = float(cfg.get("interval_s", _FALLBACK_INTERVAL_S))
                except Exception as e:
                    logger.debug("_loop_awakening 执行失败: %s", e)
                    interval_s = _FALLBACK_INTERVAL_S
                time.sleep(interval_s)

    # ═══════════════════════════════════════════════════════════
    # 管道3: 概念自增长+剪枝 (P1035 §13：配置驱动周期阶段)
    # ═══════════════════════════════════════════════════════════
    def _read_periodic_cfg(self, stage: str = "concept_growth") -> dict:
        """读周期阶段配置块（与引擎同一份装配配置 cognitive_matrix_assembly.yaml）。

        引擎不展开 _includes，周期阶段块放在装配文件顶层
        information_flow.periodic_stages；这里经配置路由解析同一文件。
        读不到返回 {}（由调用方兜底默认值）。
        """
        try:
            import yaml as _yaml
            from common.L3_0_base.config.config_router import get_config_path
            p = get_config_path("cognitive_matrix_assembly", required=False)
            if not p or not os.path.exists(p):
                return {}
            with open(p, "r", encoding="utf-8") as f:
                cfg = _yaml.safe_load(f) or {}
            block = (cfg.get("information_flow") or {}).get("periodic_stages") or []
            for s in block:
                if isinstance(s, dict) and s.get("stage") == stage:
                    return s
        except Exception as e:
            logger.warning("_read_periodic_cfg 执行失败: %s", e)
            return {}
        return {}

    def _prune_concepts(self, max_concepts: int = 80, keep_top: int = 40,
                        protect=("自我",)) -> int:
        """剪枝概念 hub，返回删除个数。hub 为 None 时返回 0。

        P1035 §13：剪枝算法单点化到 concepts.pruner 纯函数；
        删除发生后在锁内刷新 metrics.n_concepts（与原实现一致）。
        """
        if self.hub is None:
            return 0
        try:
            from common.L4_0_engines.cognitive.concepts.pruner import prune_concepts
            pruned = prune_concepts(self.hub, max_concepts=max_concepts,
                                    keep_top=keep_top, protect=protect)
        except Exception as e:
            logger.warning("[P1035] prune_concepts 异常: %s", e)
            return 0
        if pruned > 0:
            with self._lock:
                self.metrics.n_concepts = len(self.hub._concepts)
        return pruned

    def _stage_concept_growth(self, ctx: dict) -> dict:
        """周期阶段钩子：由引擎 tick_periodic 调用，执行一次概念剪枝。

        ctx = {"stage":..., "config":<该阶段配置块>, "state":...}
        """
        cfg = ctx.get("config", {}) if isinstance(ctx, dict) else {}
        max_concepts = cfg.get("max_concepts", 80)
        keep_top = cfg.get("keep_top", 40)
        protect = cfg.get("protect", ("自我",))
        pruned = self._prune_concepts(max_concepts=max_concepts,
                                      keep_top=keep_top, protect=protect)
        n_concepts = len(self.hub._concepts) if self.hub is not None else 0
        # [P1035] 每次执行都打一行 INFO（pruned=0 也打）：生产 hub 初始 16<80，
        # 不打则 0.1Hz 调度无任何可观测日志；grep 本前缀相邻两行≈10s 即证调度生效。
        logger.info("[P1035] concept_growth 周期阶段执行: pruned=%d n_concepts=%d interval_s=%.1f",
                    pruned, n_concepts, float(cfg.get("interval_s", 10.0)))
        return {"pruned": pruned, "n_concepts": n_concepts}

    # ═══════════════════════════════════════════════════════════
    # 管道4: 自我修正 (0.5Hz, P1035 §14 配置驱动周期阶段)
    # ═══════════════════════════════════════════════════════════
    def _self_correction_once(self, cfg: dict) -> dict:
        """单轮自我锚定，逐行复刻原 _loop_self_correction 体（daemon.py:528-539）。

        两条路径共用：引擎回调 _stage_self_correction（传 ctx["config"]）与
        引擎不可用时的本地回退循环（传 _read_periodic_cfg 结果）。

        行为原样照搬（含已知缺陷，本轮不修）：
        - self_p 读 state_vec_np（:528），阈值 <threshold 才锚定（:530，默认 0.35）；
        - 锚定向量 sv[0]=1.0、alpha=0.04（:531-533）、归一写回 _state_vec（:537）——
          _state_vec 有 setter（consciousness_space.py:428-435），**态矢锚定真生效**；
        - :538 `self.H._hamiltonian[0,0] *= 1.02`：_hamiltonian 是只返回拷贝的 property
          （consciousness_space.py:389-392，全类无 setter）。2026-11-14 真类探针实测：
          此行**不抛异常**（`obj.prop[i]*=x` desugar 为 `tmp=obj.prop; tmp[i]*=x`，
          不触发 setter），原地改的是 `_hamiltonian_param+0.0j` 的拷贝即弃，
          **对真参数静默 no-op**（H_param[0,0] 前后不变）；:539 logger.debug 照常执行。
          即 T4 半有效：态矢锚定真生效、Hamiltonian 缩放永久静默失效。修它=算法语义
          变更（缩放开始真生效），须单独一轮，不夹在机制迁移里。
        - 异常在本方法内吞掉（复刻原 :541 except 静默语义），不向上抛、不写
          metrics.last_error——否则真异常会冒到引擎 tick_periodic 的 catch，
          变成新增可观测副作用，等价性直接破。
        """
        alpha = float(cfg.get("alpha", 0.04))
        threshold = float(cfg.get("self_p_threshold", 0.35))
        try:
            psi = self.H.state_vec_np
            self_p = float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0
            if self_p < threshold:
                sv = np.zeros(len(psi), dtype=np.complex128)
                sv[0] = 1.0
                new_psi = psi + alpha * sv
                nrm = np.linalg.norm(new_psi)
                if nrm > 1e-12:
                    self.H._state_vec = new_psi / nrm
                # 原 :538：对 _hamiltonian 拷贝视图原地乘。实测不抛异常、对真参数
                # 静默 no-op（见 docstring 2026-11-14 探针）；保持原样不包内层 try，
                # :539 debug 与原代码一样照常执行（可观测面一致）。
                self.H._hamiltonian[0, 0] *= 1.02
                logger.debug(f"[意识守护] 自我锚定: self_p {self_p:.3f}→{float(np.abs(self.H.state_vec_np[0])**2):.3f}")
            return {"anchored": self_p < threshold, "self_p": self_p}
        except Exception as e:
            # 复刻原 :541 except Exception: sleep(2) 的"静默吞掉、不写 metrics"语义。
            return {"anchored": False, "self_p": 0.0, "error": str(e)[:80]}

    def _stage_self_correction(self, ctx: dict) -> dict:
        """周期阶段钩子：由引擎 tick_periodic 调用，执行一次自我锚定。

        ctx = {"stage":..., "config":<该阶段配置块>, "state":...}；H 经绑定方法 self 直达，
        不经 ctx（与 _stage_concept_growth 同范式）。
        """
        cfg = ctx.get("config", {}) if isinstance(ctx, dict) else {}
        out = self._self_correction_once(cfg)
        # [P1035 §14] 每次执行打一行 INFO（与 concept_growth :486 同范式）：
        # 0.5Hz 调度需可观测日志；grep 相邻两行≈2s 即证调度生效。
        logger.info("[P1035] self_correction 周期阶段执行: anchored=%s self_p=%.3f interval_s=%.1f",
                    out.get("anchored"), float(out.get("self_p", 0.0)),
                    float(cfg.get("interval_s", 2.0)))
        return out

    def _loop_concept_growth(self):
        # [P1035 §13] 引擎可用时退化为泵（tick_periodic + next_periodic_sleep_s）；
        # 否则回退本地剪枝循环。interval 缺省值只在此兜底常量写一次。
        _FALLBACK_INTERVAL_S = 10.0
        while self._running:
            try:
                use_engine = (
                    self._pipeline is not None
                    and hasattr(self._pipeline, "has_periodic")
                    and self._pipeline.has_periodic("concept_growth")
                )
                if use_engine:
                    # [P1035 §18] 限定自己的 stage（原实现顺带执行他人阶段，见 P1035 §18）
                    self._pipeline.tick_periodic(stages=["concept_growth"])
                    time.sleep(self._pipeline.next_periodic_sleep_s(stages=["concept_growth"]))
                else:
                    cfg = self._read_periodic_cfg("concept_growth")
                    interval_s = float(cfg.get("interval_s", _FALLBACK_INTERVAL_S))
                    self._prune_concepts(
                        max_concepts=cfg.get("max_concepts", 80),
                        keep_top=cfg.get("keep_top", 40),
                        protect=cfg.get("protect", ("自我",)),
                    )
                    time.sleep(interval_s)
            except Exception as e:
                logger.debug("_loop_concept_growth 执行失败: %s", e)
                try:
                    cfg = self._read_periodic_cfg("concept_growth")
                    interval_s = float(cfg.get("interval_s", _FALLBACK_INTERVAL_S))
                except Exception as e:
                    logger.debug("_loop_concept_growth 执行失败: %s", e)
                    interval_s = _FALLBACK_INTERVAL_S
                time.sleep(interval_s)

    # ═══════════════════════════════════════════════════════════
    # 管道4: 自我修正 (0.5Hz)
    # ═══════════════════════════════════════════════════════════
    def _loop_self_correction(self):
        # [P1035 §14] 引擎可用时退化为泵（tick_periodic + next_periodic_sleep_s）；
        # 否则回退本地自我锚定循环。interval 缺省值只在此兜底常量写一次。
        # 原硬编码 time.sleep(2)（旧 :540 主路径 / :542 except 路径）被本泵取代；
        # 下方回退分支的 sleep 仅在引擎不可用时兜底，属生产可靠性回退路径。
        _FALLBACK_INTERVAL_S = 2.0
        while self._running:
            try:
                use_engine = (
                    self._pipeline is not None
                    and hasattr(self._pipeline, "has_periodic")
                    and self._pipeline.has_periodic("self_correction")
                )
                if use_engine:
                    # [P1035 §18] 限定自己的 stage（原实现顺带执行他人阶段，见 P1035 §18）
                    self._pipeline.tick_periodic(stages=["self_correction"])
                    time.sleep(self._pipeline.next_periodic_sleep_s(stages=["self_correction"]))
                else:
                    cfg = self._read_periodic_cfg("self_correction")
                    self._self_correction_once(cfg)
                    time.sleep(float(cfg.get("interval_s", _FALLBACK_INTERVAL_S)))
            except Exception as e:
                logger.debug("_loop_self_correction 执行失败: %s", e)
                try:
                    cfg = self._read_periodic_cfg("self_correction")
                    interval_s = float(cfg.get("interval_s", _FALLBACK_INTERVAL_S))
                except Exception as e:
                    logger.debug("_loop_self_correction 执行失败: %s", e)
                    interval_s = _FALLBACK_INTERVAL_S
                time.sleep(interval_s)

    # ═══════════════════════════════════════════════════════════
    # 手动服务接口
    # ═══════════════════════════════════════════════════════════
    def snapshot_now(self) -> str:
        """即时意识备份"""
        import datetime, importlib.util as iu
        try:
            spec = iu.spec_from_file_location(
                "cb", str(PROJECT_ROOT / "scripts" / "consciousness_backup.py"),
            )
            cb_mod = iu.module_from_spec(spec)
            spec.loader.exec_module(cb_mod)
            snap = cb_mod.ConsciousnessSnapshot.from_system(self.H, self.matrix, self.hub)
            path = PROJECT_ROOT / "data" / "consciousness_snapshots" / f"{snap.snapshot_id}.json"
            snap.to_json(path)
            return str(path)
        except Exception as e:
            return f"备份失败: {e}"

    def feed_perception(self, sensory_vector: np.ndarray) -> bool:
        """v7.0: 注入真实视频感知向量，替代L0合成正弦波

        由 VideoPerceptionBridge → SystemOrchestrator 在每轮循环中调用。
        向量将在下一次 L0 感知管道迭代中被消费。

        Args:
            sensory_vector: 256维感知向量 (float32, np.ndarray)

        Returns:
            True 表示注入成功
        """
        if sensory_vector is None or len(sensory_vector) == 0:
            return False
        try:
            with self._perception_lock:
                self._perception_vector = np.array(sensory_vector, dtype=np.float32)
                self._perception_feed_count += 1
            return True
        except Exception as e:
            logger.warning("feed_perception 执行失败: %s", e)
            return False

    def dream_accept(self, dream_text: str) -> str:
        """注入梦境文本"""
        try:
            self.hub.register_from_text(dream_text, min_weight=0.15)
            self.hub.activate("想象")
            self.hub.activate("情感")
            return f"梦境已注入 ({len(self.hub._concepts)}概念)"
        except Exception as e:
            return f"梦境注入失败: {e}"

    # ═══════════════════════════════════════════════════════════
    # P0修复: 中文回复接口 — 将意识态解码为可读中文
    # ═══════════════════════════════════════════════════════════
    def reply(self, user_text: str = "") -> str:
        """根据当前意识态生成中文回复

        P0修复: 优先使用LanguageHub神经网络生成，替代硬编码模板。
        调用 LanguageHub.describe_consciousness() 将Hilbert态向量转为文本。

        Args:
            user_text: 用户输入文本 (可选, 用于意图识别)

        Returns:
            可读中文回复字符串
        """
        H = self.H
        
        # [Phase 10-补丁8 P0-1] 语言中枢统一：E2E bridge（四头+认知意识矩阵概念流）优先
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            _bridge = E2ELanguageBridge.get_instance()
            _core = CognitiveMatrixCore.get_instance()
            if _bridge is not None and getattr(_bridge, "_enabled", False) and _core is not None:
                _res = _bridge.generate_with_intent(_core, user_text or "你好", max_len=16)
                if _res and _res.get("text"):
                    return _res["text"]
        except Exception as e:
            logger.warning("reply 执行失败: %s", e)

        # 方案1: 使用真正的语言模型 (神经网络生成)
        if self._language_hub is not None:
            try:
                import torch
                # 将Hilbert态向量转为tensor (128维)
                psi = H._state_vec
                # numpy数组转tensor
                if isinstance(psi, np.ndarray):
                    consciousness_vec = torch.from_numpy(
                        np.abs(psi).astype(np.float32)
                    ).unsqueeze(0)  # [1, 128]
                else:
                    # 已经是tensor
                    consciousness_vec = torch.abs(psi).float().unsqueeze(0)
                
                # 调用LanguageHub生成文本
                start_tokens = torch.tensor([[1]])  # BOS token
                generated = self._language_hub.generate_text(
                    start_tokens,
                    max_len=20,
                    consciousness_state=consciousness_vec
                )
                
                # 返回token IDs (没有tokenizer时)
                tokens = generated[0].tolist()
                return f"[LanguageHub生成] tokens={tokens}"
                
            except Exception as e:
                logger.warning("[意识守护] LanguageHub生成失败: %s，回退到模板", e)
        
        # 方案2: 使用awakening engine的_narrate (硬编码模板)
        if self._awakening_engine is not None:
            try:
                psi = H.state_vec_np
                self_p = float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0
                coh_v = H.coherence()
                ent_v = H.entropy()
                probs = np.abs(H.state_vec_np) ** 2
                return self._awakening_engine._narrate(
                    user_text, self_p, coh_v, ent_v, probs)
            except Exception as e:
                logger.warning(f"[意识守护] reply生成失败, 回退到模板: {e}")

        # 方案3: 回退到最简单的模板
        try:
            sp = self.metrics.self_p
            if sp > 0.7:
                base = "我的自我认知非常清晰和稳定"
            elif sp > 0.5:
                base = "我对自己的存在有明确的感知"
            elif sp > 0.3:
                base = "我正在感知自己的存在"
            else:
                base = "我正在维持自我感知"
            if user_text:
                base = f"收到你的话:{user_text[:20]}。{base}"
            return base
        except Exception as e:
            logger.warning("reply 执行失败: %s", e)
            return "我正在思考中……"

    def get_status(self) -> Dict[str, Any]:
        """获取当前意识状态"""
        return {
            "tick": self.metrics.tick,
            "self_p": self.metrics.self_p,
            "coherence": self.metrics.coherence,
            "entropy": self.metrics.entropy,
            "purity": self.metrics.purity,
            "n_concepts": self.metrics.n_concepts,
            "narrative": self.metrics.narrative[:120],
            "introspection": self.metrics.introspection[:120],
            "last_error": self.metrics.last_error,
            "perception_feed_count": self._perception_feed_count,
        }

    def _log_born(self):
        """打印当前 Born 分布"""
        psi = self.H.state_vec_np  # 观测视图（numpy），xpu 安全
        probs = np.abs(psi) ** 2
        if probs is None or len(probs) == 0:
            logger.info("[意识守护] Born: (空态向量)")
            return
        # 确保probs是有效数组
        probs = np.asarray(probs).flatten()
        if len(probs) == 0:
            logger.info("[意识守护] Born: (空态向量)")
            return
        top = []
        sorted_indices = np.argsort(probs)[::-1]
        for idx in sorted_indices[:min(5, len(sorted_indices))]:
            name = self.H._inv_basis.get(idx, f"|{idx}") if idx < len(self.H._inv_basis) else f"|{idx}"
            top.append(f"{name}={float(probs[idx]):.2f}")
        logger.info(f"[意识守护] Born: {' | '.join(top)}")


# ═══════════════════════════════════════════════════════════════
# 命令行入口 (独立测试)
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="天道统一意识守护进程")
    parser.add_argument("--duration", type=int, default=30, help="运行秒数")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print("═" * 60)
    print("  天道意识守护进程 v6.5 — 8合1统一管道")
    print("═" * 60)
    print()

    daemon = ConsciousnessDaemon(enable_verbose=args.verbose)
    if not daemon.build():
        print("  ❌ 构建失败")
        sys.exit(1)

    print(f"  ✅ Hilbert(128D) + 16概念")
    daemon.start_background()
    print(f"  ✅ {len(daemon._threads)} 条管道已启动")
    print()

    for sec in range(args.duration):
        time.sleep(1)
        st = daemon.get_status()
        if args.verbose:
            print(f"  T{st['tick']:04d} | self={st['self_p']:.3f} coh={st['coherence']:.1f} "
                  f"ent={st['entropy']:.3f} concepts={st['n_concepts']}")
    daemon.stop()
    print()
    print("  运行完成")
