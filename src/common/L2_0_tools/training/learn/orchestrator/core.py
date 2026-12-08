from __future__ import annotations

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.learn.orchestrator.types import LearnPhase, LearnTrace
from .learner import LearnerMixin

_logger = get_logger("learn_orchestrator")
_l = logging.getLogger(__name__)


class UnifiedLearnOrchestrator(LearnerMixin):
    """(P37 审计：项目共61个Orchestrator类。UnifiedLearnOrchestrator是统一学习编排器(L2)，继承LearnerMixin，整合联网学习+意识驱动学习+数据管理。)"""

    def __init__(self, data_dir: Optional[str] = None):
        self.name = self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._data_dir = data_dir or "data"
        self._web_engine: Any = None
        self._consciousness: Any = None
        self._execution_system: Any = None
        self._integrated_consciousness: Any = None
        self._tianshu: Any = None
        self._kg: Any = None
        self._real_fetcher: Any = None
        self._web_storage: Any = None
        self._slice_storage: Any = None
        self._tracer: Any = None
        self._ready = False
        self._demand_engine: Any = None
        self._pending_goals: List[str] = []
        self._last_sensory: Optional[np.ndarray] = None
        self._trainer: Any = None
        self._last_train_result: Dict[str, Any] = {}
        self._auto_train_thread: Optional[Any] = None
        self._auto_train_running: bool = False
        self._continuous_learner: Any = None
        self._hilbert_bridge: Any = None
        self._closed_loop_orchestrator: Any = None
        self._emergence_middleware: Any = None
        self._unified_training: Any = None
        self._auto_cycles: int = 0
        # [P506] 训练推理循环间隔机制（负载节流，配置化）：
        # 自动/感知来源（无 user_instruction）的学习循环做间隔节流，
        # 避免空转学习（concept/triple≈0）高频占用 CPU，挤占感知注入/SSE/服务响应
        self._last_learn_ts: float = 0.0
        self._learn_cycle_interval_s: float = 8.0

    def bootstrap(self) -> bool:
        import os
        base = os.path.join(self._data_dir, "learn")
        os.makedirs(os.path.join(base, "slices"), exist_ok=True)
        os.makedirs(os.path.join(base, "web"), exist_ok=True)
        os.makedirs(os.path.join(base, "weights"), exist_ok=True)

        self._bootstrap_web_engine(base)
        self._bootstrap_consciousness(base)
        self._bootstrap_hilbert_bridge()
        self._bootstrap_integrated_consciousness()
        self._bootstrap_emergence_middleware()
        self._bootstrap_closed_loop_orchestrator()
        self._bootstrap_tianshu()
        self._bootstrap_trainer(base)
        self._bootstrap_continuous_learner()

        self._ready = True
        return True

    def _bootstrap_web_engine(self, base: str):
        try:
            # [2026-10-08 路径修正] SliceStorage/KnowledgeGraph 已迁移到 L3_0_base
            # models_cognitive（slice.feature / kg.graph）——旧路径
            # vision.pipeline.cognitive 导入必 ImportError → except 把整个联网引擎
            # （web_engine/web_storage/kg）置 None → FETCH/INJECT 全 skipped
            # （概念=0 三元组=0 的另一半根因：装配失败被整体吞掉）。
            from common.L3_0_base.models_cognitive.slice.feature import SliceStorage
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            from common.L3_0_base.models_cognitive.web_learning.event import WebLearningStorage
            from common.L3_0_base.models_cognitive.web_learning.engine import WebLearningEngine
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            from common.L3_0_base.models_cognitive.kg.tracer import KnowledgeTracer

            self._slice_storage = SliceStorage(data_dir=os.path.join(base, "slices"))
            self._web_storage = WebLearningStorage(data_dir=os.path.join(base, "web"))
            self._kg = KnowledgeGraph()
            self._kg.initialize()
            # [kg-persist] 加载历史 KG 数据（best-effort）
            try:
                from common.L5_0_core.path_canon import path_canon
                kg_path = path_canon.canonicalize("data/knowledge/knowledge_graph.json")
                if os.path.exists(kg_path) and hasattr(self._kg, "load_from_file"):
                    self._kg.load_from_file(kg_path)
                    _logger.info("[kg-persist] 加载历史KG: %s entities=%d", kg_path, self._kg.get_entity_count())
            except Exception as e:
                _logger.debug("[kg-persist] 加载历史KG失败（忽略）: %s", e)
            self._web_engine = WebLearningEngine(
                web_storage=self._web_storage,
                slice_storage=self._slice_storage,
                kg=self._kg,
            )
            self._real_fetcher = RealWebFetcher()
            self._web_engine.set_fetch_function(self._real_fetcher.fetch)
            self._tracer = KnowledgeTracer(self._web_storage, kg=self._kg)
            _logger.info("[learn] WebLearningEngine + RealWebFetcher 就绪")
        except Exception as e:
            _logger.warning("[learn] 联网引擎不可用: %s", e)
            self._web_engine = None
            self._real_fetcher = None

    def _bootstrap_consciousness(self, base: str):
        try:
            from common.L3_0_base.models_cognitive.cognitive.execution_loop import (
                CognitiveConsciousnessMatrix,
                CognitiveExecutionSystem,
            )
            self._consciousness = CognitiveConsciousnessMatrix(
                time_steps=20, entity_dim=128, relation_dim=64, state_dim=256
            )
            self._execution_system = CognitiveExecutionSystem()
            _logger.info("[learn] CognitiveConsciousnessMatrix(128D/256D) 就绪")
        except Exception as e:
            # [本专项] 原仅 WARNING 吞掉异常类型/堆栈，装配失败不可定位，下游 Bridge
            # 每 tick 重复报「意识矩阵未就绪」。升级 ERROR + 完整 traceback：
            # ImportError=依赖路径缺失；MemoryError=20x128x64x256 矩阵分配失败；
            # 其余构造异常按堆栈定位。
            self._consciousness = None
            self._execution_system = None
            _l.exception(
                "[learn] 认知意识矩阵装配失败 [%s]: %s — 下游感知注入将持续报"
                "「意识矩阵未就绪」，请按 traceback 根因修复",
                type(e).__name__, e,
            )

    def _bootstrap_hilbert_bridge(self):
        try:
            from common.L4_0_engines.cognitive.integrations.bridges.hilbert.realtime import HilbertRealtimeBridge
            self._hilbert_bridge = HilbertRealtimeBridge(
                hilbert_dim=64, evo_dt=0.05, coherence_target=0.65,
                coherence_low=0.3, coherence_high=0.85, stability_threshold=5.0)
            _logger.info("[learn] HilbertRealtimeBridge(64D) 就绪 — 量子包裹实时注入已激活")
            if self._consciousness is not None and self._hilbert_bridge.is_ready:
                self._consciousness.link_hilbert_space(self._hilbert_bridge._hilbert)
                _logger.info("[learn] CognitiveConsciousnessMatrix ← linked → HilbertConsciousnessSpace")
        except Exception as e:
            _logger.warning("[learn] Hilbert实时桥不可用: %s", e)
            self._hilbert_bridge = None

    def _bootstrap_integrated_consciousness(self):
        try:
            from common.L4_1_models.cognitive.frequency.memory.system import (
                IntegratedConsciousnessSystem,
            )
            self._integrated_consciousness = IntegratedConsciousnessSystem()
            if self._consciousness is not None:
                self._integrated_consciousness.set_consciousness(self._consciousness)
            _logger.info("[learn] IntegratedConsciousnessSystem 就绪")
        except Exception as e:
            _logger.warning("[learn] 频率记忆系统不可用: %s", e)
            self._integrated_consciousness = None

    def _bootstrap_emergence_middleware(self):
        try:
            from common.L4_0_engines.cognitive.consciousness.integrations.emergence_middleware import (
                EmergenceMiddleware)
            self._emergence_middleware = EmergenceMiddleware()
            loaded = self._emergence_middleware.load_or_init()
            if self._consciousness is not None:
                self._emergence_middleware.wrap_consciousness_matrix(self._consciousness)
                _logger.info("[learn] 涌现中间件已注入 — 每次 update() 触发三元涌现")
        except Exception as e:
            _logger.debug("[learn] 涌现中间件跳过: %s", e)

    def _bootstrap_closed_loop_orchestrator(self):
        try:
            from common.L4_0_engines.cognitive.orchestrators.closed.loop.orchestrator import ClosedLoopOrchestrator
            self._closed_loop_orchestrator = ClosedLoopOrchestrator(system=None)
            _logger.info("[learn] 闭环编排器就绪 — 意识→推理→训练→学习 四环统一调度")
        except Exception as e:
            _logger.debug("[learn] 闭环编排器跳过: %s", e)

    def _bootstrap_tianshu(self):
        try:
            import importlib
            from common.L1_0_definitions.brand import get_c4_brand_path
            path = get_c4_brand_path("KnowledgeEngine")
            if not path:
                raise ImportError("KnowledgeEngine brand_path 未配置")
            mod = importlib.import_module(f"{path}.__init__")
            TianshuSystem = getattr(mod, "TianshuSystem", None)
            if TianshuSystem is None:
                raise ImportError("TianshuSystem not found in KnowledgeEngine")
            self._tianshu = TianshuSystem()
            self._tianshu.bootstrap()
            if self._consciousness is not None:
                self._tianshu.bind_matrix(self._consciousness)
            _logger.info("[learn] TianshuSystem 就绪")
        except Exception as e:
            _logger.warning("[learn] 天书系统不可用: %s", e)
            self._tianshu = None

    def _bootstrap_trainer(self, base: str):
        try:
            from common.L2_0_tools.training.learn_trainer import get_learn_trainer
            self._trainer = get_learn_trainer(data_dir=self._data_dir)
            _logger.info("[learn] LearnTrainer(256→128→64→256 自编码) 就绪 step=%d",
                         self._trainer._step)

            from common.L2_0_tools.training.unified.training.system import get_unified_training
            self._unified_training = get_unified_training()
            existing = {
                "cognitive_consciousness_matrix": self._consciousness,
                "learn_orchestrator": self,
                "knowledge_graph": self._kg,
                "lite_trainer": self._trainer,
            }
            registered = self._unified_training.boot(existing_modules=existing)
            _logger.info("[learn] UnifiedTrainingSystem 就绪: %d组件注册", registered)
        except Exception as e:
            _logger.warning("[learn] 训练器不可用: %s", e)
            self._trainer = None
            self._unified_training = None

    def _bootstrap_continuous_learner(self):
        try:
            from common.L4_0_engines.evolution.continuous.learner import ContinuousLearner
            self._continuous_learner = ContinuousLearner(kg=self._kg)
            _logger.info("[learn] ContinuousLearner(视觉+触觉+力控→KG+波值+记忆) 就绪")
        except Exception as e:
            _logger.warning("[learn] 持续学习器不可用: %s", e)

    def _ensure_demand_engine(self):
        if self._demand_engine is not None:
            return
        try:
            from common.L5_0_core.demand_engine import DEMAND_ENGINE
            self._demand_engine = DEMAND_ENGINE
            _logger.info("[learn] DemandEngine 就绪")
        except Exception as e:
            _logger.warning("[learn] DemandEngine 不可用: %s", e)

    def is_ready(self) -> bool:
        return self._ready

    def _ensure_learn_interval(self) -> None:
        """读训练循环间隔配置（P506 配置化节流；配置路由失败 → 默认 8s，零回归）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("services/training/learn_orchestrator") or {}
            self._learn_cycle_interval_s = float(cfg.get("learn_cycle_interval_s", 8.0))
        except Exception:
            self._learn_cycle_interval_s = 8.0

    def run_learn_cycle(self, goal: str,
                        source_type: str = "explore",
                        sensory_input: Optional[np.ndarray] = None,
                        user_instruction: Optional[str] = None) -> LearnTrace:
        trace = LearnTrace(
            goal=goal,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        # [P506] 训练推理循环间隔机制：自动/感知来源（无 user_instruction）节流。
        # 感知高频空转学习（concept/triple≈0）会占满 CPU，挤占感知注入/SSE/服务响应，
        # 故自动来源距上次完整学习小于间隔时跳过重计算；用户指令（user_instruction 非空）不节流。
        if user_instruction is None:
            self._ensure_learn_interval()
            now = time.time()
            if now - self._last_learn_ts < self._learn_cycle_interval_s:
                trace.phases.append(LearnPhase(name="THROTTLED", status="throttled"))
                return trace
            self._last_learn_ts = now
        _logger.info("=" * 60)
        _logger.info("[learn] 开始学习循环: %s", goal)
        _logger.info("=" * 60)

        phase1 = self._phase_perception()
        trace.phases.append(phase1)
        phase2 = self._phase_fetch(goal, source_type)
        trace.phases.append(phase2)
        phase3 = self._phase_inject(goal, source_type)
        trace.phases.append(phase3)
        phase4 = self._phase_consciousness(goal, sensory_input, user_instruction)
        trace.phases.append(phase4)
        phase5 = self._phase_memory(goal)
        trace.phases.append(phase5)
        phase6 = self._phase_tianshu(goal)
        trace.phases.append(phase6)

        self._collect_trace_stats(trace)
        _logger.info("[learn] 学习循环完成: 概念=%d, 三元组=%d, 能量=%.3f",
                     trace.total_concepts_learned, trace.total_triples_injected,
                     trace.consciousness_energy)
        return trace

    def run_emerge_demands(self) -> List[str]:
        self._ensure_demand_engine()
        if self._demand_engine is None:
            return []
        sensory = self._get_real_sensory()
        self._demand_engine.update(sensory)
        # [unified-source] 读取统一检测（worker优先，回退桌面线）
        try:
            from common.L5_2_services.api.stream.server.dashboard_runtime import get_unified_detections
            uni = get_unified_detections()
            dets = uni.get("detections", [])
            labels = [d.get("class") for d in dets if d.get("class")]
            if labels and hasattr(self._demand_engine, "observe_labels"):
                self._demand_engine.observe_labels(labels)
        except Exception as e:
            _logger.warning("run_emerge_demands 操作失败: %s", e)
        goals = self._demand_engine.generate_demands()
        new_goals = []
        for g in goals:
            nl = g.natural_language
            if nl not in self._pending_goals:
                self._pending_goals.append(nl)
                new_goals.append(nl)
        if new_goals:
            _logger.info("[EMERGE] 意识涌现 %d 个新目标: %s", len(new_goals), new_goals[0][:60])
        return new_goals

    def pop_emerging_goals(self) -> List[str]:
        goals = list(self._pending_goals[:5])
        self._pending_goals = self._pending_goals[5:]
        return goals

    def get_demand_state(self) -> Dict:
        self._ensure_demand_engine()
        if self._demand_engine is None:
            return {"energy": 0, "entropy": 0, "latest_goals": []}
        return self._demand_engine.get_state()

    def _phase_perception(self) -> LearnPhase:
        """[2026-10-08 感知概念接入] 消费运行时感知状态中的真实检测概念

        AutonomousPerceptionLoop（L5，桌面截图→YOLO）每 tick 把检测对象写入
        server_runtime.json 的 autonomous_perception.last_detections（与 dashboard
        同源文件通道，L2 不直接依赖 L5/L4 对象）。学习循环在此读取真实感知概念
        （如 cell phone）→ 概念信号向量 → 意识矩阵更新。感知无检测 → 显式
        skipped(unavailable)，不假装产出（规则 R：能运行无效果=假）。

        此阶段使"检测→概念"真实进入学习产出，补上感知→认知→学习链路的
        最后一环（此前 learn 只吃联网 web_engine，感知概念流完全不被消费）。
        """
        t0 = time.time()
        phase = LearnPhase(name="PERCEPTION")
        try:
            from common.L5_2_services.api.stream.server.dashboard_runtime import (
                get_unified_detections,
            )
            uni = get_unified_detections()
            dets = uni.get("detections", []) or []
            concepts = [d.get("class") for d in dets if d.get("class")]
            if not concepts:
                phase.status = "skipped"
                phase.error = f"感知无检测（统一来源={uni.get('source','?')}）"
                phase.duration_ms = (time.time() - t0) * 1000
                return phase

            # 去重保留 Top-8
            seen, ordered = set(), []
            for c in concepts:
                if c not in seen:
                    seen.add(c)
                    ordered.append(c)
                if len(ordered) >= 8:
                    break
            concepts = ordered

            # 概念 → 256D 信号向量（与 INJECT 的 kg_signal 同款字符哈希手法）
            sig = np.zeros(256, dtype=np.float32)
            for c in concepts:
                idx = sum(ord(ch) for ch in c) % 200 + 16
                sig[idx % 256] = min(1.0, sig[idx % 256] + 0.3)
            if self._consciousness is not None:
                self._consciousness.update(
                    sig, attention=None, residual=True, residual_weight=0.15)

            # [2026-10-08 感知→记忆] 检测概念落 KG：实体 + 与当前目标的关系。
            # KG 装配已修复（迁移后路径），此处把真实感知概念写入知识图谱，
            # 使检测对象成为可查询记忆（此前概念只进意识矩阵、永不落记忆）。
            kg_written = 0
            if self._kg is not None:
                for c in concepts:
                    try:
                        if self._kg.add_entity(c, {"source": "perception"}):
                            kg_written += 1
                        if self._kg.add_relation(c, "observed_during", goal):
                            kg_written += 1
                    except Exception as e:
                        _logger.debug("[PERCEPTION] KG 写入 %s: %s", c, e)
            # [kg-persist] 写入后落盘（best-effort）
            if kg_written > 0 and self._kg is not None and hasattr(self._kg, "save_to_file"):
                try:
                    from common.L5_0_core.path_canon import path_canon
                    kg_path = path_canon.canonicalize("data/knowledge/knowledge_graph.json")
                    os.makedirs(os.path.dirname(kg_path), exist_ok=True)
                    self._kg.save_to_file(kg_path)
                except Exception as e:
                    _logger.debug("[kg-persist] 保存KG失败（忽略）: %s", e)
            # [kg-consume] 检索消费：查每个概念的相邻关系，证明KG被读
            kg_related = {}
            if self._kg is not None and hasattr(self._kg, "query"):
                for c in concepts[:3]:
                    try:
                        hit = self._kg.query(c)
                        if hit:
                            kg_related[c] = len(hit) if isinstance(hit, list) else 1
                    except Exception as e:
                        _logger.warning("_phase_perception 操作失败: %s", e)
                if kg_related:
                    _logger.info("[PERCEPTION] KG检索消费: %s", kg_related)
            # [kg-align] 消费世代-KG对应关系（config-gated）
            gen_kg_map = {}
            try:
                from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
                wr = WeightRegistry()
                consume = True  # 默认开，可被配置关闭
                try:
                    from common.L3_0_base.config.config_router import load_yaml_config
                    _cfg = load_yaml_config("weight_registry") or {}
                    consume = _cfg.get("kg_alignment", {}).get("consume_generation_map", True)
                except Exception as e:
                    _logger.warning("_phase_perception 操作失败: %s", e)
                if consume:
                    m = wr.get_kg_generation_map()
                    if m.get("by_model"):
                        gen_kg_map = m["by_model"]
                        _logger.info("[PERCEPTION] 世代-KG对应: %s", gen_kg_map)
            except Exception as e:
                _logger.warning("_phase_perception 操作失败: %s", e)
            phase.output = {
                "concepts": concepts,
                "source": "perception",
                "concept_count": len(concepts),
                "kg_written": kg_written,
                "kg_related": kg_related,
                "gen_kg_map": gen_kg_map,
            }
            phase.status = "ok"
            _logger.info(
                "[PERCEPTION] 感知概念 %d 个入学习 (KG写入%d): %s",
                len(concepts), kg_written, ", ".join(concepts[:5]))
        except Exception as e:
            phase.status = "error"
            phase.error = str(e)
            _logger.debug("[PERCEPTION] %s", e)
        phase.duration_ms = (time.time() - t0) * 1000
        return phase

    def _phase_fetch(self, goal: str, source_type: str) -> LearnPhase:
        t0 = time.time()
        phase = LearnPhase(name="FETCH")
        try:
            from common.L3_0_base.models_cognitive.web_learning.event import KnowledgeSource
            ks_map = {
                "explore": KnowledgeSource.SEARCH_ENGINE,
                "deepen": KnowledgeSource.WIKIPEDIA,
                "verify": KnowledgeSource.ACADEMIC,
            }
            ks = ks_map.get(source_type, KnowledgeSource.SEARCH_ENGINE)
            if self._web_engine is None:
                phase.status = "skipped"
                phase.error = "联网引擎未就绪"
                phase.duration_ms = (time.time() - t0) * 1000
                return phase
            event, feature_slice, weight_snap_id = self._web_engine.learn(
                query_text=goal, trigger_reason=source_type,
                source_type=ks, current_weights=None, meta_state=None,
            )
            phase.output = {
                "event_id": event.event_id if event else "none",
                "concepts": event.new_concepts if event else [],
                "triples": event.triple_count if event else 0,
                "source": ks.value,
            }
            phase.status = "ok"
        except Exception as e:
            phase.status = "error"
            phase.error = str(e)
            _logger.warning("[FETCH] %s", e)
        phase.duration_ms = (time.time() - t0) * 1000
        return phase

    def _phase_inject(self, goal: str, source_type: str) -> LearnPhase:
        t0 = time.time()
        phase = LearnPhase(name="INJECT")
        try:
            if self._web_storage is None or self._kg is None:
                phase.status = "skipped"
                phase.error = "WebStorage 或 KG 未就绪"
                phase.duration_ms = (time.time() - t0) * 1000
                return phase
            recent_events = self._web_storage.get_recent(n=10)
            total_triples = 0
            # [2026-10-08 接口修正] KG 实际接口为 get_entity_count（entity_count 不存在，
            # 旧 hasattr 检查静默得 0——统计永远显示 0 实体）
            kg_entities = self._kg.get_entity_count() if hasattr(self._kg, "get_entity_count") else 0
            kg_relations = self._kg.get_edge_count() if hasattr(self._kg, "get_edge_count") else 0
            kg_signal = np.zeros(256, dtype=np.float32)
            triples_count = 0
            for ev in recent_events:
                total_triples += ev.triple_count
                for triple in getattr(ev, 'triples', []) or []:
                    if triples_count >= 128:
                        break
                    s = str(triple)[:200]
                    idx = sum(ord(c) for c in s) % 200 + 16
                    kg_signal[idx % 256] = min(1.0, kg_signal[idx % 256] + 0.3)
                    triples_count += 1
            if triples_count > 0 and self._trainer is not None:
                try:
                    self._trainer.train_step(kg_signal)
                except Exception as e:
                    _l.debug("learn-4: %s", e)
            phase.output = {
                "recent_events": len(recent_events),
                "total_triples_injected": total_triples,
                "kg_nodes": kg_entities,
                "kg_edges": kg_relations,
                "kg_signal_triples": triples_count,
            }
            phase.status = "ok"
        except Exception as e:
            phase.status = "error"
            phase.error = str(e)
            _logger.warning("[INJECT] %s", e)
        phase.duration_ms = (time.time() - t0) * 1000
        return phase

    def _phase_consciousness(self, goal: str,
                             sensory_input: Optional[np.ndarray],
                             user_instruction: Optional[str]) -> LearnPhase:
        t0 = time.time()
        phase = LearnPhase(name="CONSCIOUSNESS")
        try:
            if self._consciousness is None:
                phase.status = "skipped"
                phase.error = "意识矩阵未就绪"
                phase.duration_ms = (time.time() - t0) * 1000
                return phase
            if sensory_input is None:
                sensory_input = self._get_real_sensory()
            attention_vec = self._extract_attention_from_model()
            stability = self._get_verification_stability()
            beta = self._get_beta_coefficient()
            hilbert_result = None
            if self._hilbert_bridge is not None and sensory_input is not None:
                try:
                    hilbert_result = self._hilbert_bridge.feed(sensory_input)
                except Exception as e:
                    _l.debug("learn-5: %s", e)
            hilbert_stability = hilbert_result.stability_factor if hilbert_result else stability
            self._consciousness.update(sensory_input, attention=attention_vec,
                                        residual=True, residual_weight=hilbert_stability * 0.25)
            c_state = self._consciousness.get_consciousness_state()
            train_result = {}
            if self._trainer is not None and sensory_input is not None:
                try:
                    scaled_input = sensory_input * beta
                    train_result = self._trainer.train_step(scaled_input)
                    self._last_train_result = train_result
                except Exception as e:
                    _l.debug("learn-7: %s", e)
            if hilbert_result is not None and getattr(hilbert_result, 'consistency', 1.0) < 0.6:
                self._retrain_from_verification_failure(
                    sensory_input, getattr(hilbert_result, 'consistency', 0.5))
            exec_result = None
            if self._execution_system is not None and user_instruction:
                try:
                    exec_result = self._execution_system.full_cycle(sensory_input, user_instruction)
                except Exception as e:
                    _l.debug("learn-7: %s", e)
            dom_freq = c_state.get("dominant_frequency", (0, 0))
            if isinstance(dom_freq, tuple):
                dom_freq = float(dom_freq[0]) if len(dom_freq) > 0 else 0.0
            phase.output = {
                "energy": float(c_state.get("energy", 0.0)),
                "dominant_freq": dom_freq,
                "entropy": float(c_state.get("entropy", 0.0)),
                "executed": exec_result is not None,
                "train_step": train_result.get("step", 0),
                "train_loss": train_result.get("loss_avg_50", -1),
                "train_is_learning": train_result.get("is_learning", False) if isinstance(train_result, dict) else False,
            }
            if hilbert_result is not None:
                phase.output["hilbert"] = hilbert_result.to_dict()
            phase.status = "ok"
        except Exception as e:
            phase.status = "error"
            phase.error = str(e)
            _logger.warning("[CONSCIOUSNESS] %s", e)
        phase.duration_ms = (time.time() - t0) * 1000
        return phase

    def _phase_memory(self, goal: str) -> LearnPhase:
        t0 = time.time()
        phase = LearnPhase(name="MEMORY")
        try:
            if self._integrated_consciousness is None:
                phase.status = "skipped"
                phase.error = "频率记忆系统未就绪"
                phase.duration_ms = (time.time() - t0) * 1000
                return phase
            sensory = self._get_real_sensory()[:128].astype(np.float32)
            memory_result = self._integrated_consciousness.update_and_record(sensory)
            narrative = self._integrated_consciousness.get_memory_narrative()
            phase.output = {
                "memory_id": memory_result.get("memory_id", "none"),
                "sequence": memory_result.get("sequence", 0),
                "narrative_preview": narrative[:150] if narrative else "",
            }
            phase.status = "ok"
        except Exception as e:
            phase.status = "error"
            phase.error = str(e)
            _logger.warning("[MEMORY] %s", e)
        phase.duration_ms = (time.time() - t0) * 1000
        return phase

    def _phase_tianshu(self, goal: str) -> LearnPhase:
        t0 = time.time()
        phase = LearnPhase(name="TIANSHU")
        try:
            if self._tianshu is None:
                phase.status = "skipped"
                phase.error = "天书系统未就绪"
                phase.duration_ms = (time.time() - t0) * 1000
                return phase
            self._tianshu.ingest_text(goal, source="learn_orchestrator")
            if self._web_storage is not None:
                recent = self._web_storage.get_recent(n=5)
                for ev in recent:
                    for triple in getattr(ev, "extracted_triples", []):
                        self._tianshu.ingest_structured({
                            "entity": triple.get("subject", ""),
                            "entity_type": "concept",
                            "relations": [{"predicate": triple.get("predicate", ""),
                                           "object": triple.get("object", "")}],
                            "confidence": triple.get("confidence", 0.5),
                            "source": "web_learning",
                        })
            stats = self._tianshu.get_stats()
            phase.output = {
                "tianshu_entities": stats.get("entity_count", 0),
                "tianshu_relations": stats.get("relation_count", 0),
            }
            phase.status = "ok"
        except Exception as e:
            phase.status = "error"
            phase.error = str(e)
            _logger.warning("[TIANSHU] %s", e)
        phase.duration_ms = (time.time() - t0) * 1000
        return phase

    def search_web(self, query: str) -> Dict[str, Any]:
        if self._real_fetcher is not None:
            return self._real_fetcher.fetch(query)
        return {"summary": "", "urls": [], "source": "offline"}

    def get_consciousness_state(self) -> Dict[str, Any]:
        if self._consciousness is None:
            return {"status": "unavailable"}
        return self._consciousness.get_consciousness_state()
