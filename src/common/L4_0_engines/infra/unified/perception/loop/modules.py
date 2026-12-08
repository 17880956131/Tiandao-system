# -*- coding: utf-8 -*-
"""
UnifiedPerceptionLoop 模块管理与延迟加载 (Mixin)

职责:
  - 构造函数初始化
  - module_integration.yaml 配置驱动导入
  - 降级到硬编码后备
  - 所有子模块的 @property 懒加载访问器
  - scan_hardware / history 基础属性
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import importlib
import logging
from common.L1_0_definitions.brand import get_logger
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import (
    LoopPhase, LoopResult, PerceptionData, CognitiveState,
    ActionPlan, FeedbackData, VerificationReport, InputVerificationReport,
)
from common.L4_0_engines.infra.backup.adaptive.frequency.attention import (
    AdaptiveFrequencyAttention,
)
from common.L2_0_tools.plugins.agent.plugin.registry import PluginManager

logger = logging.getLogger("UnifiedPerceptionLoop")


class UnifiedPerceptionLoopModulesMixin(BaseModule):
    """模块管理与延迟加载 — 配置驱动的子模块导入

    所有子模块通过 _resolve_from_config 懒加载：
      优先从 module_integration.yaml 读取 python_path + init_kwargs
      降级到 _resolve_fallback 硬编码路径

    属性:
      registry / kg / yolo / cognitive / wave_bridge / triple_verifier
      adaptive_attention / plugin_manager / input_verifier
      output_validator / pipeline / execution_guard / grip_controller
      learner / storage / experience / kg_learner / weight_learner / bridge
    """

    def __init__(self,
                 registry: Any = None,
                 kg: Any = None):
        self._reg = registry
        self._kg = kg

        self._instances: Dict[str, Any] = {}
        self._module_config: Optional[Dict[str, Any]] = None
        self._running = False
        self._max_corrections = 3
        self._confidence_threshold = 0.60
        self._history: List[LoopResult] = []
        self._tick: int = 0

        self._residual_input_weight = 0.30
        self._residual_matrix_weight = 0.20
        self._residual_output_weight = 0.30
        self._emergency_bypass_enabled = True

        self._adaptive_attention = None
        self._plugin_manager = None
        self._pipeline_aligned = False

    def _load_module_config(self) -> Dict[str, Any]:
        if self._module_config is not None:
            return self._module_config
        path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "..",
            "configs", "module_integration.yaml")
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                path = _routed
        except Exception as e:
            logger.warning("_load_module_config 执行失败: %s", e)
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                self._module_config = yaml.safe_load(f)
            logger.debug("加载 module_integration.yaml: %d 模块",
                          len(self._module_config.get("modules", {})))
        except Exception as e:
            logger.warning("无法加载 module_integration.yaml: %s → 降级到硬编码导入",
                           str(e)[:60])
            self._module_config = {}
        return self._module_config

    def _resolve_from_config(self, module_key: str, class_name: str,
                              attr: str = "", **overrides) -> Any:
        cache_key = attr or ("_" + module_key)
        if cache_key in self._instances:
            return self._instances[cache_key]

        cfg = self._load_module_config()
        modules = cfg.get("modules", {})
        info = modules.get(module_key, {})
        py_path = info.get("python_path", "")
        init_kwargs = dict(info.get("init_kwargs", {}))
        init_kwargs.update(overrides)

        try:
            if py_path:
                mod = importlib.import_module(py_path)
                cls = getattr(mod, class_name)
                instance = cls(**init_kwargs)
                self._instances[cache_key] = instance
                return instance
        except Exception as e:
            logger.debug("配置驱动导入失败 %s.%s: %s", module_key, class_name,
                          str(e)[:60])

        return self._resolve_fallback(module_key, class_name, cache_key, **init_kwargs)

    def _resolve_fallback(self, module_key: str, class_name: str,
                           cache_key: str, **init_kwargs) -> Any:
        # [修复 2026-08-17 专项] 全量死路径治理：原路径全部指向不存在的
        # tiandao.* / common.L5_0_core.backup.* → 改为真实落点。
        fallbacks = {
            "hardware_registry": ("common.L0_0_adapters.hardware.registry", "HardwareRegistry"),
            "knowledge_graph": ("common.L3_0_base.models_cognitive.kg.graph", "KnowledgeGraph"),
            "visual_perception_adapter": ("common.L4_0_engines.cognitive.perception.adapters.visual", "VisualPerceptionAdapter"),
            "cognitive_execution_loop": ("common.L3_0_base.models_cognitive.cognitive.execution_loop", "CognitiveConsciousnessMatrix"),
            "concept_wave_bridge": ("common.L4_0_engines.cognitive.integrations.bridges.concept.wave", "ConceptWaveBridge"),
            "triple_line_verification": ("common.L4_1_models.cognitive.triple.line.verification", "TripleLineVerification"),
            "output_validator": ("common.L4_0_engines.infra.validation.output_validator", "OutputValidatorL4367"),
            "unified_output_pipeline": ("common.L4_0_engines.infra.output.unified.output.pipeline", "UnifiedOutputPipeline"),
            "execution_guard": ("common.L4_0_engines.pipelines.execution.guard", "ExecutionGuard"),
            "continuous_learner": ("common.L4_0_engines.evolution.continuous.learner", "ContinuousLearner"),
            "storage_manager": ("common.L4_0_engines.infra.storage.manager", "StorageManager"),
            # [修复 2026-08-17 专项] ExperienceBuffer 类全项目不存在（无真实落点）→
            # 标记为降级占位：_resolve_fallback 失败返回 None（L8），调用方均有 try/except。
            "experience_buffer": ("_unavailable_experience_buffer_", "ExperienceBuffer"),
            "kg_learner": ("common.L4_0_engines.knowledge.graph.kg.learner", "KGLearner"),
            "online_weight_learner": ("common.L2_0_tools.training.online.weight.learner", "OnlineWeightLearner"),
            "model_bridge": ("common.L2_0_tools.modeling.core", "ModelBridge"),
        }
        fb = fallbacks.get(module_key)
        if not fb:
            raise ImportError("无法解析模块: %s" % module_key)
        # [修复 2026-08-17 专项] 降级占位模块：类不存在且无真实落点时返回 None（L8），
        # 调用方均有 try/except，不中断主循环。
        if fb[0].startswith("_unavailable_"):
            logger.warning("模块 %s 无真实落点，降级返回 None", module_key)
            return None
        try:
            mod = importlib.import_module(fb[0])
        except Exception as e:
            logger.warning("fallback 导入失败 %s: %s", fb[0], str(e)[:80])
            return None
        # [修复 2026-08-17] 类名以 fallback 字典声明为准（fb[1]），
        # 调用方传入的 class_name 可能是不存在的旧类名（如 OutputValidator）
        cls = getattr(mod, fb[1]) if len(fb) > 1 else getattr(mod, class_name)
        try:
            instance = cls(**init_kwargs)
        except Exception as e:
            logger.warning("fallback 实例化失败 %s.%s: %s",
                           fb[0], fb[1], str(e)[:80])
            return None
        self._instances[cache_key] = instance
        return instance

    # ── 属性访问器 ──

    @property
    def registry(self):
        return self._resolve_from_config(
            "hardware_registry", "HardwareRegistry", "_reg")

    @property
    def kg(self):
        inst = self._resolve_from_config(
            "knowledge_graph", "KnowledgeGraph", "_kg")
        if inst and not getattr(inst, "_initialized", False):
            try:
                inst.initialize()
                inst._initialized = True
            except Exception as e:
                logger.debug("kg 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return inst

    @property
    def weight_registry(self):
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
        except ImportError as e:
            logger.debug("weight_registry 执行失败: %s", e)
            return None
        if not hasattr(self, '_weight_registry_cache'):
            wr = WeightRegistry()
            wr.load()
            self._weight_registry_cache = wr
        return self._weight_registry_cache

    @property
    def yolo(self):
        inst = self._resolve_from_config(
            "visual_perception_adapter", "VisualPerceptionAdapter",
            "_yolo", registry=self.registry)
        if inst and not getattr(inst, "_model_loaded", False):
            try:
                wr = self.weight_registry
                if wr:
                    preferred = wr.resolve_model("yolo")
                    if preferred and inst.load_model(preferred):
                        inst._model_loaded = True
                if not inst._model_loaded:
                    for model_name in ("yolov8n", "yolov8n.pt", "yolov8s.pt"):
                        if inst.load_model(model_name):
                            inst._model_loaded = True
                            break
                if not inst._model_loaded:
                    inst._model_loaded = True
            except Exception as e:
                logger.debug("yolo 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return inst

    @property
    def cognitive(self):
        return self._resolve_from_config(
            "cognitive_execution_loop", "CognitiveConsciousnessMatrix",
            "_cognitive",
            time_steps=10, entity_dim=64, relation_dim=32, state_dim=128)

    @property
    def wave_bridge(self):
        return self._resolve_from_config(
            "concept_wave_bridge", "ConceptWaveBridge", "_wave_bridge")

    @property
    def triple_verifier(self):
        return self._resolve_from_config(
            "triple_line_verification", "TripleLineVerification",
            "_triple", threshold=0.40)

    @property
    def adaptive_attention(self):
        if self._adaptive_attention is None:
            self._adaptive_attention = AdaptiveFrequencyAttention(
                window_size=100, method="ewma")
        return self._adaptive_attention

    @property
    def plugin_manager(self):
        if self._plugin_manager is None:
            self._plugin_manager = PluginManager()
            self._plugin_manager.discover()
        return self._plugin_manager

    @property
    def agent_registry(self):
        return self.plugin_manager

    @property
    def input_verifier(self):
        return self._resolve_from_config(
            "triple_line_verification", "TripleLineVerification",
            "_input_verifier", threshold=0.30)

    @property
    def output_validator(self):
        return self._resolve_from_config(
            "output_validator", "OutputValidator", "_output_validator")

    @property
    def pipeline(self):
        return self._resolve_from_config(
            "unified_output_pipeline", "UnifiedOutputPipeline", "_pipeline")

    @property
    def execution_guard(self):
        inst = self._resolve_from_config(
            "execution_guard", "ExecutionGuard", "_execution_guard")
        if inst and getattr(inst, "_strategy_set", None) is None:
            try:
                from common.L4_0_engines.pipelines.execution.guard import CorrectionStrategy
                inst.__init__(correction_strategy=CorrectionStrategy.GRIP_FORCE)
                inst.set_grip_params(volume_estimate=250, density=0.8)
                inst._strategy_set = True
            except Exception as e:
                logger.debug("execution_guard 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return inst

    @property
    def grip_controller(self):
        eg = self.execution_guard
        if eg is not None:
            try:
                gs = eg.get_grip_state()
                if gs.get("phase") != "not_initialized":
                    return eg._grip_controller
            except Exception as e:
                logger.debug("grip_controller 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return None

    @property
    def learner(self):
        return self._resolve_from_config(
            "continuous_learner", "ContinuousLearner", "_learner")

    @property
    def storage(self):
        return self._resolve_from_config(
            "storage_manager", "StorageManager", "_storage_mgr")

    @property
    def experience(self):
        return self._resolve_from_config(
            "experience_buffer", "ExperienceBuffer", "_exp_buffer")

    @property
    def kg_learner(self):
        return self._resolve_from_config(
            "kg_learner", "KGLearner", "_kg_learner",
            kg=self._kg, storage=self.storage)

    @property
    def weight_learner(self):
        return self._resolve_from_config(
            "online_weight_learner", "OnlineWeightLearner", "_weight_learner",
            alpha=0.99, batch_size=20, storage=self.storage)

    @property
    def bridge(self):
        return self._resolve_from_config(
            "model_bridge", "ModelBridge", "_bridge")

    # ── 基础属性 ──

    def scan_hardware(self) -> Dict[str, bool]:
        self.registry.scan()
        return self.registry.status()

    @property
    def history(self) -> List[LoopResult]:
        return self._history
