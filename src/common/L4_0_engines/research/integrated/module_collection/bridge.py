"""======================================================================
  IntegratedModulesBridge — 对接所有孤立模块

  DEPRECATED (2026-07-15): 接线元数据已迁移到
    configs/model/wiring/wiring_integrations.yaml 的 tool_integrations.integrated_modules
  执行逻辑委托: common.L2_0_tools.connectors.ToolIntegrationLoader

  保留在本文件（自定义算法逻辑，非纯接线）：
    - validate_output (三线验证算法)
    - apply_hallucination_gate (注意力门控算法)
    - step (训练闭环算法)

  新增连接请改 YAML，禁止扩展本文件。
======================================================================"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

_logger = logging.getLogger("IntegratedModulesBridge")
_l = logging.getLogger(__name__)


class IntegratedModulesBridge(BaseModule):
    def __init__(self):
        self.event_bus: Any = None
        self.hallucination_suppressor: Any = None
        self.output_validator: Any = None
        self.meta_cognition: Any = None
        self.brain_fluid: Any = None
        self.execution_guard: Any = None
        self._init_log: List[str] = []

    def bootstrap(self, hilbert_bridge=None, cognitive_matrix=None,
                  db_path: str = path_canon.canonicalize("data/knowledge.db")) -> "IntegratedModulesBridge":
        succeeded = 0
        failed = 0

        try:
            from common.L2_0_tools.event_bus import EventBus
            self.event_bus = EventBus()
            self._init_log.append("✅ EventBus")
            succeeded += 1
        except Exception as e:
            self._init_log.append(f"⚠️ EventBus: {str(e)[:60]}")
            failed += 1

        try:
            from common.L4_1_models.cognitive.processing.hallucination_suppressor import (
                EventConsistencyStack, SpatiotemporalAttentionGate)
            self._halluc_stack = EventConsistencyStack(max_events=200)
            self._halluc_attn_gate = SpatiotemporalAttentionGate(
                time_dim=64, event_dim=64, fact_dim=64, d_model=128)
            self.hallucination_suppressor = {
                "stack": self._halluc_stack,
                "attn_gate": self._halluc_attn_gate,
            }
            self._init_log.append("✅ HallucinationSuppressor")
            succeeded += 1
        except Exception as e:
            self._init_log.append(f"⚠️ HallucinationSuppressor: {str(e)[:60]}")
            failed += 1

        try:
            # [修复 2026-08-17] 实际类名 OutputValidatorL4367（原 OutputValidator 不存在）
            from common.L4_0_engines.infra.validation.output_validator import (
                OutputValidatorL4367 as OutputValidator,
            )
            self.output_validator = OutputValidator()
            self._init_log.append("✅ OutputValidator")
            succeeded += 1
        except Exception as e:
            self._init_log.append(f"⚠️ OutputValidator: {str(e)[:60]}")
            failed += 1

        try:
            from common.L4_1_models.cognitive.meta_cognition.layer import MetaCognitionLayer
            self.meta_cognition = MetaCognitionLayer()
            if hilbert_bridge is not None:
                self.meta_cognition.initialize_components(
                    cognitive_matrix=cognitive_matrix)
            self._init_log.append("✅ MetaCognitionLayer")
            succeeded += 1
        except Exception as e:
            self._init_log.append(f"⚠️ MetaCognitionLayer: {str(e)[:60]}")
            failed += 1

        try:
            from common.L4_1_models.snn.brain.fluid.orchestrator import BrainFluidOrchestrator
            self.brain_fluid = BrainFluidOrchestrator(entity_dim=64, state_dim=128)
            if cognitive_matrix is not None:
                self.brain_fluid.bind_upper_matrix(cognitive_matrix)
                self.brain_fluid.bind_lower_matrix(cognitive_matrix)
            self._init_log.append("✅ BrainFluidOrchestrator")
            succeeded += 1
        except Exception as e:
            self._init_log.append(f"⚠️ BrainFluid: {str(e)[:60]}")
            failed += 1

        try:
            from common.L4_0_engines.pipelines.execution.guard import ExecutionGuard
            self.execution_guard = ExecutionGuard(level="moderate")
            self._init_log.append("✅ ExecutionGuard")
            succeeded += 1
        except Exception as e:
            self._init_log.append(f"⚠️ ExecutionGuard: {str(e)[:60]}")
            failed += 1

        _logger.info(
            "[IntegratedModules] 启动: %d成功 %d跳过 | %s",
            succeeded, failed, " | ".join(self._init_log[-6:]))
        return self

    def validate_output(self, text: str, concept: str = "",
                         energy: float = 0.5, entropy: float = 0.5) -> Dict[str, Any]:
        result = {"passed": True, "issues": [], "adjusted_confidence": 1.0}

        if self.output_validator is not None:
            try:
                fcc = getattr(self.output_validator, '_facts_checker', None)
                pfc = getattr(self.output_validator, '_physics_checker', None)
                csc = getattr(self.output_validator, '_cognitive_checker', None)
            except Exception as e:
                _logger.warning("validate_output 执行失败: %s", e)
                fcc = pfc = csc = None

            if fcc is not None:
                try:
                    ok, reason, conf = fcc.check(text, concept)
                    if not ok:
                        result["passed"] = False
                        result["issues"].append(f"事实矛盾: {reason}")
                        result["adjusted_confidence"] *= conf
                except Exception as e:
                    _l.debug("bridge-1: %s", e)

            if pfc is not None:
                try:
                    ok, reason, conf = pfc.check(text)
                    if not ok:
                        result["passed"] = False
                        result["issues"].append(f"物理不可行: {reason}")
                        result["adjusted_confidence"] *= conf
                except Exception as e:
                    _l.debug("bridge-2: %s", e)

            if csc is not None:
                try:
                    ok, reason, conf = csc.check(energy, entropy, text)
                    if not ok:
                        result["issues"].append(f"认知不匹配: {reason}")
                        result["adjusted_confidence"] *= conf
                except Exception as e:
                    _l.debug("bridge-3: %s", e)

        if self.meta_cognition is not None:
            try:
                self.meta_cognition.take_snapshot()
            except Exception as e:
                _l.debug("bridge-4: %s", e)

        return result

    def apply_hallucination_gate(self, attention_scores: Any,
                                  time_context: Optional[Any] = None,
                                  event_context: Optional[Any] = None,
                                  fact_context: Optional[Any] = None) -> Tuple[float, str]:
        try:
            import torch
            if not isinstance(attention_scores, torch.Tensor):
                return 1.0, ""

            score = float(attention_scores.mean().item())
            verdict = ""

            if score < 0.3:
                verdict = "低注意力: 可能幻觉"
            elif score > 1.5:
                verdict = "注意力过饱和: 可能过拟合"

            return min(2.0, max(0.1, score)), verdict
        except Exception as e:
            _logger.warning("apply_hallucination_gate 执行失败: %s", e)
            return 1.0, ""

    def emit_event(self, event_type: str, data: Any = None,
                    source: str = "training"):
        if self.event_bus is None:
            return
        try:
            from common.L2_0_tools.event_bus import PluginEvent
            evt = PluginEvent(event_type=event_type, source=source, data=data)
            self.event_bus.emit(evt)
        except Exception as e:
            _l.debug("bridge-5: %s", e)

    def step(self, coherence: float, entropy: float,
              purity: float, loss: float, epoch: int = 0) -> Dict[str, Any]:
        result = {"validation": {}, "meta": {}, "hallucination_score": 1.0, "brain_fluid": {}}

        if self.brain_fluid is not None:
            try:
                freq_input = np.array([
                    coherence, 1.0 - entropy, purity,
                    abs(loss * 0.1), entropy * 0.5,
                    coherence * purity, 1.0 - abs(loss * 0.01),
                ], dtype=np.float32)
                tick_res = self.brain_fluid.tick(freq_input=freq_input)
                result["brain_fluid"] = tick_res.to_dict()
            except Exception as e:
                _logger.debug("step 执行失败: %s", e)
                import traceback
                _logger.debug('BrainFluid: %s', traceback.format_exc()[-120:])

        if self.output_validator is not None:
            result["validation"] = self.validate_output(
                f"epoch_{epoch}_loss_{loss:.4f}",
                energy=coherence, entropy=entropy)

        if self.meta_cognition is not None:
            try:
                snap = self.meta_cognition.take_snapshot()
                result["meta"] = {
                    "state": snap.state.value if hasattr(snap.state, 'value') else str(snap.state),
                    "reasoning_confidence": snap.reasoning_confidence,
                }
            except Exception as e:
                _l.debug("bridge-6: %s", e)

        if self.execution_guard is not None:
            try:
                guard_result = self.execution_guard.check_output_safety(
                    str(result.get("validation", {})))
                result["guard"] = {
                    "level": guard_result.get("level", "unknown"),
                    "ok": guard_result.get("ok", True),
                }
            except Exception as e:
                _l.debug("bridge-7: %s", e)

        return result

