from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import yaml
from common.L3_0_base.base.service.service_locator import get_service

_logger = logging.getLogger("TrainingPipelineController")


@dataclass
class TrainingPipelineBatchState:
    allow_optimizer_step: bool = True
    brain_fluid_loss: float = 0.0
    foundation_state: Dict[str, Any] = None
    # ── [P1-3a 2026-08-01] 扩展：多模态矩阵 state+spike 融合训练的指标
    multimodal_step_metrics: Dict[str, Any] = None

    def __post_init__(self):
        if self.foundation_state is None:
            self.foundation_state = {"lyapunov_ok": True}
        if self.multimodal_step_metrics is None:
            self.multimodal_step_metrics = {}


class TrainingPipelineController(ToolBase):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._pipeline = self._config.get("training_pipeline", {}) or {}
        self._stages = self._pipeline.get("stages", {}) or {}
        self._bridge: Any = None
        self._trainer: Any = None
        self._system: Any = None
        self._dual_line_factory: Optional[Callable[..., Any]] = None
        # 学习型 Skill 产出工厂（可选，脑区工作流动态扩展 Phase 3）
        self._skill_factory: Any = None

    @classmethod
    def from_config(cls, config_path: Optional[str] = None) -> "TrainingPipelineController":
        if config_path is None:
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            config_path = os.path.join(root, "configs", "module_integration.yaml")
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("module_integration", required=False)
                if _routed:
                    config_path = str(_routed)
            except Exception as e:
                _logger.warning("from_config 操作失败: %s", e)
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except FileNotFoundError:
            data = {}
        return cls(data)

    @property
    def enabled(self) -> bool:
        return bool(self._pipeline.get("enabled", True))

    @property
    def dual_line_interval_epochs(self) -> int:
        stage = self._stage("dual_line_verification")
        return max(1, int(stage.get("interval_epochs", 3)))

    @property
    def brain_fluid_loss_weight(self) -> float:
        stage = self._stage("brain_fluid")
        return float(stage.get("loss_weight", 0.1))

    def attach_system(self, system: Any) -> "TrainingPipelineController":
        self._system = system
        return self

    def attach_trainer(self, trainer: Any) -> "TrainingPipelineController":
        self._trainer = trainer
        return self

    def attach_bridge(self, bridge: Any) -> "TrainingPipelineController":
        self._bridge = bridge
        self._attach_foundation()
        self._attach_brain_fluid()
        self._attach_integrated_modules()
        return self

    def set_dual_line_factory(self, factory: Callable[..., Any]) -> None:
        self._dual_line_factory = factory

    def stage_enabled(self, name: str) -> bool:
        if not self.enabled:
            return False
        return bool(self._stage(name).get("enabled", False))

    def on_batch(self, lm_loss: float = 0.0, batch_size: int = 0,
                 coherence: float = 0.5, entropy: float = 0.5,
                 purity: float = 0.5,
                 # ── [P1-3a 2026-08-01] 扩展：可选输入给 multimodal + spike 融合训练
                 sensory_tensor: Any = None,
                 cognitive_state: Any = None,
                 spike_tensor: Any = None,
                 lambda_sparsity: float = 0.01,
                 lambda_coherence: float = 0.05) -> TrainingPipelineBatchState:
        state = TrainingPipelineBatchState()
        if not self.enabled or self._bridge is None:
            return state

        import math
        if math.isnan(lm_loss) or math.isinf(lm_loss):
            _logger.critical("[PIPELINE] NaN/Inf loss 检测到! 阻止梯度更新")
            state.allow_optimizer_step = False
            state.brain_fluid_loss = float('nan')
            return state

        if self.stage_enabled("mathematical_foundation"):
            try:
                state.foundation_state = self._bridge.step_foundation()
            except Exception:
                state.foundation_state = {"lyapunov_ok": True}
            state.allow_optimizer_step = bool(
                state.foundation_state.get("lyapunov_ok", True))

        if self.stage_enabled("brain_fluid"):
            try:
                self._bridge.tick_brain_fluid()
            except Exception:
                import traceback
                _logger.debug('跳过: %s', traceback.format_exc()[-120:])
            try:
                _bf_v = float(self._bridge.brain_fluid_loss())
                # ── [P1-3a] finite 检查：非 finite 时置 0 但仍 allow step（不污染联合损失）
                if math.isfinite(_bf_v) and _bf_v >= 0.0:
                    state.brain_fluid_loss = _bf_v
                else:
                    state.brain_fluid_loss = 0.0
            except Exception:
                state.brain_fluid_loss = 0.0

        # ── [P1-3a 2026-08-01] 多模态认知矩阵：state + spike 自监督融合训练 ──
        if self.stage_enabled("integrated_modules") or self.stage_enabled("multimodal_matrix"):
            _nm = getattr(self._bridge, "_nm", None)
            _sensory = sensory_tensor
            if _nm is not None and hasattr(_nm, "train_sensory_step") and _sensory is not None:
                try:
                    import torch
                    # 统一转 torch tensor
                    if _sensory is not None and not isinstance(_sensory, torch.Tensor):
                        import numpy as np
                        _sensory = torch.as_tensor(
                            np.asarray(_sensory, dtype=np.float32), dtype=torch.float32
                        )
                    _cs = cognitive_state
                    if _cs is not None and not isinstance(_cs, torch.Tensor):
                        import numpy as _np
                        _cs = torch.as_tensor(
                            _np.asarray(_cs, dtype=_np.float32), dtype=torch.float32
                        )
                    _sp = spike_tensor
                    if _sp is not None and not isinstance(_sp, torch.Tensor):
                        import numpy as _np2
                        _sp = torch.as_tensor(
                            _np2.asarray(_sp, dtype=_np2.float32), dtype=torch.float32
                        )
                    step_m = _nm.train_sensory_step(
                        _sensory,
                        cognitive_state=_cs,
                        coherence=coherence,
                        entropy=entropy,
                        spike=_sp,
                        lambda_sparsity=float(lambda_sparsity),
                        lambda_coherence=float(lambda_coherence),
                    )
                    state.multimodal_step_metrics = step_m or {}
                    # 若有 total_loss finite 可选暴露（unified_pipeline_engine 可继续合并）
                    _tl = (step_m or {}).get("total_loss")
                    if _tl is not None and isinstance(_tl, (int, float)) and math.isfinite(_tl) and _tl >= 0:
                        # 与 brain_fluid_loss 区分开，标记为单独项
                        state.multimodal_step_metrics["_exposed_as_extra_loss"] = True
                        state.brain_fluid_loss = float(state.brain_fluid_loss) + float(_tl) * 0.05
                except Exception:
                    import traceback
                    _logger.debug(
                        "[P1-3a] multimodal.train_sensory_step 异常（不阻塞训练）: %s",
                        traceback.format_exc()[-200:]
                    )
                    state.multimodal_step_metrics = state.multimodal_step_metrics or {"error": True}

        if self.stage_enabled("telemetry"):
            self._push_batch_telemetry(lm_loss, batch_size, coherence, entropy, purity)

        return state

    def on_epoch_end(self, epoch: int, train_loss: float, val_loss: float,
                     val_acc: float) -> None:
        if not self.enabled:
            return
        if self.stage_enabled("mathematical_foundation"):
            self._push_foundation_telemetry()
        if self.stage_enabled("integrated_modules"):
            self._step_integrated_modules(epoch, train_loss, val_loss, val_acc)
        if self.stage_enabled("dual_line_verification"):
            if epoch % self.dual_line_interval_epochs == 0:
                self._run_dual_line()
        # 学习型 Skill 产出检测（脑区工作流动态扩展 Phase 3）
        # 优雅降级：SkillFactory 不可用或异常时不阻塞训练
        if self._skill_factory is not None:
            try:
                self._skill_factory.on_epoch_end(
                    epoch=epoch, train_loss=train_loss,
                    val_loss=val_loss, val_acc=val_acc,
                )
            except Exception as e:
                _logger.warning(
                    "SkillFactory on_epoch_end 异常（不阻塞训练）: %s", e,
                    exc_info=True,
                )

    def set_skill_factory(self, factory: Any) -> None:
        """注入学习型 Skill 产出工厂

        设计文档: docs/design/脑区工作流动态扩展专项方案.md 第七章 Phase 3
        """
        self._skill_factory = factory

    def _stage(self, name: str) -> Dict[str, Any]:
        return self._stages.get(name, {}) or {}

    def _attach_foundation(self) -> None:
        if self._bridge is None or not self.stage_enabled("mathematical_foundation"):
            return
        if getattr(self._bridge, "_foundation", None) is not None:
            return
        try:
            from common.L4_0_engines.infra.math.foundation import TiandaoMathematicalFoundation
            stage = self._stage("mathematical_foundation")
            foundation = TiandaoMathematicalFoundation(
                c_star=float(stage.get("c_star", 0.5)),
                e_star=float(stage.get("e_star", 0.3)),
            )
            self._bridge.set_foundation(foundation)
        except Exception as e:
            _logger.info("数学基础跳过: %s", str(e)[:80])

    def _attach_brain_fluid(self) -> None:
        if self._bridge is None or not self.stage_enabled("brain_fluid"):
            return
        if getattr(self._bridge, "_brain_fluid", None) is not None:
            return
        try:
            from common.L4_1_models.snn.brain.fluid.orchestrator import BrainFluidOrchestrator
            stage = self._stage("brain_fluid")
            brain_fluid = BrainFluidOrchestrator(
                entity_dim=int(stage.get("entity_dim", 64)),
                state_dim=int(stage.get("state_dim", 128)),
                relation_dim=int(stage.get("relation_dim", 32)),
            )
            self._bridge.set_brain_fluid(brain_fluid)
        except Exception as e:
            _logger.info("液态网络跳过: %s", str(e)[:80])

    def _attach_integrated_modules(self) -> None:
        if self._bridge is None or not self.stage_enabled("integrated_modules"):
            return
        if getattr(self._bridge, "_integrated_modules", None) is not None:
            return
        try:
            from common.L4_0_engines.research.integrated.module_collection.bridge import IntegratedModulesBridge
            hilbert_bridge = getattr(self._bridge, "_hilbert_bridge", None)
            cognitive_matrix = getattr(self._bridge, "_nm", None)
            im = IntegratedModulesBridge().bootstrap(
                hilbert_bridge=hilbert_bridge,
                cognitive_matrix=cognitive_matrix,
            )
            self._bridge.set_integrated_modules(im)
        except Exception as e:
            _logger.info("集成桥跳过: %s", str(e)[:80])

    def _push_batch_telemetry(self, lm_loss: float, batch_size: int,
                              coherence: float, entropy: float,
                              purity: float) -> None:
        try:
            from common.L2_0_tools.training.telemetry import get_telemetry
            tel = get_telemetry()
            target = getattr(self._bridge, "preset_energy", 0.5)
            tel.update_hilbert(coherence, entropy, purity, target)
            self._push_liquid_telemetry(tel)
            source = self._stage("physical_telemetry").get("source", "camera")
            tel.update_physical(source, float(lm_loss), int(batch_size))
        except Exception:
            import traceback
            _logger.debug('跳过: %s', traceback.format_exc()[-120:])

    def _push_liquid_telemetry(self, tel: Any) -> None:
        if self._bridge is None:
            return
        brain_fluid = getattr(self._bridge, "_brain_fluid", None)
        if brain_fluid is None:
            return
        try:
            mem = brain_fluid.liquid_bridge.membrane.get_state_snapshot()
            v_mean = float(mem.get("V_mean", 0) or 0)
            if v_mean == v_mean:
                tel.update_liquid(
                    int(mem.get("total_spikes", 0)),
                    v_mean,
                    int(mem.get("spiking_entities", 0)),
                )
        except Exception:
            import traceback
            _logger.debug('跳过: %s', traceback.format_exc()[-120:])

    def _push_foundation_telemetry(self) -> None:
        if self._bridge is None:
            return
        foundation = getattr(self._bridge, "_foundation", None)
        if foundation is None:
            return
        try:
            audit = common.L3_0_base.audit()
            from common.L2_0_tools.training.telemetry import get_telemetry
            tel = get_telemetry()
            tel.update_foundation(
                audit.get("lyapunov", {}).get("V", 0),
                audit.get("chaos", {}).get("edge_status", "?"),
                audit.get("lyapunov", {}).get("converged", False),
            )
            tel.update_awakening(
                audit.get("awakening_phase", "dormant"),
                audit.get("expected_time_to_awakening_h", 0),
            )
        except Exception:
            import traceback
            _logger.debug('跳过: %s', traceback.format_exc()[-120:])

    def _step_integrated_modules(self, epoch: int, train_loss: float,
                                 val_loss: float, val_acc: float) -> None:
        if self._bridge is None:
            return
        im = getattr(self._bridge, "_integrated_modules", None)
        if im is None:
            return
        try:
            im.emit_event("epoch_complete", {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
            })
            im.step(0.5, 0.3, 1.0, train_loss, epoch)
        except Exception:
            import traceback
            _logger.debug('跳过: %s', traceback.format_exc()[-120:])

    def _run_dual_line(self) -> None:
        if self._trainer is None:
            return
        try:
            if self._dual_line_factory is None:
                _dlv = get_service("dual_line_verification")
                DualLineVerificationOrchestrator = _dlv.get("DualLineVerificationOrchestrator") if _dlv else None
                self._dual_line_factory = DualLineVerificationOrchestrator
            stage = self._stage("dual_line_verification")
            if getattr(self._trainer, "_dual_line_orch", None) is None:
                self._trainer._dual_line_orch = self._dual_line_factory(
                    enable_web=bool(stage.get("enable_web", False)),
                    enable_triple=bool(stage.get("enable_triple", True)),
                )
                self._trainer._dual_line_orch._trainer = self._trainer
            self._trainer._dual_line_orch.run_step()
        except Exception:
            import traceback
            _logger.debug('跳过: %s', traceback.format_exc()[-120:])


__all__ = ["TrainingPipelineController", "TrainingPipelineBatchState"]
