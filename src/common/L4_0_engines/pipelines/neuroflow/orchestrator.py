"""NeuroOrchestrator — NeuroFlow 融入天道的统一编排器

[2026-07-31 阶段6] 架构-品牌分离:
  NeuroVAE/XFM 等品牌特定类通过 brand_resolver 动态加载,
  不硬编码 systems.tianwang。

将四个桥接模块编织为一个认知闭环:
  NeuroTianwang (天网感知)
    → NeuroAlign   (认知对齐)
    → NeuroVerify  (四线验证)
    → NeuroGuard   (天规 + 天眼)
    → 回馈 认知矩阵 / 世界模型 / 意识连续性

数据流:
  视觉输入 → [天网] 概率神经表征 → [对齐] 跨模态可逆流
  → [验证] 4线一致性 → [守护] 安全约束 + 轨迹监控
  → [回馈] 更新认知矩阵 / 推进意识滴答

哲学对齐: 感知→认知→验证→安全→行动的完整闭环
"""
from common.L3_0_base import BaseModule
import importlib
import logging
import time
import numpy as np
from typing import Optional, Dict, Any, List
from common.L1_0_definitions.brand import get_c4_brand_path
from common.L1_0_definitions.strict_init import handle_init_error
from common.L4_0_engines.infra.module_collection.module_registry.health.reporter import safe_call

from ._types import NeuroCycle
_logger = logging.getLogger(__name__)

_l = logging.getLogger(__name__)


def _load_perception_neuro_class(class_name: str):
    """[阶段6] 动态加载感知网关神经模块中的指定类"""
    path = get_c4_brand_path("PerceptionGateway")
    if not path:
        return None
    try:
        mod = importlib.import_module(f"{path}.neuro")
        return getattr(mod, class_name, None)
    except ImportError as e:
        _logger.debug("_load_perception_neuro_class 执行失败: %s", e)
        _l.warning("PerceptionGateway neuro not available")
        return None

from .perception_neuro_legacy import NeuroTianwang, NeuroVisualState
from .align import NeuroAlign, NeuroVisualAlignment
from .verify import NeuroVerify, NeuroVerificationReport
from .guard import NeuroGuard, GuardResult

try:
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )
    _HAS_CONSCIOUSNESS_GATE = True
except ImportError as e:
    _logger.debug("orchestrator 执行失败: %s", e)
    _HAS_CONSCIOUSNESS_GATE = False
    ConsciousnessGateOrchestrator = None



def _safe_bind(module: str, method: str, fn, heal_hint: str = ""):
    return safe_call(module, method, fn, severity="WARNING", heal_hint=heal_hint)


class NeuroOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。NeuroOrchestrator是神经流编排器，集成天网+对齐+验证+守卫+意识门控的全链路神经调度。)"""
    def __init__(self):
        self.tianwang = NeuroTianwang()
        self.align = NeuroAlign()
        self.verify = NeuroVerify()
        self.guard = NeuroGuard()

        # ── 意识准入门控编排器 (L5 服务层: 三线验证→门控→矩阵提交) ──
        self.gate_orch = None
        if _HAS_CONSCIOUSNESS_GATE:
            self.gate_orch = ConsciousnessGateOrchestrator()

        self._consciousness_orch = None
        self._unity_bus = None
        self._cycle_count: int = 0
        self._cycles: List[NeuroCycle] = []
        self._max_cycles = 500

    def bind_consciousness(self, continuity_orchestrator):
        self._consciousness_orch = continuity_orchestrator

    def bind_unity_bus(self, unity_bus):
        self._unity_bus = unity_bus

    def full_bind(self, system):
        hr = getattr(system, '_health_reporter', None)

        def _skip(m, e):
            if hr: hr.record("NeuroOrch", m, e, severity="WARNING", heal_hint="bind_skip")

        try:
            from common.L4_0_engines.cognitive.integrations import create_bridge
            vb = create_bridge("visual_to_cognitive_bridge", entity_dim=128)
            self.tianwang.bind_vision(visual_bridge=vb)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("visual_cognitive_bridge", e)

        try:
            if hasattr(system, 'unified_vision_system'):
                self.tianwang.bind_vision(unified_vision=system.unified_vision_system)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("unified_vision_system", e)

        try:
            vae = getattr(system, 'neuro_vae', None)
            if vae is None:
                NeuroVAE = _load_perception_neuro_class("NeuroVAE")
                NeuroVAEConfig = _load_perception_neuro_class("NeuroVAEConfig")
                if NeuroVAE and NeuroVAEConfig:
                    vae = NeuroVAE(NeuroVAEConfig(voxel_dim=2048, hidden_dim=512,
                                                  latent_dim=128, transformer_depth=2,
                                                  transformer_heads=4, visual_dim=128))
            if vae:
                self.tianwang.bind_neuro(vae)
            else:
                _l.warning("neuro_vae unavailable, skipping bind_neuro")
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("neuro_vae", e)

        try:
            xfm = getattr(system, 'xfm', None)
            if xfm is None:
                XFM = _load_perception_neuro_class("XFM")
                XFMConfig = _load_perception_neuro_class("XFMConfig")
                if XFM and XFMConfig:
                    xfm = XFM(XFMConfig(latent_dim=128,
                                        hidden_dims=(256, 256, 128)))
            self.align.bind_xfm(xfm)
            self.verify.bind_flow(xfm=xfm)
            self.guard.bind_flow(xfm=xfm)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("xfm", e)

        try:
            hb = getattr(system, 'hilbert_bridge', None)
            cm = getattr(system, 'cognitive_matrix', None)
            iit = getattr(system, 'iit_system', None)
            if hb is not None:
                self.tianwang.bind_cognitive(hilbert_bridge=hb, cognitive_matrix=cm, iit=iit)
                self.align.bind_cognitive(hilbert_bridge=hb, cognitive_matrix=cm, iit=iit)
                self.verify.bind_cognitive(iit=iit, hilbert_bridge=hb)
                self.guard.bind_iit(iit)
                # ── 绑定认知矩阵到门控编排器 ──
                if self.gate_orch is not None and cm is not None:
                    self.gate_orch.bind_matrix(cm)
                    self.gate_orch.bind_verifier(triple_verify=self.verify)
            else:
                _l.warning("hilbert_bridge unavailable, skipping cognitive bind")
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("cognitive_bind", e)

        try:
            tv = getattr(system, 'triple_line_verify', None)
            if tv is not None:
                self.tianwang.bind_verify(tv)
                self.verify.bind_verify(tv)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("triple_verify", e)

        try:
            wm = getattr(system, 'world_model_integration', None)
            if wm is None:
                wm = getattr(system, 'world_model_adapter', None)
            self.align.bind_world(world_model=wm)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("world_model", e)

        try:
            ce = getattr(system, 'causal_discovery', None)
            ci = getattr(system, 'causal_inference', None)
            if ce is not None and ci is not None:
                self.align.bind_causal(causal_engine=ce, causal_inference=ci)
            else:
                _l.warning("causal_discovery/causal_inference unavailable, skipping bind_causal")
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("causal", e)

        try:
            sg = getattr(system, 'safety_guard', None)
            if sg is not None:
                self.verify.bind_safety(sg)
                self.guard.bind_safety(sg)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("safety_guard", e)

        try:
            from common.L4_0_engines.infra.monitoring import get_monitor
            mon = get_monitor(interval=5.0)
            self.guard.bind_monitor(mon)
        except Exception as e:  # noqa: BLE001
            handle_init_error("neuro_orchestrator", e, logger=_logger)
            _skip("monitor", e)

    def perceive_and_reason(self, image: np.ndarray,
                            neural_input: Optional[np.ndarray] = None,
                            steps: int = 20) -> NeuroCycle:
        self._cycle_count += 1
        t_start = time.perf_counter()

        visual_state = self.tianwang.perceive(image, inject_cognitive=True)

        z_vis = visual_state.visual_embedding if visual_state.visual_embedding is not None else visual_state.z_neuro
        z_neuro = neural_input if neural_input is not None else visual_state.z_neuro

        self.align.bind_cognitive(
            hilbert_bridge=self.tianwang._hilbert_bridge,
            cognitive_matrix=self.tianwang._cognitive_matrix,
            iit=self.tianwang._iit)

        alignment = self.align.align(z_vis, z_neuro, steps=steps,
                                     capture_world=True, record_causal=True)

        verification = self.verify.verify_all(
            alignment.z_neuro_to_vis, alignment.z_vis_to_neuro, steps=steps)

        guard = self.guard.check(
            alignment.z_neuro_to_vis, alignment.z_vis_to_neuro, steps=steps,
            capture_trajectory=True)

        phi_value = alignment.phi_after if alignment else visual_state.phi_value

        # ── 意识准入门控: L5编排 → L4门控 → 矩阵提交 ──
        gateway_decision = None
        if self.gate_orch is not None and self.gate_orch.gate is not None:
            try:
                freq_data = {
                    "energy": getattr(visual_state, 'energy', 0.5),
                    "entropy": getattr(visual_state, 'entropy', 0.5),
                    "attention": getattr(visual_state, 'attention', 0.5),
                }
                kg_data = getattr(visual_state, 'knowledge_context', {})
                nc_data = alignment.z_vis_to_neuro if alignment else visual_state.z_neuro

                gateway_decision = self.gate_orch.gate_and_submit(
                    frequency_data=freq_data,
                    knowledge_data=kg_data or {},
                    neural_data=nc_data,
                    visual_feat=visual_state.visual_embedding,
                    text_feat=None,
                    scenario="DEFAULT",
                )
            except Exception as e:
                _logger.warning("perceive_and_reason 执行失败: %s", e)
                _l.debug("Gateway step skipped", exc_info=True)

        if self._consciousness_orch is not None:
            try:
                self._consciousness_orch.tick(1)
            except Exception as e:
                _logger.warning("perceive_and_reason 执行失败: %s", e)

        cycle = NeuroCycle(
            cycle_id=self._cycle_count,
            visual_state=visual_state,
            alignment=alignment,
            verification=verification,
            guard=guard,
            gateway_decision=gateway_decision,
            phi_value=phi_value,
            total_time_ms=(time.perf_counter() - t_start) * 1000,
        )

        self._cycles.append(cycle)
        if len(self._cycles) > self._max_cycles:
            self._cycles = self._cycles[-self._max_cycles:]

        return cycle

    def run_perception_loop(self, image_generator, max_cycles: int = 100,
                            steps: int = 20, verbose: bool = True):
        for i, image in enumerate(image_generator):
            if i >= max_cycles:
                break
            cycle = self.perceive_and_reason(image, steps=steps)
            if verbose and i % 10 == 0:
                guard_status = "🟢" if cycle.guard.passed else "🔴"
                gate_status = ""
                if cycle.gateway_decision is not None:
                    gate_status = ("|gate=✓" if cycle.gateway_decision.passed
                                   else "|gate=✗")
                print(f"  Cycle {i:3d} {guard_status}{gate_status} "
                      f"rev={cycle.verification.flow_reversibility:.3f} "
                      f"phi={cycle.phi_value:.3f} "
                      f"cons={cycle.verification.consistency_score:.3f} "
                      f"({cycle.total_time_ms:.0f}ms)")
            yield cycle

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    @property
    def last_cycle(self) -> Optional[NeuroCycle]:
        return self._cycles[-1] if self._cycles else None

    def get_state_dict(self) -> Dict[str, Any]:
        last = self.last_cycle
        state = {
            "cycle_count": self._cycle_count,
            "tianwang": self.tianwang.get_state_dict(),
            "align": self.align.get_state_dict(),
            "verify": self.verify.get_state_dict(),
            "guard": self.guard.get_state_dict(),
            "last_cycle_passed": last.guard.passed if last else None,
            "last_cycle_phi": last.phi_value if last else 0.0,
        }
        if self.gate_orch is not None:
            state["gateway"] = self.gate_orch.get_state()
        return state


def create_neuro_orchestrator(system=None) -> NeuroOrchestrator:
    orch = NeuroOrchestrator()
    if system is not None:
        orch.full_bind(system)
    try:
        if hasattr(system, 'consciousness_continuity'):
            orch.bind_consciousness(system.consciousness_continuity)
    except Exception as e:  # noqa: BLE001
        handle_init_error("neuro_orchestrator", e, logger=_logger)
        _logger.warning("create_neuro_orchestrator 执行失败: %s", e)
    return orch
