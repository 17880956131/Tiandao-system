"""SpatialOrchestrator — 空间认知地图统一编排器

论文框架: Construction → Inference → Realization (认知地图三进程)

数据流:
  传感器输入 (RGB/深度/LiDAR/光流/检测)
    → [SpatialPerceptionBridge]  感知→构建认知地图
      ↓
    → [SpatialCognitiveMap]      地图三属性: 抽象性+全局性+持久性
      ↓                             
    → [SpatialReasoningBridge]   三种推理范式: Embedding/Prompt/API
      ↓
    → [SpatialGenerationBridge]  静态场景合成 + 动态世界模拟

完整闭环: 感知→地图→推理→生成→回馈→新感知

天道对接:
  - 天网 (Vision)   → SpatialPerceptionBridge → 视觉+检测→地图
  - 天工 (Act)      → WorldModel.predict()    → 未来状态→动作
  - 三线验证         → 空间一致性校验
  - 因果发现引擎     → 空间因果关系查询
"""
from common.L3_0_base import BaseModule
import logging
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Generator

from common.L1_0_definitions.strict_init import handle_init_error
from common.L4_0_engines.infra.module_collection.module_registry.health.reporter import get_health_reporter
_logger = logging.getLogger(__name__)

_l = logging.getLogger(__name__)

from .cognitive_map import SpatialCognitiveMap
from .perception import (
    SpatialPerceptionBridge, PerceptionResult)
from .reasoning import (
    SpatialReasoningBridge, ReasoningResult)
from .generation import (
    SpatialGenerationBridge, GenerationResult)

from ._types import SpatialCycle



class SpatialOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。SpatialOrchestrator是空间认知编排器，集成空间认知地图+感知桥+推理桥+生成桥的全链路空间智能调度。)"""

    def __init__(self, cell_size: float = 1.0, grid_dim: int = 32):
        self._map = SpatialCognitiveMap(cell_size=cell_size, grid_dim=grid_dim)
        self._perception = SpatialPerceptionBridge()
        self._reasoning = SpatialReasoningBridge()
        self._generation = SpatialGenerationBridge()

        self._perception.bind_map(self._map)
        self._reasoning.bind_map(self._map)
        self._generation.bind_map(self._map)

        self._consciousness_orch = None
        self._neuro_orch = None
        self._cycle_count: int = 0
        self._cycles: List[SpatialCycle] = []
        self._max_cycles = 500

    def full_bind(self, system=None):
        hr = get_health_reporter()

        def _skip(name, e):
            hr.record("SpatialOrch", name, e, severity="WARNING", heal_hint="bind_skip")

        try:
            from common.L4_0_engines.cognitive.integrations import create_bridge
            fb = create_bridge("flow_cognitive_bridge", entity_dim=64, grid_cells=16)
            vb = create_bridge("visual_to_cognitive_bridge", entity_dim=128)
            self._perception.bind_subsystems(flow_bridge=fb, visual_bridge=vb)
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("flow_visual_bridge", e)

        try:
            from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import SpatialGrid
            sg = SpatialGrid(cell_size=self._map.cell_size,
                             grid_size=self._map.grid_dim,
                             embed_dim=64)
            self._map.bind_subsystems(spatial_grid=sg)
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("spatial_grid", e)

        try:
            sg = getattr(system, 'scene_graph', None)
            kg = getattr(system, 'knowledge_graph', None)
            if sg is None:
                _l.warning("scene_graph unavailable for spatial map bind")
            if kg is None:
                _l.warning("knowledge_graph unavailable for spatial map bind")
            if sg or kg:
                self._map.bind_subsystems(scene_graph=sg, knowledge_graph=kg)
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("scene_knowledge_graph", e)

        try:
            ce = getattr(system, 'causal_discovery', None)
            ci = getattr(system, 'causal_inference', None)
            wm = getattr(system, 'world_model_adapter', None)
            iit = getattr(system, 'iit_system', None)
            tv = getattr(system, 'triple_line_verify', None)
            missing = []
            if ce is None: missing.append("causal_discovery")
            if ci is None: missing.append("causal_inference")
            if wm is None: missing.append("world_model_adapter")
            if iit is None: missing.append("iit_system")
            if tv is None: missing.append("triple_line_verify")
            if missing:
                _l.warning("spatial reasoning bind missing: %s", ", ".join(missing))
            self._reasoning.bind_subsystems(
                causal_engine=ce, causal_inference=ci,
                world_model=wm, iit=iit, triple_verify=tv)
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("reasoning_bind", e)

        try:
            de = getattr(system, 'diffusion_engine', None)
            wm = getattr(system, 'world_model_adapter', None)
            self._generation.bind_subsystems(diffusion_engine=de, world_model=wm)
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("diffusion_bind", e)

        try:
            if hasattr(system, 'consciousness_continuity'):
                self._consciousness_orch = system.consciousness_continuity
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("consciousness", e)

        try:
            if hasattr(system, 'neuro_orchestrator'):
                self._neuro_orch = system.neuro_orchestrator
        except Exception as e:  # noqa: BLE001
            handle_init_error("spatial_orchestrator", e, logger=_l)
            _skip("neuro_orch", e)

    def cycle(self, image: Optional[np.ndarray] = None,
              detections: Optional[List[Dict]] = None,
              flow: Optional[np.ndarray] = None,
              depth: Optional[np.ndarray] = None,
              lidar: Optional[np.ndarray] = None,
              query_location: Optional[Tuple[float, float]] = None,
              query_text: str = "",
              simulate_world: bool = True,
              steps: int = 5) -> SpatialCycle:
        self._cycle_count += 1
        t_start = time.perf_counter()

        if image is not None:
            perception = self._perception.perceive_multimodal(
                image, detections=detections, depth=depth, lidar=lidar, flow=flow)
        else:
            synthetic_obs = [{
                "object_id": f"synth_{self._cycle_count}_0",
                "label": "ambient",
                "position": (0, 0, 0),
                "embedding": np.random.randn(64).astype(np.float32) * 0.01,
            }]
            self._map.abstract_observation(synthetic_obs)
            perception = PerceptionResult(observation_count=1, entities_created=1)

        reasoning = self._reasoning.reason_full(
            query_location=query_location, query_text=query_text)

        generation = None
        if simulate_world:
            generation = self._generation.simulate_world(steps=steps)

        consistency = reasoning.spatial_consistency if reasoning else 0.5
        phi = reasoning.phi_value if reasoning else 0.0

        if self._consciousness_orch is not None:
            try:
                self._consciousness_orch.tick(1)
            except Exception as e:
                _l.debug("[spatial-orchestrator] consciousness tick失败: %s", e)

        cycle = SpatialCycle(
            cycle_id=self._cycle_count,
            perception=perception,
            reasoning=reasoning,
            generation=generation,
            map_entities=self._map.entity_count,
            map_grid_cells=self._map.grid_cell_count,
            spatial_consistency=consistency,
            phi_value=phi,
            total_time_ms=(time.perf_counter() - t_start) * 1000,
        )

        self._cycles.append(cycle)
        if len(self._cycles) > self._max_cycles:
            self._cycles = self._cycles[-self._max_cycles:]

        return cycle

    def run_loop(self, image_generator=None, max_cycles: int = 100,
                 steps: int = 5, verbose: bool = True) -> Generator[SpatialCycle, None, None]:
        for i in range(max_cycles):
            if image_generator:
                try:
                    image = next(image_generator)
                except StopIteration as e:
                    _logger.warning("run_loop 执行失败: %s", e)
                    break
                except Exception as e:
                    _logger.warning("run_loop 执行失败: %s", e)
                    image = None
            else:
                image = np.random.randn(64, 128, 3).astype(np.float32)

            cycle = self.cycle(
                image=image,
                query_location=(float(i % 10), float(i // 10)),
                query_text=f"探索 周期 {i}",
                simulate_world=True,
                steps=steps,
            )

            if verbose and i % 10 == 0:
                status = "🟢" if cycle.spatial_consistency > 0.6 else "🔴"
                print(f"  Spatial Cycle {i:3d} {status} "
                      f"entities={cycle.map_entities} "
                      f"cells={cycle.map_grid_cells} "
                      f"cons={cycle.spatial_consistency:.3f} "
                      f"phi={cycle.phi_value:.3f} "
                      f"({cycle.total_time_ms:.0f}ms)")

            yield cycle

    @property
    def map(self) -> SpatialCognitiveMap:
        return self._map

    @property
    def perception(self) -> SpatialPerceptionBridge:
        return self._perception

    @property
    def reasoning(self) -> SpatialReasoningBridge:
        return self._reasoning

    @property
    def generation(self) -> SpatialGenerationBridge:
        return self._generation

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    @property
    def last_cycle(self) -> Optional[SpatialCycle]:
        return self._cycles[-1] if self._cycles else None

    def get_state_dict(self) -> Dict[str, Any]:
        last = self.last_cycle
        return {
            "cycle_count": self._cycle_count,
            "map": self._map.to_api_state(),
            "perception": self._perception.get_state_dict(),
            "reasoning": self._reasoning.get_state_dict(),
            "generation": self._generation.get_state_dict(),
            "last_consistency": last.spatial_consistency if last else 0.5,
            "last_phi": last.phi_value if last else 0.0,
        }


def create_spatial_orchestrator(system=None, cell_size: float = 1.0,
                                grid_dim: int = 32) -> SpatialOrchestrator:
    orch = SpatialOrchestrator(cell_size=cell_size, grid_dim=grid_dim)
    if system is not None:
        orch.full_bind(system)
    return orch
