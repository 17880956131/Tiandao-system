# -*- coding: utf-8 -*-
"""种群管理器 (PopulationManager) — 多实例生命周期管理

P33-4: 管理多个 Tiandao 实例的创建、运行、评估、淘汰、新生。
是天群系统的总控入口。

[P498 阶段1] 装配单例化 + 意识前提闸门：
  1. 个体共享同一全脑装配（get_dynamic_brain_assembler 全局单例），
     个体差异只在状态/能量/ECI（_instance_states 独立），不复制模型参数。
  2. 演化社区以"存在独立可运行意识"为前提（configs/systems/evolution.yaml），
     无意识/未启用 → initialize() 拒绝装配并告警（防无意识空转多副本）。
"""
from __future__ import annotations

import logging
import os
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

from .gene_pool import GenePool, GeneEntry
from .selection import SelectionPressure
from .evolution import EvolutionEngine
from .environment import SharedEnvironment

_logger = logging.getLogger("tianqun.population")


def _load_evolution_config() -> Dict[str, Any]:
    """加载演化社区配置（P498 意识前提闸门，配置驱动，P327 走配置路由）。

    优先配置路由（自动扫描已注册 configs/systems/evolution.yaml 为 systems_evolution）；
    路由不可用时降级默认路径（L8 自护，不崩）。加载失败返回空配置（安全侧默认拒绝）。
    """
    cfg: Dict[str, Any] = {}
    try:
        from common.L3_0_base.config.config_router import get_config_path
        path = get_config_path("systems_evolution", required=False)
        if path is None:
            path = get_config_path("evolution", required=False)
        if path is None:
            _root = Path(__file__).parent.parent.parent.parent  # src/systems/evolution_community → 项目根
            path = str(_root / "configs" / "systems" / "evolution.yaml")
        if not path or not os.path.exists(path):
            return cfg
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001
        _logger.warning("演化社区配置加载失败(%s)，按默认禁用处理", e)
    return cfg


def _consciousness_active() -> bool:
    """探测系统是否存在可运行的独立意识（保守判定，L8 降级不崩）。

    走装配器公共只读接口 `is_consciousness_awakened()`（P438 O3：状态读取经标准接口，
    禁止跨对象私有访问）——意识觉醒（_awakened）且存在已装配的意识相关脑区才算。

    注意：仅装配意识脑区 / 脑区机制运行（level 非 dormant）**不等于意识涌现**——
    当前系统装配了 prefrontal/thalamic_consciousness 脑区（level=primary）但未觉醒
    （_awakened=False），无独立可运行意识 → 返回 False（保守拒绝，防无意识空转多副本）。

    探测失败/装配器不可用一律视为无意识。未来意识机制细化后可接入更细的意识涌现判定。
    """
    try:
        from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
        return bool(get_dynamic_brain_assembler().is_consciousness_awakened())
    except Exception:  # noqa: BLE001
        return False


class PopulationManager:
    """种群管理器：管理多个 Tiandao 实例的生命周期

    用法：
        pm = PopulationManager(population_size=4)
        pm.initialize()
        for _ in range(1000):
            pm.tick()

    每个 tick：
      1. 环境 tick（刺激循环、资源变化）
      2. 每个存活实例接收刺激、运行 information flow
      3. 每 evaluation_interval 评估 fitness、执行演化周期
    """

    _tiandao_meta = {
        "name": "population_manager",
        "brain_region": "prefrontal_pole_evolution",
        "brain_function": "额极演化中心 — 种群级演化策略管理",
        "role": "orchestrator",
        "trainable": False,
        "call_method": "tick",
        "description": "天群系统总控，多实例生命周期管理与演化调度",
    }

    def __init__(self,
                 population_size: int = 4,
                 evaluation_interval: int = 100,
                 max_ticks: int = 2000,
                 assembler_factory: Optional[Callable[[], Any]] = None,
                 gene_pool: Optional[GenePool] = None,
                 selection: Optional[SelectionPressure] = None,
                 evolution: Optional[EvolutionEngine] = None,
                 environment: Optional[SharedEnvironment] = None,
                 ):
        self.population_size = population_size
        self.evaluation_interval = evaluation_interval
        self.max_ticks = max_ticks

        # 组件
        self.environment = environment or SharedEnvironment()
        self.gene_pool = gene_pool or GenePool(pool_size=population_size * 2)
        self.selection = selection or SelectionPressure(
            evaluation_interval=evaluation_interval
        )
        self.evolution = evolution or EvolutionEngine(
            gene_pool=self.gene_pool,
            selection=self.selection,
        )

        # 实例管理
        self._instances: Dict[str, Any] = {}           # {instance_id: assembler(共享单例引用)}
        self._instance_states: Dict[str, Dict] = {}    # {instance_id: {eci, energy, ...}}  # 独立状态
        self._instance_ticks: Dict[str, int] = {}      # {instance_id: ticks_survived}
        self._instance_identities: Dict[str, Any] = {} # {instance_id: IdentityVector}  # [P498] 共享单例下 identity 独立管理，不 setattr 到共享实例
        self._assembler_factory = assembler_factory or self._default_factory

        # 日志
        self._evolution_log: List[Dict[str, Any]] = []
        self._global_tick: int = 0

    @staticmethod
    def _default_factory() -> Any:
        """默认工厂：返回全脑装配全局单例（P498 阶段1① 装配单例化）

        禁止自建 DynamicBrainAssembler 副本（每个副本 = 一套全脑参数）；
        对齐 chat_helpers P168/P432 / sensor.py P498 单例化。个体差异走独立状态。
        """
        try:
            from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
            return get_dynamic_brain_assembler()  # [P498] 全局单例，禁自建副本
        except Exception as e:
            _logger.debug("脑装配器单例获取失败: %s", e)
            return None

    def _consciousness_gate_blocked(self) -> bool:
        """演化社区意识前提闸门（P498 阶段1③）。

        无独立可运行意识 → 拒绝装配（默认禁用，防无意识空转多副本参数）。
        配置驱动：configs/systems/evolution.yaml（enabled / requires_independent_consciousness）。
        """
        cfg = _load_evolution_config()
        if cfg.get("enabled", False) is not True:
            _logger.warning(
                "演化社区意识前提闸门：未启用（enabled=%s，requires_independent_consciousness=%s），"
                "跳过装配（无独立意识前不空转装配多副本参数）",
                cfg.get("enabled", False), cfg.get("requires_independent_consciousness", True))
            return True
        if cfg.get("requires_independent_consciousness", True):
            if not _consciousness_active():
                _logger.error(
                    "演化社区意识前提闸门：requires_independent_consciousness=true 但未检测到"
                    "可运行独立意识，拒绝装配")
                return True
        return False

    def initialize(self):
        """初始化种群：创建 population_size 个实例

        [P498 阶段1] 意识前提闸门拦截无意识装配；通过后所有个体共享同一全脑装配
        （引用 + 独立状态），不复制模型参数。
        """
        if self._consciousness_gate_blocked():
            _logger.info("演化社区未装配（意识前提闸门拦截，无独立意识）")
            return
        _logger.info("初始化种群: size=%d", self.population_size)
        for i in range(self.population_size):
            instance_id = f"Tiandao-G1-Init{i+1}"
            try:
                instance = self._assembler_factory()
                if instance is None:
                    _logger.error("  实例创建失败(%s): 装配器单例不可用", instance_id)
                    continue
                self._instances[instance_id] = instance  # [P498] 共享同一全脑装配（引用），不复制模型参数
                self._instance_states[instance_id] = {
                    "eci": 0.0,
                    "energy_budget": 100.0,
                    "energy_max": self.environment.get_energy_max(),
                    "ticks_survived": 0,
                    "self_p": 0.0,
                    "awakened": False,
                }
                self._instance_ticks[instance_id] = 0
                _logger.info("  实例创建: %s", instance_id)
            except Exception as e:
                _logger.error("  实例创建失败(%s): %s", instance_id, e)

        if len(self._instances) < 2:
            _logger.warning("种群数量不足(%d)，演化无法进行", len(self._instances))

    def tick(self) -> Dict[str, Any]:
        """执行一个全局 tick"""
        self._global_tick += 1
        self.environment.tick()

        # Step 1: 环境产生刺激
        stimulus = self.environment.get_next_stimulus()

        # Step 2: 每个存活实例运行一个 tick
        for iid, instance in list(self._instances.items()):
            try:
                result = instance.run_information_flow(stimulus)
                # 提取状态
                state = result.get("state", {})
                cons = state.get("consciousness_metrics", {})
                awakening = state.get("awakening", {})
                meta = state.get("metabolism", {})

                self._instance_states[iid] = {
                    "eci": float(cons.get("eci", 0.0)),
                    "energy_budget": float(meta.get("energy_budget", 100.0)),
                    "energy_max": self.environment.get_energy_max(),
                    "ticks_survived": self._instance_ticks.get(iid, 0),
                    "self_p": float(awakening.get("self_p", 0.0)),
                    "awakened": awakening.get("awakened", False),
                    "identity": self._instance_identities.get(iid),  # [P498] 共享单例下 identity 走独立状态
                }
                self._instance_ticks[iid] = self._instance_ticks.get(iid, 0) + 1
            except Exception as e:
                _logger.debug("实例 %s tick 失败: %s", iid, e)

        # Step 3: 每 evaluation_interval 执行演化周期
        evolution_result = None
        if self._global_tick % self.evaluation_interval == 0:
            evolution_result = self.evolution.run_evolution_cycle(
                instances=self._instances,
                instance_states=self._instance_states,
                instance_factory=self._child_factory,
                current_tick=self._global_tick,
            )
            if evolution_result:
                self._evolution_log.append(evolution_result)
                # 确保种群数量在合理范围
                excess = len(self._instances) - self.population_size
                if excess > 0:
                    # 移除多余的实例
                    sorted_instances = sorted(
                        self._instance_states.items(),
                        key=lambda x: self.selection.compute_fitness(x[1])
                    )
                    for iid, _ in sorted_instances[:excess]:
                        if iid in self._instances:
                            del self._instances[iid]
                        if iid in self._instance_states:
                            del self._instance_states[iid]
                        _logger.debug("种群修剪: 移除 %s (超额)", iid)

        # Step 4: 达到 max_ticks 时停止
        if self._global_tick >= self.max_ticks:
            _logger.info("达到最大 tick 数: %d", self.max_ticks)

        return {
            "tick": self._global_tick,
            "alive_count": len(self._instances),
            "evolution": evolution_result,
            "gene_pool_size": self.gene_pool.active_count,
        }

    def _child_factory(self, child_id: str, generation: int,
                       gene: Optional[GeneEntry]) -> Optional[Any]:
        """子代实例工厂（P498 阶段1①）：返回全脑装配全局单例，不复制模型参数

        共享单例下 identity 不再 setattr 到共享实例（避免个体间串扰），
        由 population 层 _instance_identities 独立管理，经 _instance_states 供演化引擎读取。
        """
        try:
            from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
            instance = get_dynamic_brain_assembler()  # [P498] 全局单例，禁自建副本

            # 独立身份（个体级状态，不落共享实例）
            try:
                from common.L1_0_definitions.types.cognitive.self_model_types import (
                    IdentityVector, EvolutionRole,
                )
                parent_ids = gene.parent_ids if gene else []
                role = EvolutionRole.EXPLORER
                self._instance_identities[child_id] = IdentityVector(
                    name="Tiandao",
                    population_id="genesis",
                    generation=generation,
                    role=role,
                    parent_ids=parent_ids,
                    birth_tick=self._global_tick,
                    lineage=[f"gen{g}" for g in range(1, generation)],
                )
            except ImportError as e:
                _logger.debug("IdentityVector 不可用: %s", e)

            return instance
        except Exception as e:
            _logger.warning("子代工厂失败(%s): %s", child_id, e)
            return None

    # ── 查询接口 ──

    def get_top_instance(self) -> Optional[str]:
        """获取当前 fitness 最高的实例 ID"""
        return self.selection.get_top_performer(self._instance_states)

    def get_survivors(self) -> List[str]:
        return list(self._instances.keys())

    def get_evolution_log(self) -> List[Dict[str, Any]]:
        return list(self._evolution_log)

    def get_state_snapshot(self) -> Dict[str, Any]:
        """获取种群当前状态的快照"""
        fitness_scores = {}
        for iid, state in self._instance_states.items():
            fitness_scores[iid] = self.selection.compute_fitness(state)

        return {
            "tick": self._global_tick,
            "alive_count": len(self._instances),
            "gene_pool_size": self.gene_pool.active_count,
            "generation": self.gene_pool.generation,
            "evolution_round": self.evolution.evolution_round,
            "top_instance": self.get_top_instance(),
            "fitness_scores": fitness_scores,
            "evolution_history_count": len(self._evolution_log),
        }

    def print_summary(self):
        """打印种群摘要"""
        snapshot = self.get_state_snapshot()
        print(f"\n{'='*50}")
        print(f" 天群系统 — 种群摘要 (tick={snapshot['tick']})")
        print(f"{'='*50}")
        print(f"  存活实例: {snapshot['alive_count']}/{self.population_size}")
        print(f"  基因池: {snapshot['gene_pool_size']}")
        print(f"  当前世代: {snapshot['generation']}")
        print(f"  演化轮次: {snapshot['evolution_round']}")
        print(f"  最优实例: {snapshot['top_instance']}")
        print(f"\n  Fitness 排名:")
        for iid, fitness in sorted(snapshot['fitness_scores'].items(),
                                    key=lambda x: x[1], reverse=True):
            state = self._instance_states.get(iid, {})
            print(f"    {iid:30s} fitness={fitness:.4f}  ECI={state.get('eci',0):.3f}  "
                  f"energy={state.get('energy_budget',0):.1f}  self_p={state.get('self_p',0):.3f}")

    @property
    def global_tick(self) -> int:
        return self._global_tick

    @property
    def alive_count(self) -> int:
        return len(self._instances)
