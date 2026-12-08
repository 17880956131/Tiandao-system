# -*- coding: utf-8 -*-
"""SIOF 运行态接入（方向2）— 从真实训练信号驱动全脑自我递增闭环

把 SIOF（P4/P5/P6 编排器）接到真实 `WholeBrainTrainingEngine.run_unified_step`
训练闭环：增长判据不再用离线模拟值，而是取运行态真实信号——
  - loss：`LossSourceMonitor.report()` 的真实窗口均值（run_unified_step 各并入点写入）
  - utility：`UtilitySignal.source_mean()` 的真实环境效用（推理/经验回流写入）

调用方式（与 compression_hook / weight_governance_hook 同层，§十三 调度原则）：
  `SelfIncrementalRuntime.get_instance().maybe_step(self._global_step)`
配置驱动（`unified_training.yaml` `self_incremental` 段），默认关（零回归）；
任一环节不可用 → L8 记日志降级，不中断训练。

设计来源：docs/design/自我递增优化框架设计专项.md §十二/§十三。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

import torch  # [P272] _numel 兼容统计（LTC 等非 nn.Module 组件 tensor 属性）

from common.L4_0_engines.evolution.growth_orchestrator import (
    WholeBrainGrowthOrchestrator,
)
from common.L4_0_engines.evolution.growth_fitness import region_fitness
from common.L4_0_engines.evolution.growth_bounds import load_growth_policy

logger = logging.getLogger("self_incremental_runtime")

# [P213-R3] REGISTRY 规格区 → yaml 可训练组件映射。
# 背景：whole_brain_auto_scaling.REGISTRY 的 9 个脑区规格（language/global_state/
# wave_evolver/consciousness/hidden_processing/gating/vision/auditory/world_model）
# 是"参数量估算+搜索空间"定义层，组件名与 yaml 注册名不一致，导致 SIOF 接受后
# apply_growth 全部 skipped。本映射将规格区指向其真实可训练组件（按语义/脑区）。
REGION_COMPONENT_MAP = {
    "language": "hermes_transformer",          # 语言区 → 四头 Transformer
    "global_state": "universal_subspace",      # 全局状态区 → 统一子空间
    "wave_evolver": "cognitive_matrix_core",   # 波演化区 → 认知矩阵核心（_wave_evolver 真实载体）
    "consciousness": "hilbert_consciousness",  # 意识区 → 希尔伯特意识
    "hidden_processing": "unified_neural_layer",  # 隐藏层区 → 统一神经层
    "gating": "modular_attention",             # 门控区 → 模块化注意力
    "vision": "spiking_rnn",                   # 视觉区 → 脉冲 RNN
    "auditory": "audio_encoder",               # 听觉区 → 音频编码器
    "world_model": "jepa_world_model",         # 世界模型区 → JEPA
}

# [P216/P217-R4] yaml 未注册但真实存在的组件类（SIOF 增长专用 fallback）。
# wave_evolver 真实载体是 CognitiveMatrixCore._wave_evolver（3D 卷积波演化器），
# 但该核心组件不在 brain_trainable_components.yaml 训练组件表中（经优化器覆盖
# 列表参与训练）。CognitiveMatrixCore 为 BaseSingleton：cls() 幂等返回单例实例
# 且保留权重（不重置子模块），故增长作用在训练中的实例之上。
REGION_COMPONENT_CLASSES = {
    "cognitive_matrix_core": {
        "class_path": "common.L4_1_models.matrix.core",
        "class_name": "CognitiveMatrixCore",
        "kwargs": {},
    },
}

# [P213-R3] 结构参数名同义词：REGISTRY tunable key → 组件实际参数名。
# 两套体系命名不一致（d_model vs dim、num_heads vs n_heads、num_layers vs n_layers），
# 增长方法解析时按同义词归一化，找到组件真实实现的方法名。
PARAM_SYNONYMS = {
    "d_model": ["dim", "d_model", "hidden_dim", "hidden_size"],
    "dim": ["dim", "d_model", "hidden_dim", "input_dim", "output_dim"],
    "num_heads": ["n_heads", "num_heads", "heads"],
    "num_layers": ["n_layers", "num_layers", "layers", "num_hidden_layers"],
    "hidden_dim": ["hidden_dim", "hidden_size", "dim", "d_model"],
    "latent_dim": ["latent_dim", "latent_size", "dim"],
    "state_dim": ["state_dim", "state_size", "hidden_dim"],
    "gate_dim": ["gate_dim", "d_model", "dim", "hidden_dim"],
    "channels": ["channels", "cnn_dim"],
    "steps": ["steps", "time_steps", "spike_steps"],
}

# [P213-R2] 项目根：从 evolution/ 目录上溯 4 层（L4_0_engines→common→src→项目根）
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))



class SelfIncrementalRuntime:
    """SIOF 运行态单例：真实训练信号 → 全脑自我递增闭环。"""

    _instance: Optional["SelfIncrementalRuntime"] = None

    @classmethod
    def get_instance(cls) -> "SelfIncrementalRuntime":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试隔离：重置单例（下次 get_instance 重新加载配置）"""
        cls._instance = None

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        policy: Optional[Dict[str, Any]] = None,
        region_specs: Optional[List[Any]] = None,
        budgets: Optional[Dict[str, float]] = None,
        audit_fn: Optional[Callable[[str, Any], bool]] = None,
    ):
        self._cfg = config if config is not None else self._load_config()
        self.enabled = bool(self._cfg.get("enabled", False))
        self.interval = max(1, int(self._cfg.get("interval", 50)))
        self.population_style = bool(self._cfg.get("population_style", False))
        self.loss_source_map: Dict[str, str] = dict(
            self._cfg.get("loss_source_map", {}) or {})
        self.utility_source_map: Dict[str, str] = dict(
            self._cfg.get("utility_source_map", {}) or {})
        self._audit_fn = audit_fn

        self._policy = policy if policy is not None else load_growth_policy()

        specs = region_specs if region_specs is not None else self._build_specs()
        self._specs = {s.region_id: s for s in specs}
        self._budgets = (budgets if budgets is not None
                         else self._build_budgets(self._specs))

        fitness_fn = self._make_fitness_fn()
        if self.population_style:
            # 方向3：种群级进化（精英保留 + 锦标赛退火 + 交叉/变异），审计门一并注入
            from common.L4_0_engines.evolution.growth_population import (
                WholeBrainPopulationOrchestrator,
            )
            self._orchestrator = WholeBrainPopulationOrchestrator(
                specs, self._budgets, int(self._cfg.get("population_size", 6)),
                self._policy, fitness_fn, self._audit_fn)
        else:
            self._orchestrator = WholeBrainGrowthOrchestrator(
                specs, self._budgets, self._policy, fitness_fn, self._audit_fn)
        self._best_fitness: Dict[str, float] = {}  # 种群模式：各脑区历史最优（判改善）

        # [P213-R1/R2] 增长应用扩展：组件实例缓存 + 增长钩子注册表
        self._component_instances: Dict[str, Any] = {}  # region_id → 组件实例（复用保权重）
        self._growth_hooks: Dict[str, List[Callable[[Any, Dict[str, Any]], None]]] = {}
        # [P912] bus 形状版本化契约（grow-before-declare）：grow 后 bump 形状版本标记
        self._shape_contract: Dict[str, Any] = self._load_shape_contract()
        self._shape_versions: Dict[str, str] = {
            k: v.get("shape_version", "v1")
            for k, v in (self._shape_contract.get("keys") or {}).items()
        }
        # [P272] 引擎绑定：apply_growth 实际增长后按参数量变化回调
        #   engine.on_model_scale_change(scale)（间隔自适应 SIOF 联动闭环）。
        self._engine_ref = None

        # [P914] 增长前置硬件自适应门：host RAM 水位三档裁决（配置化 P363，
        # 阈值读 growth_policy.yaml `hardware` 段，kill switch enabled 可回退）。
        _hw = dict((self._policy or {}).get("hardware") or {})
        self._hw_enabled = bool(_hw.get("enabled", True))
        self._hw_high_watermark = float(_hw.get("memory_high_watermark", 0.65))
        self._hw_danger_free_gb = float(_hw.get("danger_free_gb", 2.0))
        self._hw_reclaim_free_gb = float(_hw.get("reclaim_free_gb", 6.0))
        self._hw_max_increment = int(_hw.get("max_hidden_increment", 8))
        # 测试注入水位（None=生产真实探测）；门裁决事件流（manifest 可追溯）。
        self._mem_override: Optional[Dict[str, float]] = None
        self._growth_events: List[Dict[str, Any]] = []

        self.stats: Dict[str, Any] = {
            "enabled": self.enabled, "runs": 0, "accepted_total": 0,
            "regions": len(self._specs), "last_step": None, "last_summary": None,
        }
        self.growth_apply_stats: Dict[str, Any] = {
            "applied": 0, "skipped": 0, "failed": 0, "last_apply": None,
        }

    # ── 配置 / 规格构建 ──

    def _load_config(self) -> Dict[str, Any]:
        """unified_training.yaml `self_incremental` 段（P363 配置路由，L8 缺失→空默认关）。

        [P912] 修复双重休眠之一：原硬编码 open(configs/unified_training.yaml) 该路径
        不存在（真文件 configs/services/training/unified/unified_training.yaml），异常被
        L8 吞掉返回 {} → enabled 恒 False。改走 config_router.load_yaml_config，与全项目
        20+ 消费方同范式；路由缺失仍降级 {}（保留 L8 语义，默认关可回退）。
        """
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config,
            )
            c = load_yaml_config("unified_training", required=False) or {}
            return c.get("self_incremental") or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("self_incremental 配置加载失败(默认关): %s", str(e)[:80])
            return {}

    def _build_specs(self) -> List[Any]:
        """REGISTRY 9 区 + 自动提取组件规格（复用 P6，不重造）。"""
        specs: List[Any] = []
        try:
            from common.L4_0_engines.hardware.whole_brain_auto_scaling import REGISTRY
            specs.extend(REGISTRY)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("REGISTRY 加载降级: %s", str(e)[:80])
        if self._cfg.get("include_components", True):
            try:
                from common.L4_0_engines.evolution.growth_component_specs import (
                    build_component_specs,
                )
                specs.extend(build_component_specs())
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("组件规格提取降级: %s", str(e)[:80])
        return specs

    def _build_budgets(self, specs: Dict[str, Any]) -> Dict[str, float]:
        """预算池：优先硬件探测（auto_scaling 规划器），失败回退配置常量。

        按各规格 `importance_weight` 比例分配（重要脑区分更多预算），
        而非均分——与 `WholeBrainBudgetPlanner.allocate_budgets` 同口径。
        """
        try:
            from common.L4_0_engines.hardware.auto_scaling import HardwareProfiler
            from common.L4_0_engines.hardware.whole_brain_auto_scaling import (
                WholeBrainBudgetPlanner,
            )
            planner = WholeBrainBudgetPlanner(HardwareProfiler.profile())
            total = float(planner.total_budget_params_m)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("硬件预算探测降级: %s", str(e)[:80])
            total = float(self._cfg.get("budget_params_m", 100.0))

        weights = {rid: max(float(getattr(sp, "importance_weight", 0.0) or 0.0), 0.0)
                   for rid, sp in specs.items()}
        wsum = sum(weights.values())
        if wsum <= 0:  # 无权重信息 → 均分兜底
            n = max(len(specs), 1)
            return {rid: total / n for rid in specs}
        return {rid: total * (w / wsum) for rid, w in weights.items()}

    def _make_fitness_fn(self) -> Callable[[Any], float]:
        """按 genome.region_id 分派真实信号（loss 源映射 + 效用源映射）。"""
        specs, budgets, policy = self._specs, self._budgets, self._policy
        loss_map, util_map = self.loss_source_map, self.utility_source_map

        def _fit(genome: Any) -> float:
            rid = genome.region_id
            spec = specs.get(rid)
            cfg = {k: g.value for k, g in genome.gene_loci.items()}
            params_m = float(spec.estimate_params(cfg)) if spec is not None else 0.0
            return float(region_fitness(
                rid, params_m, budgets.get(rid, 0.0), policy,
                loss_source=loss_map.get(rid), utility_source=util_map.get(rid)))

        return _fit

    # ── [P914] 增长前置硬件自适应门（host RAM 水位三档裁决）──

    def _probe_host_memory(self) -> Dict[str, float]:
        """探测宿主物理内存水位（host 域，非 GPU 显存）。

        口径复用 L3_0_base/hardware/capabilities._probe_memory：
        Windows 走 win32_ctypes.mem_status → (total, avail, load%) 字节/百分比；
        失败回退 psutil。测试用 self._mem_override 注入紧张/充足场景；
        生产默认真实探测（L8：探测失败返回 0 水位 → 保守拒绝，不冒险增长）。
        """
        if self._mem_override is not None:
            return dict(self._mem_override)
        try:
            from common.L3_0_base.os_abstraction import (
                win32_ctypes as _w32,
            )
            st = _w32.mem_status()
            if st:
                return {"total_gb": float(st[0]) / 1024 ** 3,
                        "avail_gb": float(st[1]) / 1024 ** 3,
                        "load_pct": float(st[2])}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("[P914] host 内存探测降级: %s", str(e)[:80])
        try:
            import psutil
            vm = psutil.virtual_memory()
            return {"total_gb": float(vm.total) / 1024 ** 3,
                    "avail_gb": float(vm.available) / 1024 ** 3,
                    "load_pct": float(vm.percent)}
        except Exception as e:  # noqa: BLE001 — L8：探测失败保守 0 水位
            logger.debug("_probe_host_memory 执行失败: %s", e)
            logger.warning("[P914] host 内存探测失败→保守拒绝增长")
            return {"total_gb": 0.0, "avail_gb": 0.0, "load_pct": 0.0}

    def _estimate_growth_delta_gb(self, rid: str,
                                  new_cfg: Dict[str, int]) -> float:
        """[P914/规则W] 估算一次增长的内存增量 GB。

        复用 whole_brain_auto_scaling._estimate_memory 口径
        （weight fp32 4B + optimizer 8B/param + grad 4B + activation 3%×4B；
        不含 system 2GB——增量部分）。L8：规格缺失/估算异常 → 0.0（不阻断，
        降级为主门槛 avail/load 绝对阈值）。
        """
        try:
            spec = self._specs.get(rid)
            est = getattr(spec, "estimate_params", None)
            if est is None or not new_cfg:
                return 0.0
            new_m = float(est(new_cfg))
            cur_cfg = {}
            inst = self._component_instances.get(rid)
            if inst is not None:
                for k in new_cfg:
                    cv = getattr(inst, k, None)
                    if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                        cur_cfg[k] = int(cv)
            old_m = float(est(cur_cfg)) if cur_cfg else 0.0
            delta_m = max(new_m - old_m, 0.0)
            if delta_m <= 0.0:
                return 0.0
            weight = delta_m * 1e6 * 4 / 1024 ** 3
            opt = delta_m * 1e6 * 8 / 1024 ** 3
            grad = weight
            act = delta_m * 1e6 * 0.03 * 4 / 1024 ** 3
            return weight + opt + grad + act
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_estimate_growth_delta_gb 执行失败: %s", e)
            return 0.0

    def _hardware_gate(self, accepted_details: Dict[str, Dict[int, int]]
                       ) -> "tuple[Dict[str, Dict[str, int]], List[Dict[str, Any]]]":
        """增长前置硬件门：对 SIOF 已接受的各区新结构配置做三档裁决。

        裁决（阈值全部来自 growth_policy.yaml `hardware` 段，P363）：
          - reject：used 占比 ≥ memory_high_watermark(0.65)，或可用 <
            danger_free_gb(2.0GB)，或「可用 − 增长预估增量」仍 < danger_free_gb
            → 剔除该区（破规则 W 红线，绝不冒险增长）。
          - degrade：可用 < reclaim_free_gb(6.0GB) 但未破红线 → 按余量折算
            步长上限 cap = max_hidden_increment × (avail/reclaim_free_gb)，
            收缩每个结构 key 的目标值（只增不减，按 cap 截断增量）。
          - pass：水位健康 → 仍受 max_hidden_increment 单代步长上限约束。

        Returns:
            (filtered_details, events)。filtered_details 可直接喂 apply_growth；
            events 为每区一条裁决记录（tier=reject/degrade/pass，含阈值与结果），
            写增长日志/世代 manifest 可追溯字段 growth_events。
        """
        events: List[Dict[str, Any]] = []
        details = accepted_details or {}
        if not self._hw_enabled or not details:
            return dict(details), events

        mem = self._probe_host_memory()
        avail = float(mem.get("avail_gb", 0.0))
        load_pct = float(mem.get("load_pct", 0.0))
        load_frac = load_pct / 100.0 if load_pct > 1.0 else load_pct

        filtered: Dict[str, Dict[str, int]] = {}
        for rid, new_cfg in details.items():
            new_cfg = dict(new_cfg or {})
            ev: Dict[str, Any] = {
                "rid": rid, "avail_gb": round(avail, 2),
                "load_pct": round(load_frac * 100.0, 1),
                "proposed": dict(new_cfg),
            }
            # 规则 W 危险红线 → 拒绝（红线判定在实例化之前，拒绝时不创建组件）
            est_delta_gb = self._estimate_growth_delta_gb(rid, new_cfg)
            ev["est_delta_gb"] = round(est_delta_gb, 3)
            if (load_frac >= self._hw_high_watermark
                    or avail < self._hw_danger_free_gb
                    or (avail - est_delta_gb) < self._hw_danger_free_gb):
                ev["tier"] = "reject"
                ev["reason"] = (
                    f"redline: load={load_frac:.2f}(>="
                    f"{self._hw_high_watermark}) or avail={avail:.2f}GB(<"
                    f"{self._hw_danger_free_gb}) or post-est<"
                    f"{self._hw_danger_free_gb}")
                events.append(ev)
                logger.warning("[P914] 增长门拒绝 %s: %s", rid, ev["reason"])
                continue

            # 未破红线 → 取当前结构值，按档位折算步长上限
            inst = self._get_or_create_component(rid)
            cur_vals: Dict[str, int] = {}
            if inst is not None:
                for k in new_cfg:
                    cv = getattr(inst, k, None)
                    if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                        cur_vals[k] = int(cv)

            if avail < self._hw_reclaim_free_gb:
                headroom = max(0.0, avail / self._hw_reclaim_free_gb)
                cap = max(1, int(self._hw_max_increment * headroom))
                tier = "degrade"
            else:
                cap = self._hw_max_increment
                tier = "pass"

            capped_cfg: Dict[str, int] = {}
            for k, target in new_cfg.items():
                target = int(target)
                cur = cur_vals.get(k)
                if cur is None or target <= cur:
                    capped_cfg[k] = target
                    continue
                inc = target - cur
                if inc > cap:
                    capped_cfg[k] = cur + cap
                else:
                    capped_cfg[k] = target
            ev["tier"] = tier
            ev["cap"] = cap
            ev["result"] = dict(capped_cfg)
            events.append(ev)
            if tier == "degrade":
                logger.info(
                    "[P914] 增长门降级 %s: avail=%.2fGB(<%.1f) cap=%d %s→%s",
                    rid, avail, self._hw_reclaim_free_gb, cap,
                    dict(new_cfg), capped_cfg)
            filtered[rid] = capped_cfg
        return filtered, events

    # ── 训练步接入 ──

    def on_train_step(self, step: int) -> Optional[Dict[str, Any]]:
        """run_unified_step 每步调用：按 interval 周期性执行一代全脑增长。"""
        if not self.enabled:
            return None
        if step is None or int(step) % self.interval != 0:
            return None
        return self.maybe_step(step)

    def maybe_step(self, step: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """执行一代全脑自我递增（L8：异常记日志降级，不中断训练）。

        [P213-R2] 增长应用闭环：accepted 的脑区自动提取新结构配置
        （accepted_details: {region_id: config}），并调用 apply_growth()
        驱动组件真实增长（如 LTC grow_neurons），使 SIOF 完成
        "搜索 → 应用" 闭环，而非只停留在规格层。
        """
        if not self.enabled:
            return None
        try:
            results = self._orchestrator.step()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("SIOF 增长步降级: %s", str(e)[:100])
            return None

        accepted_details: Dict[str, Dict[str, int]] = {}
        if self.population_style:
            # 种群模式：以"历史最优被刷新"作为接受（首次仅记基线不计数）
            accepted: List[str] = []
            saturated: List[str] = []
            for rid, r in results.items():
                bf = float(r.get("best_fitness", 0.0))
                prev = self._best_fitness.get(rid)
                if prev is None:
                    self._best_fitness[rid] = bf
                else:
                    if bf > prev + 1e-9:
                        accepted.append(rid)
                        cfg = r.get("config") or {}
                        if cfg:
                            accepted_details[rid] = dict(cfg)
                    self._best_fitness[rid] = max(prev, bf)
        else:
            accepted = [rid for rid, r in results.items() if r.get("accepted")]
            saturated = [rid for rid, r in results.items() if r.get("saturated")]
            for rid in accepted:
                cfg = results[rid].get("config") or {}
                if cfg:
                    accepted_details[rid] = dict(cfg)

        summary = {
            "step": step,
            "regions": len(results),
            "accepted": accepted,
            "accepted_count": len(accepted),
            "saturated_count": len(saturated),
            "accepted_details": accepted_details,
        }
        self.stats["runs"] += 1
        self.stats["accepted_total"] += len(accepted)
        self.stats["last_step"] = step
        self.stats["last_summary"] = summary
        if accepted:
            logger.info("SIOF 增长: step=%s 接受 %d 区 %s", step, len(accepted), accepted)
            # [P914] 增长前置硬件自适应门：三档裁决（放行/降级/拒绝），在喂给
            # apply_growth 之前拦截；拒绝/降级事件写 growth_events（可追溯）。
            # 边界：只过滤/缩放 accepted_details，不改已验 grow 执行链。
            accepted_details, gate_events = self._hardware_gate(accepted_details)
            self._growth_events.extend(gate_events)
            summary["growth_events"] = gate_events
            _rejected = [e["rid"] for e in gate_events if e.get("tier") == "reject"]
            if _rejected:
                accepted = [r for r in accepted if r not in _rejected]
                summary["accepted"] = accepted
                summary["accepted_count"] = len(accepted)
            # [P213-R2] 自动应用增长（SIOF 内部闭环）
            if accepted_details:
                self.apply_growth(accepted_details)
        return summary

    # ── [P213-R2] 增长应用扩展（SIOF 搜索 → 组件真实增长闭环）──

    def register_growth_hook(
        self, region_id: str,
        hook: Callable[[Any, Dict[str, Any]], None]) -> None:
        """注册增长钩子：组件增长应用后被调用 hook(instance, config)。

        用途：外部装配方（如训练引擎）借此感知结构变化并重建优化器
        （[P213-R1] 优化器重建——torch 优化器不感知参数形状变化）。
        """
        self._growth_hooks.setdefault(region_id, []).append(hook)

    def bind_engine(self, engine: Any) -> None:
        """[P272] 绑定训练引擎：apply_growth 实际增长后按参数量变化回调
        engine.on_model_scale_change(scale)——SIOF 扩层扩维 → 间隔自动拉长
        （P270 联动闭环；L8：绑定对象无该方法时静默忽略）。"""
        if engine is None:
            return
        if not callable(getattr(engine, "on_model_scale_change", None)):
            return
        if self._engine_ref is engine:
            return  # 幂等
        self._engine_ref = engine

    def _load_component_meta(self, region_id: str) -> Optional[Dict[str, Any]]:
        """从 brain_trainable_components.yaml 读组件元信息（class_path/class_name/kwargs）。

        [P213-R3] 支持规格区→组件映射：REGISTRY 规格区（language 等）经
        REGION_COMPONENT_MAP 映射到 yaml 真实组件名后再读取。

        [P216/P217-R4] yaml 无注册时回退 REGION_COMPONENT_CLASSES 类映射
        （wave_evolver 真实载体 CognitiveMatrixCore 未注册进训练组件表，
        但为 BaseSingleton，cls() 幂等返回单例且保留权重——增长作用在
        训练中的实例之上，不重置子模块）。
        """
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config,
            )
            # [P912] 修复漏修（独立复核发现）：原硬编码 open(configs/brain_trainable_components.yaml)
            # 该路径不存在（真文件 configs/services/training/unified/brain_trainable_components.yaml），
            # FileNotFoundError 被 L8 吞 → 返回 None → apply_growth 全部 no_instance 空转、grow_*/
            # hook/版本 bump 永不真触发。改走 config_router（P363），与 _load_config 同范式；
            # 路由缺失仍降级 None（保留 L8 语义）。
            cfg = load_yaml_config(
                "brain_trainable_components", required=False) or {}
            comp_name = REGION_COMPONENT_MAP.get(region_id, region_id)
            comp = (cfg.get("components") or {}).get(comp_name)
            if not comp:
                # [P216/P217-R4] yaml 未注册 → 类映射回退
                fallback = REGION_COMPONENT_CLASSES.get(comp_name)
                if not fallback:
                    return None
                meta = dict(fallback)
                meta["_component_name"] = comp_name
                return meta
            meta = dict(comp)
            meta["_component_name"] = comp_name  # 记录实际组件名（供 grow 定位）
            return meta
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("组件元信息加载降级 %s: %s", region_id, str(e)[:80])
            return None

    def _get_or_create_component(self, region_id: str) -> Optional[Any]:
        """获取（或按 yaml 首次创建）组件实例。

        复用缓存实例是关键：增长必须在"已训练权重"之上扩展，
        而非重新实例化丢失权重（[P213] 增长不丢知识）。
        """
        if region_id in self._component_instances:
            return self._component_instances[region_id]
        meta = self._load_component_meta(region_id)
        if not meta:
            return None
        try:
            import importlib
            mod = importlib.import_module(meta.get("class_path", ""))
            cls = getattr(mod, meta.get("class_name", ""))
            kwargs = dict(meta.get("kwargs") or {})
            instance = cls(**kwargs)
            self._component_instances[region_id] = instance
            logger.info("SIOF 增长: 实例化组件 %s (%s)",
                        region_id, meta.get("class_name", ""))
            return instance
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("SIOF 组件实例化降级 %s: %s", region_id, str(e)[:100])
            return None

    def _load_shape_contract(self) -> Dict[str, Any]:
        """[P912] 加载 bus 形状版本化契约（bus_topology.yaml growth_shape_contract 段）。

        配置驱动（P363，走 config_router）；缺失/关闭 → 空契约（不做声明门控，零变化）。
        """
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config,
            )
            bus = load_yaml_config("model_cognitive_assembly_bus_topology",
                                  required=False) or {}
            contract = (bus.get("bus_contract") or {}).get(
                "growth_shape_contract") or {}
            if not bool(contract.get("enabled", False)):
                return {}
            return contract
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("bus 形状契约加载降级: %s", str(e)[:80])
            return {}

    def _bump_shape_version(self, rid: str,
                            new_cfg: Dict[str, int]) -> Dict[str, str]:
        """[P912] grow 成功后：把该产区(produced_by==rid)的 bus 键形状版本 bump 一级。

        返回 {bus_key: 旧版本→新版本} 记录；无对应声明键的区内增长返回 {}。
        未在契约登记的产区 grow → 记录 undeclared（审计门，不硬阻断——P912 §3.3
        下游适配登记为后续实测阶段）。版本标记进 growth_apply_stats 供下游按版本适配。
        """
        bumped: Dict[str, str] = {}
        keys = self._shape_contract.get("keys") or {}
        if not keys:
            return bumped
        owned = [k for k, v in keys.items() if v.get("produced_by") == rid]
        for k in owned:
            old = self._shape_versions.get(k, "v1")
            # vN → v(N+1)（轻量整数 bump，不解析复杂语义版本）
            try:
                n = int(old.lstrip("v"))
                new = f"v{n + 1}"
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("_bump_shape_version 执行失败: %s", e)
                new = old + "+"
            self._shape_versions[k] = new
            bumped[k] = f"{old}->{new}"
            logger.info("[P912] bus 形状版本 bump: %s(produced_by=%s) %s config=%s",
                        k, rid, bumped[k], new_cfg)
        return bumped

    def apply_growth(self, accepted_details: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """把 SIOF 接受的各脑区新结构配置应用到真实组件。

        规则：
          - 结构参数 key（如 n_neurons）→ 调用组件 `grow_<key>`（grow_neurons）
          - 组件实例复用缓存（首次按 yaml 创建），保证旧权重保留
          - 无 grow_* 方法的组件跳过（记为 skipped，不视为失败）
          - 任一环节异常 → L8 记日志降级，不中断
          - 应用成功后触发该 region 注册的增长钩子（供重建优化器）

        Args:
            accepted_details: {region_id: {struct_key: new_value}}

        Returns:
            应用报告 {applied, skipped, failed, detail: {rid: status}}
        """
        detail: Dict[str, str] = {}
        applied = skipped = failed = 0
        # [P272] 参数量变化统计（间隔自适应联动：scale = 增长后/增长前）
        _numel_before: Dict[str, int] = {}
        _numel_after: Dict[str, int] = {}

        for rid, new_cfg in (accepted_details or {}).items():
            instance = self._get_or_create_component(rid)
            if instance is None:
                detail[rid] = "no_instance"
                skipped += 1
                continue

            changed = False
            try:
                def _numel(_inst: Any) -> int:
                    """[P272] 参数量统计，兼容多形态组件：
                    1) parameters()（nn.Module）2) state_dict()（dict[str,tensor]）
                    3) __dict__ 内 torch.Tensor（非 nn.Module 组件，如 LTC 的 W_in/W_rec）。"""
                    try:
                        _p = getattr(_inst, "parameters", None)
                        if callable(_p):
                            _n = sum(int(t.numel()) for t in _p() or [])
                            if _n > 0:
                                return _n
                        _sd = getattr(_inst, "state_dict", None)
                        if callable(_sd):
                            _n = sum(int(t.numel()) for t in _sd().values()
                                      if hasattr(t, "numel"))
                            if _n > 0:
                                return _n
                        _n = 0
                        for _v in vars(_inst).values():
                            if isinstance(_v, torch.Tensor):
                                _n += int(_v.numel())
                            elif isinstance(_v, dict):
                                for _t in _v.values():
                                    if isinstance(_t, torch.Tensor):
                                        _n += int(_t.numel())
                        return _n
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("_numel 执行失败: %s", e)
                        return 0
                _numel_before[rid] = _numel(instance)
                for key, new_value in (new_cfg or {}).items():
                    # [P213-R3] 方法名解析：结构参数 key → grow 方法
                    #   1) 直拼: n_neurons → grow_n_neurons
                    #   2) 剥前缀: n_neurons → grow_neurons; num_layers → grow_layers
                    #   3) 同义词归一化: num_layers → (n_layers 组件实现) → grow_n_layers
                    candidates = [
                        f"grow_{key}",
                        f"grow_{key[2:]}" if key.startswith("n_") else None,
                        f"grow_{key[4:]}" if key.startswith("num_") else None,
                    ]
                    for syn in PARAM_SYNONYMS.get(key, []):
                        if syn == key:
                            continue
                        candidates.append(f"grow_{syn}")
                    fn = None
                    for c in candidates:
                        if not c:
                            continue
                        f = getattr(instance, c, None)
                        if callable(f):
                            fn = f
                            break
                    if fn is None:
                        logger.debug("SIOF 增长: %s 无 %s() 方法, 跳过", rid,
                                     "/".join(c for c in candidates if c))
                        continue
                    result = fn(new_value)
                    # [P213-R3] noop（目标≤当前，未实际增长）不计入 changed
                    if isinstance(result, dict) and result.get("status") == "noop":
                        continue
                    changed = True
                    logger.info("SIOF 增长应用: %s.%s(%s) → %s",
                                rid, getattr(fn, "__name__", "?"), new_value, result)
                if not changed:
                    detail[rid] = "no_grow_method"
                    skipped += 1
                else:
                    # [P213-R1] 触发增长钩子（优化器重建等外部监听）
                    for hook in self._growth_hooks.get(rid, []):
                        try:
                            hook(instance, dict(new_cfg))
                        except Exception as e:  # noqa: BLE001 — L8
                            logger.debug("SIOF 增长钩子降级 %s: %s", rid, str(e)[:80])
                    detail[rid] = "grown"
                    applied += 1
                    _numel_after[rid] = _numel(instance)
                    # [P912] bus 形状版本化：grow 成功后 bump 该产区 bus 键形状版本
                    _bumped = self._bump_shape_version(rid, dict(new_cfg))
                    if _bumped:
                        detail[rid + "@shape"] = _bumped
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("SIOF 增长应用降级 %s: %s", rid, str(e)[:100])
                detail[rid] = f"failed:{str(e)[:60]}"
                failed += 1

        report = {"applied": applied, "skipped": skipped, "failed": failed,
                  "detail": detail}
        self.growth_apply_stats = {
            "applied": self.growth_apply_stats.get("applied", 0) + applied,
            "skipped": self.growth_apply_stats.get("skipped", 0) + skipped,
            "failed": self.growth_apply_stats.get("failed", 0) + failed,
            "last_apply": report,
        }
        if applied:
            logger.info("SIOF 增长应用: %d 区增长, %d 跳过, %d 失败", applied, skipped, failed)
            # [P272] 间隔自适应 SIOF 联动：按参数量变化回调引擎
            #   scale = 增长后总参数量 / 增长前总参数量（≥1.0，仅统计实际增长区）
            if self._engine_ref is not None:
                try:
                    _b = sum(_numel_before.get(r, 0) for r in _numel_after)
                    _a = sum(_numel_after.values())
                    if _b > 0 and _a > _b:
                        _scale = max(1.0, _a / float(_b))
                        self._engine_ref.on_model_scale_change(_scale)
                except Exception as e:  # noqa: BLE001 — L8 联动失败不中断
                    logger.debug("SIOF→间隔联动降级: %s", str(e)[:80])
        return report

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：配置 + 统计（供健康面板/审计消费）。"""
        return {
            "enabled": self.enabled,
            "interval": self.interval,
            "regions": len(self._specs),
            "loss_source_map": dict(self.loss_source_map),
            "stats": dict(self.stats),
            "growth_apply_stats": dict(self.growth_apply_stats),
            "growth_events": list(self._growth_events),
        }


__all__ = ["SelfIncrementalRuntime"]
