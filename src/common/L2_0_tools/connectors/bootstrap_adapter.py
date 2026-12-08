# -*- coding: utf-8 -*-
"""
Bootstrap 接线适配器 — 将 wiring_groups.yaml 的 bootstrap 规则转换为运行时初始化

消费:
  - configs/model/wiring/wiring_groups.yaml 中 source=bootstrap_initiator 的规则

产出:
  - 每个规则对应的组件实例，设置到 bootstrap orchestrator 上

用法:
    adapter = BootstrapWiringAdapter(bootstrap_orchestrator=self)
    adapter.wire_all()   # 替代 14 个 P0 try/except 块
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, List, Optional

from .concept_graph_genload_mixin import ConceptGraphGenLoadMixin  # [P877]

_logger = logging.getLogger("bootstrap_adapter")


class BootstrapContext:
    """Bootstrap上下文 — 为BootstrapWiringAdapter提供最小化orchestrator接口

    对齐项目原有BootstrapWiringAdapter机制，避免硬编码重复实现。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.H = type("H", (), {"dim": 256})()  # Hilbert维度
        self.vision_generative_model = None
        self._vision_device = "cpu"
        self._modules = {}

    def register_module(self, name: str, module: Any):
        """注册模块"""
        self._modules[name] = module


# ── 硬编码概念列表（与 bootstrap.py L370-L372 一致） ──
_DEFAULT_CONCEPTS = {
    "自我": 1.0, "感知": 0.8, "语言": 0.6, "知识": 0.6,
    "学习": 0.5, "认知": 0.5, "推理": 0.4, "逻辑": 0.4,
    "情感": 0.3, "记忆": 0.3, "想象": 0.2,
}

_DEFAULT_BRAIN_FLUID_CONCEPTS = [
    "学习", "思考", "探索", "记忆", "专注", "创造", "推理", "感知",
    "好奇", "变化", "新", "运动", "亮", "暗", "声音", "静止",
    "暖", "冷", "清晰", "视觉", "注意", "理解", "知识", "发现",
    "系统", "自", "主", "训", "练", "重构", "注意力", "模式",
]


def _resolve_train_topology_path() -> str:
    """P327 路由优先：优先从配置路由获取 train_topology 路径，失败回退旧路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("train_topology", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_train_topology_path 操作失败: %s", e)
    return str(os.path.join(os.path.expanduser("~"), "Desktop", "Tiandao-system", "configs", "train_topology.yaml"))


class BootstrapWiringAdapter(ConceptGraphGenLoadMixin):
    """从 wiring_groups.yaml 读取 bootstrap 规则并执行组件初始化。

    每个规则定义了：
      - component.import_path + component.class_name → 动态导入
      - component.init_args → 实例化参数
      - component.target_attr / component.target_key → 设置到 bootstrap 对象
      - component.post_init → 初始化后特殊逻辑

    v2.0: 集成全流程自动注册:
      - auto_register_all(): 启动时自动扫描代码、注册新模块、联动配置文件
      - wire_all(): 在自动注册完成后执行所有 bootstrap 接线规则
    """

    def __init__(self, bootstrap_orchestrator=None):
        self._bootstrap = bootstrap_orchestrator

    def auto_register_all(self) -> Dict[str, Any]:
        """
        启动时全自动注册: 扫描代码 → 发现模块 → 写回配置 → 联动等价/变体表。

        这是系统启动的第一阶段 (Phase 0), 在任何 bootstrap 接线之前执行。
        目的: 确保所有代码中的模块都已注册到配置中, 后续接线才能找到它们。

        Returns:
            注册结果摘要
        """
        try:
            from common.L1_0_definitions.config.integrator import ConfigIntegrator
            _ci = ConfigIntegrator.get_instance()

            _logger.info("=" * 50)
            _logger.info("[自动注册] Phase 0: 开始全模块扫描与注册")
            _logger.info("=" * 50)

            result = _ci.full_auto_register(auto_write=True)

            _logger.info(f"[自动注册] 完成: {result.get('registered_modules', 0)} 个模块已注册")
            _logger.info(f"[自动注册] 新增模块: {result.get('new_modules', 0)}")
            _logger.info(f"[自动注册] 新增等价关系: {result.get('new_equivalences', 0)}")
            _logger.info(f"[自动注册] 新增变体: {result.get('new_variants', 0)}")
            _logger.info(f"[自动注册] 层级分布: {result.get('layer_distribution', {})}")
            _logger.info(f"[自动注册] 脑区分布: {result.get('brain_region_distribution', {})}")

            print(f"\n{'='*50}")
            print(f"  [Phase 0] 自动注册完成")
            print(f"  已注册模块: {result.get('registered_modules', 0)}")
            print(f"  本次新增: {result.get('new_modules', 0)} 模块, "
                  f"{result.get('new_equivalences', 0)} 等价, "
                  f"{result.get('new_variants', 0)} 变体")
            print(f"{'='*50}\n")

            return result
        except Exception as e:
            _logger.error(f"自动注册失败: {e}")
            import traceback
            traceback.print_exc()
            return {"status": "error", "error": str(e)}

    def wire_all(self, dry_run: bool = False) -> Dict[str, Any]:
        """执行所有 source=bootstrap_initiator 的接线规则。

        v2.0: 先执行 auto_register_all() 确保所有模块已注册,
        再执行接线规则。

        Returns:
            {"ok_count": N, "fail_count": N, "results": {"rule_id": {...}, ...}}
        """
        from .group_loader import get_wiring_group_loader

        self.auto_register_all()

        loader = get_wiring_group_loader()
        rules = loader.list_wiring_rules()

        ok_count = 0
        fail_count = 0
        results: Dict[str, Any] = {}

        # 按 priority 排序（数值越小越先执行）
        # 只处理 source=bootstrap_initiator 且 via=invoke 的实例化规则
        # 排除 invoke_chain / fuse / transform 等流程编排类规则
        sorted_rules = sorted(
            [r for r in rules.values()
             if r.source == "bootstrap_initiator" and r.via == "invoke"],
            key=lambda r: r.priority,
        )

        for rule in sorted_rules:
            try:
                result = self._wire_one(rule, dry_run=dry_run)
                results[rule.id] = result
                if result.get("ok"):
                    ok_count += 1
                else:
                    fail_count += 1
            except Exception as e:
                results[rule.id] = {"ok": False, "error": str(e)}
                fail_count += 1
                _logger.debug("bootstrap rule %s failed: %s", rule.id, e)

        return {"ok_count": ok_count, "fail_count": fail_count, "results": results}

    def _wire_one(self, rule, dry_run: bool = False) -> Dict[str, Any]:
        comp = self._get_component_config(rule)
        if comp is None:
            return {"ok": False, "error": "无 component 配置"}

        import_path = comp.get("import_path", "")
        class_name = comp.get("class_name", "")
        variant_family = comp.get("variant_family", "")
        variant_name = comp.get("variant_name", "")

        if variant_family:
            try:
                from common.L1_0_definitions.config.integrator import ConfigIntegrator
                _ci = ConfigIntegrator.get_instance()
                vcfg = _ci.get_variant(variant_family, variant_name or None)
                if vcfg:
                    if not import_path:
                        import_path = vcfg.get("path", "")
                    if not class_name:
                        class_name = vcfg.get("class_name", "")
                    variant_init_args = vcfg.get("wiring", {}).get("init_params", [])
            except Exception as e:
                _logger.debug("_wire_one 操作失败: %s", e)

        if not import_path or not class_name:
            return {"ok": False, "error": "缺少 import_path 或 class_name（且 variant_family 未解析到）"}

        # [别名衍射] 通过 ConfigIntegrator 解析真实路径
        # 支持: 别名 → 真实模块名, 空壳路径 → 真实路径, 类名 → 模块路径
        try:
            # 先验证原路径是否能直接导入，能就不用再解析
            _orig_mod = _safe_import(import_path, class_name)
            _orig_cls = getattr(_orig_mod, class_name, None) if _orig_mod else None
            if _orig_cls is None:
                from common.L1_0_definitions.config.integrator import ConfigIntegrator
                _ci = ConfigIntegrator.get_instance()
                # 1. 先尝试用 import_path 解析
                _resolved_path = _ci.get_real_module(import_path)
                if _resolved_path and _resolved_path != import_path:
                    import_path = _resolved_path
                else:
                    # 2. 再尝试用 class_name 反向解析（类名 → 模块路径）
                    _resolved_cls = _ci.resolve_class(class_name)
                    if _resolved_cls is not None:
                        cls_module = _resolved_cls.__module__
                        if cls_module and cls_module != import_path:
                            import_path = cls_module
        except Exception as e:
            _logger.debug("_wire_one 操作失败: %s", e)

        # 1. 动态导入
        mod = _safe_import(import_path, class_name)
        cls = getattr(mod, class_name, None)
        if cls is None:
            # skip_init 模式下类不存在也允许通过（由 post_init 工厂负责创建）
            if comp.get("skip_init", False):
                return {"ok": True, "class": class_name, "skip_init": True, "note": "类不存在，skip_init模式跳过"}
            return {"ok": False, "error": f"模块 {import_path} 中无 {class_name}"}

        # 2. 实例化主组件（支持 dict kwargs 和 list args）
        init_args = comp.get("init_args", {})
        desc = comp.get("description", class_name)
        target_attr = comp.get("target_attr", "_extension_modules")
        target_key = comp.get("target_key")

        if dry_run:
            return {"ok": True, "class": class_name, "dry_run": True}

        # 检查是否跳过实例化（factory 模式：由 post_init 全权负责创建）
        skip_init = comp.get("skip_init", False)

        if skip_init:
            instance = None
        elif isinstance(init_args, list):
            instance = cls(*init_args)
        else:
            instance = cls(**init_args)

        # 设置到 bootstrap 对象（factory 模式跳过，由 post_init 负责）
        if not skip_init and self._bootstrap is not None:
            _set_on_bootstrap(self._bootstrap, target_attr, target_key, instance)

        # 4. 处理 class_name_extra（同模块额外类，如 GABA + DualHilbertMemory）
        extra_classes = {}
        class_name_extra = comp.get("class_name_extra", {})
        extra_init = comp.get("extra_init", {})
        for extra_key, extra_cls_name in class_name_extra.items():
            extra_cls = getattr(mod, extra_cls_name, None)
            if extra_cls is not None and self._bootstrap is not None:
                extra_instance = extra_cls(**extra_init.get(extra_key, {}))
                setattr(self._bootstrap, extra_key, extra_instance)
                extra_classes[extra_key] = extra_instance

        # 5. 处理 post_init
        post_init = comp.get("post_init", "")
        if post_init:
            self._run_post_init(post_init, instance, extra_classes, desc)

        # 6. 统一注册: skip_init 的工厂模块也要注册到 _extension_modules
        if skip_init and self._bootstrap is not None:
            _register_post_init_to_extension(self._bootstrap, rule, target_key, target_attr)

        print(f"  ✅ {desc}")

        extra_info = {}
        if extra_classes:
            extra_info = {"extra_initialized": list(extra_classes.keys())}

        return {"ok": True, "class": class_name, "extra": extra_info} if not extra_info else {
            "ok": True, "class": class_name, **extra_info,
        }

    def _run_post_init(self, post_init: str, instance: Any,
                       extra_classes: Dict[str, Any], desc: str) -> None:
        """执行初始化后特殊逻辑。"""
        bt = self._bootstrap
        if bt is None:
            return

        if post_init == "register_concepts":
            self._hilbert_post_init(bt, instance)

        elif post_init == "bind_brain_fluid":
            self._bind_brain_fluid_post_init(bt, instance)

        elif post_init == "seed_dual_memory":
            self._seed_dual_memory_post_init(bt, extra_classes)

        elif post_init == "load_generations_from_registry":
            self._load_generations_post_init(bt, instance)

        # [P877] 训练→推理闭环第一段：orchestrator_unified 世代概念权重 → ConceptGraphIntegration
        elif post_init == "load_orchestrator_concept_graph":
            self._load_orchestrator_concept_graph_post_init(bt, instance)

        elif post_init == "bind_sensor_pool_and_cognitive_stack":
            self._bind_sensor_stack_post_init(bt, instance)

        # ── P0 迁移新增 post_init ──
        elif post_init == "factory_consciousness_bridge":
            self._factory_consciousness_bridge(bt)
        elif post_init == "factory_vision_model":
            self._factory_vision_model(bt)
        elif post_init == "factory_vision_generative_model":
            self._factory_vision_generative_model(bt)
        elif post_init == "factory_topology_executor":
            self._factory_topology_executor(bt)
        elif post_init == "factory_config_integrator":
            self._factory_config_integrator(bt)
        elif post_init == "factory_deep_transformer":
            self._factory_deep_transformer(bt)
        elif post_init == "factory_godel_agent":
            self._factory_godel_agent(bt)
        elif post_init == "factory_self_state_fingerprinter":
            self._factory_self_state_fingerprinter(bt)
        elif post_init == "factory_completeness_boundary":
            self._factory_completeness_boundary(bt)
        elif post_init == "factory_env_curiosity_learner":
            self._factory_env_curiosity_learner(bt)
        elif post_init == "factory_self_assembling_model":
            self._factory_self_assembling_model(bt)
        elif post_init == "factory_web_fetcher":
            self._factory_web_fetcher(bt)
        elif post_init == "factory_subscription_bridge":
            self._factory_subscription_bridge(bt)

    # ── post_init 实现 ──

    def _hilbert_post_init(self, bt, H) -> None:
        """Hilbert 概念注册 + 哈密顿耦合（与 bootstrap.py L367-L386 一致）。"""
        concepts = _DEFAULT_CONCEPTS
        coupling_base = 0.05
        coupling_noise = 0.03

        hilbert_cfg = getattr(bt, '_load_hilbert_concepts_from_config', None)
        if hilbert_cfg:
            cfg = hilbert_cfg()
            cfg_concepts = cfg.get("hilbert_concepts", {})
            if cfg_concepts:
                concepts = cfg_concepts
            ham_cfg = cfg.get("hamiltonian", {})
            coupling_base = ham_cfg.get("coupling_base", 0.05)
            coupling_noise = ham_cfg.get("coupling_noise", 0.03)

        try:
            import numpy as np
        except Exception:
            return

        for name, weight in concepts.items():
            H.register_concept(name, prior_weight=weight)

        for i in range(len(concepts)):
            for j in range(i + 1, len(concepts)):
                c = coupling_base + coupling_noise * np.random.random()
                if hasattr(H, '_hamiltonian'):
                    H._hamiltonian[i, j] = c
                    H._hamiltonian[j, i] = c

        bt.n_concepts = len(concepts)
        print(f"  📊 初始概念注入诊断: hilbert_concepts="
              f"{list(concepts.keys())}, n_concepts={bt.n_concepts}")

    def _bind_brain_fluid_post_init(self, bt, dual_cognitive) -> None:
        """脑液编排器绑定 + 概念注册（与 bootstrap.py L612-L633 一致）。"""
        bf = getattr(bt, '_extension_modules', {}).get('brain_fluid')
        if bf is not None:
            if hasattr(bf, 'bind_upper_matrix'):
                bf.bind_upper_matrix(dual_cognitive)
            if hasattr(bf, 'bind_lower_matrix'):
                bf.bind_lower_matrix(dual_cognitive)

        concept_names = _DEFAULT_BRAIN_FLUID_CONCEPTS
        hilbert_cfg = getattr(bt, '_load_hilbert_concepts_from_config', None)
        if hilbert_cfg:
            cfg = hilbert_cfg()
            cfg_concepts = cfg.get("brain_fluid_concepts", [])
            if cfg_concepts:
                concept_names = cfg_concepts

        for i, name in enumerate(concept_names):
            if bf is not None and hasattr(bf, 'register_concept'):
                try:
                    bf.register_concept(i % 64, name)
                except Exception as e:
                    _logger.debug("_bind_brain_fluid_post_init 操作失败: %s", e)

        print(f"  ✅ ConsciousCognitiveMatrix (双需求认知矩阵) — 64×128×64×240")

    def _seed_dual_memory_post_init(self, bt,
                                     extra_classes: Dict[str, Any]) -> None:
        """给 DualHilbertMemory 填充语义种子（与 bootstrap.py L400-L402 一致）。"""
        dual = extra_classes.get("dual_memory")
        H = getattr(bt, 'H', None)
        if dual is not None and H is not None and hasattr(H, '_basis'):
            seed_map = {name: 0.5 for name in list(H._basis.keys())[:30]}
            dual.write_semantic(seed_map)

        wm = getattr(bt, 'working_memory', None)
        gaba = getattr(bt, 'gaba', None)
        if wm:
            print(f"  ✅ WorkingMemoryBuffer({wm.capacity}槽)")
        if gaba:
            print(f"  ✅ GABAInhibitoryNetwork(target_sparsity={gaba.target_sparsity})")
        if dual:
            print(f"  ✅ DualHilbertMemory(语义/情景分离, "
                  f"max_episodes={dual.episodic_log.maxlen})")

    def _load_generations_post_init(self, bt, stack) -> None:
        """从 WeightRegistry 加载已存在的世代权重到堆栈。"""
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            
            registry = WeightRegistry()
            # [P967] 多 model_key 消费：self_assembling_model（原推理链）+ orchestrator_unified（P874 训练世代）。
            # 各自世代链独立消费，走同一 list/load/push 路径；不破坏原 self_assembling_model 行为。
            model_keys = ["self_assembling_model", "orchestrator_unified"]
            total_loaded = 0
            for model_key in model_keys:
                if not registry.is_generational_enabled(model_key):
                    continue

                # 加载已注册的世代权重
                gens = registry.list_generations(model_key)
                if not gens:
                    continue

                for gen_info in gens[-5:]:  # 最多加载最近5代
                    gen_num = gen_info.get("generation", 0)
                    phase = gen_info.get("phase", "unknown")
                    loss = gen_info.get("loss", 0.0)
                    alpha = gen_info.get("alpha", 1.0)

                    gen_path = registry.get_generation_path(model_key, gen_num)
                    if gen_path and os.path.exists(gen_path):
                        try:
                            weights = registry.load_model_weights(model_key, override_path=gen_path)
                            if weights:
                                stack.push(
                                    weights=weights,
                                    phase=phase,
                                    loss=loss,
                                    alpha=alpha,
                                )
                                total_loaded += 1
                        except Exception as e:
                            _logger.warning("加载世代权重[%s] g%d 失败: %s", model_key, gen_num, e)

            print(f"  ✅ CognitiveWeightStack 加载 {total_loaded} 个历史世代权重")
            
        except Exception as e:
            _logger.warning("世代权重加载失败: %s", e)
            print(f"  ⚠ CognitiveWeightStack 初始化完成（加载失败）")

    def _bind_sensor_stack_post_init(self, bt, trainer) -> None:
        """自监督训练器绑定：传感器池 + 认知权重堆栈 + 采集编排器。"""
        try:
            bound_items = []

            sensor_acq = getattr(bt, '_sensor_acquisition', None)
            if sensor_acq is not None:
                if hasattr(trainer, '_orch'):
                    trainer._orch = sensor_acq
                    bound_items.append("sensor_acquisition")

            cogs = getattr(bt, '_cognitive_stack', None)
            if cogs is not None:
                if not hasattr(trainer, '_cognitive_stack'):
                    trainer._cognitive_stack = cogs
                bound_items.append("cognitive_stack")

            gen_loss = getattr(bt, '_generational_loss', None)
            if gen_loss is not None:
                if not hasattr(trainer, '_generational_loss'):
                    trainer._generational_loss = gen_loss
                bound_items.append("generational_loss")

            if bound_items:
                print(f"  ✅ SensorySelfSupervisedComponent 绑定: {', '.join(bound_items)}")
            else:
                print(f"  ✅ SensorySelfSupervisedComponent 初始化完成（无外部绑定）")

            # [P348-P2B] 功能注册：交由 WholeBrainTrainingEngine 统一调度
            # （红线 #8：组件只实现 TrainableComponent 接口，不自带 optimizer）
            self._register_trainable_component(trainer)

        except Exception as e:
            _logger.warning("自监督训练器绑定失败: %s", e)
            print(f"  ⚠ SensorySelfSupervisedComponent 初始化完成（绑定失败）")

    def _register_trainable_component(self, trainer) -> None:
        """[P348-P2B] 把训练器注册进 ComponentRegistry。

        WholeBrainTrainingEngine 初始化时经
        WholeBrainComponentMixin._register_trainable_components() 读取该单例，
        从而纳入统一 optimizer 调度（组件自身不持有优化器）。
        """
        try:
            from common.L3_0_base.base.trainer.trainable_component import (
                ComponentRegistry, is_trainable_component,
            )
        except Exception as e:
            _logger.warning("ComponentRegistry 导入失败，跳过功能注册: %s", e)
            return

        if trainer is None or not is_trainable_component(trainer):
            print("  ⚠ 训练器不满足 TrainableComponent 协议，跳过功能注册")
            return

        ComponentRegistry.get_instance().register(trainer)
        print(f"  ✅ 已注册进 ComponentRegistry（供训练引擎调度）: "
              f"{trainer.get_component_name()}")

    # ── P0 迁移 factory 方法（运行时依赖组件） ──

    def _factory_consciousness_bridge(self, bt) -> None:
        """B4: TrainableConsciousnessBridge — 需要 specs['d_model'] 和 self.H"""
        try:
            from common.L4_0_engines.cognitive.integrations.bridges.trainable.consciousness import (
                TrainableConsciousnessBridge,
            )
            specs = bt.model.architecture_spec
            bridge = TrainableConsciousnessBridge(
                d_model=specs['d_model'], hilbert_dim=bt.H.dim
            )
            bridge.set_hilbert(bt.H)
            bt.bridge = bridge
            print(f"  ✅ TrainableConsciousnessBridge(d_model={specs['d_model']})")
        except Exception as e:
            bt.bridge = None
            print(f"  ⚠ 意识桥接: {e}")

    def _factory_vision_model(self, bt) -> None:
        """B5: GenerativeVisionEncoder — 需要 self.H.dim"""
        try:
            from common.L4_1_models.vision.generative.vision.encoder import (
                GenerativeVisionEncoder,
            )
            vision = GenerativeVisionEncoder(latent_dim=bt.H.dim, image_size=64)
            vision.train()
            bt.vision_model = vision
            vis_params = sum(p.numel() for p in vision.parameters())
            print(f"  ✅ GenerativeVisionEncoder(latent={bt.H.dim}) → Hilbert 完全对齐")
            print(f"  参数: {vis_params:,} (自监督：可从图像自学习视觉概念)")
        except Exception as e:
            bt.vision_model = None
            print(f"  ⚠ 生成式视觉: {e}")

    def _factory_vision_generative_model(self, bt) -> None:
        """B5b: VisionGenerativeModel — 4个Mixin组合的完整视觉生成模型

        包含：VisionGenerationMixin + VisionTrainableMixin +
              VideoGenerationMixin + VideoAdvancedMixin
        功能：图像生成、视频生成、蒸馏加速、超分辨率、音视频联合、端到端训练
        """
        try:
            import torch
            from common.L4_1_models.vision.generative.vision_generative_model import (
                VisionGenerativeModel,
            )

            # 设备检测
            device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"

            # 创建模型（配置可从bt.config读取）
            model_config = getattr(bt, "config", {}).get("vision_generative", {})
            model = VisionGenerativeModel(
                state_dim=model_config.get("state_dim", 256),
                vision_latent_dim=model_config.get("vision_latent_dim", 64),
                image_size=model_config.get("image_size", 64),
                latent_channels=model_config.get("latent_channels", 16),
                latent_spatial_size=model_config.get("latent_spatial_size", 8),
                flow_steps=model_config.get("flow_steps", 10),
                distill_steps=model_config.get("distill_steps", 4),
                target_resolution=model_config.get("target_resolution", 128),
            )

            # 移动到设备
            for attr_name in dir(model):
                attr = getattr(model, attr_name)
                if isinstance(attr, torch.nn.Module):
                    setattr(model, attr_name, attr.to(device))
                    attr.train()  # 设置子模块为训练模式
            bt.vision_generative_model = model
            bt._vision_device = device

            # [P348-P0①] 注册进 ComponentRegistry，使世界模型网关可按注册名
            # 解析到本解码器（imagine → predicted_image）；幂等，失败不阻断。
            try:
                model.register_as_trainable_component()
            except Exception as reg_err:  # noqa: BLE001 — L8
                _logger.debug("[VisionGenerativeModel] 组件注册降级: %s", reg_err)

            total_params = sum(p.numel() for p in model.get_trainable_params())
            print(f"  ✅ VisionGenerativeModel → 4Mixin组合, 设备={device}")
            print(f"  参数: {total_params:,} (图像+视频+蒸馏+超分+音视频)")
            print(f"  管线: Image→VAE_Enc→FlowMatch→3D_Temporal→VAE_Dec→Video")
        except Exception as e:
            bt.vision_generative_model = None
            print(f"  ⚠ VisionGenerativeModel: {e}")
            _logger.warning("[VisionGenerativeModel] 初始化失败: %s", e)

    def _factory_topology_executor(self, bt) -> None:
        """B1: DynamicTopologyExecutor — 需要 config_path"""
        try:
            from common.L4_0_engines.infra.topology.dynamic.topology.executor import (
                DynamicTopologyExecutor,
            )
            config_path = _resolve_train_topology_path()
            bt._topology_executor = DynamicTopologyExecutor(config_path=config_path)
            stats = bt._topology_executor.get_stats()
            _logger.info(
                "[TopologyExecutor] 初始化成功: %d 节点, %d 执行组",
                stats.get("total_nodes", 0),
                stats.get("total_groups", 0),
            )
        except FileNotFoundError:
            _logger.warning("[TopologyExecutor] 配置文件不存在, 使用硬编码逻辑")
            bt._use_topology_executor = False
        except Exception as e:
            _logger.warning("[TopologyExecutor] 初始化失败: %s, 使用硬编码逻辑", e)
            bt._use_topology_executor = False
            bt._topology_executor = None

    def _factory_subscription_bridge(self, bt) -> None:
        """[P493] 感知订阅管道装配——纳入装配排列（Kahn 拓扑）在感知前初始化。

        解决 bootstrap_subscriptions 之前在 start.py 主流程后期调用、
        晚于感知模块（camera_eye）启动导致的时序冲突（感知降级直接订阅）。
        幂等：bridge 内部 _bridge_initialized 守卫，重复调用返回 already initialized。
        """
        try:
            from common.L5_2_services.perception.subscription.bridge import bootstrap_subscriptions
            report = bootstrap_subscriptions()
            _logger.info("[P493] 订阅管道装配(拓扑排列): %s",
                         report if report.get("initialized") else report)
        except Exception as e:
            _logger.warning("[P493] 订阅管道装配(拓扑排列)失败: %s", e)

    def _factory_config_integrator(self, bt) -> None:
        """B8: ConfigIntegrator — 无构造参数，调用 report()"""
        try:
            from common.L1_0_definitions.config.integrator import ConfigIntegrator
            ci = ConfigIntegrator()
            r = ci.report()
            bt.config_integrator = ci
            print(f"  ✅ ConfigIntegrator: {r.get('summary', 'ok')}")
        except Exception as e:
            bt.config_integrator = None
            print(f"  ⚠ 配置集成器: {e}")

    def _factory_deep_transformer(self, bt) -> None:
        """B11: DeepTransformerStack — 赋值到 _extension_modules 字典

        v2.0 改造: 使用配置驱动工厂消除硬编码变体接线
        """
        try:
            # 从 YAML 配置读取层数，支持精简模式 + 动态深度
            dts_cfg = getattr(bt, '_yaml_config', {}).get('deep_transformer', {})
            num_layers = dts_cfg.get('num_layers', 6)
            d_model = dts_cfg.get('d_model', 256)
            num_heads = dts_cfg.get('num_heads', 4)
            # 配置驱动: 通过工厂创建变体实例，零代码修改即可切换变体
            from common.L4_1_models.transformer import create_transformer
            dts = create_transformer(
                "deep_transformer_stack",
                d_model=d_model,
                num_layers=num_layers,
                num_heads=num_heads,
            )
            # 将动态深度配置附加到对象上，供 train_step 使用
            dts._dynamic_depth_cfg = dts_cfg.get('dynamic_depth', {})
            bt._extension_modules['deep_transformer'] = dts
            params = sum(p.numel() for p in dts.parameters()) if hasattr(dts, 'parameters') else 0
            print(f"  ✅ DeepTransformerStack ({params:,} 参数, {num_layers}层, d_model={d_model})")
        except Exception as e:
            print(f"  ⚠ DeepTransformerStack: {e}")

    def _factory_godel_agent(self, bt) -> None:
        """B12: GodelAgent — 需要 orchestrator_ref"""
        try:
            # P0-7 fix: 使用 importlib 延迟导入，避免 L2→L4 金字塔违例
            godel_mod = importlib.import_module("common.L4_0_engines.research.godel")
            bt.godel = godel_mod.GodelAgent(orchestrator_ref=bt)
            print("  ✅ GodelAgent 已接入 (self_inspect + self_update + recursive_improve)")
        except Exception as e:
            bt.godel = None
            print(f"  ⚠ Godel: {e}")

    def _factory_self_state_fingerprinter(self, bt) -> None:
        """B13: SelfStateFingerprinter — 自指状态指纹器（塔珀公式映射）"""
        try:
            from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
            bt._extension_modules['self_state_fingerprinter'] = SelfStateFingerprinter(algorithm="xxhash")
            print("  ✅ SelfStateFingerprinter 已接入 (塔珀公式映射：高维自我状态→64bit紧凑指纹)")
        except Exception as e:
            print(f"  ⚠ SelfStateFingerprinter: {e}")

    def _factory_completeness_boundary(self, bt) -> None:
        """B16: CompletenessBoundary — 决策完备性边界检测器（塔珀公式不可达真理）"""
        try:
            from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
            bt._extension_modules['completeness_boundary'] = CompletenessBoundary(max_depth=17)
            print("  ✅ CompletenessBoundary 已接入 (检测指纹环/深度爆炸/熵停滞)")
        except Exception as e:
            print(f"  ⚠ CompletenessBoundary: {e}")

    def _factory_env_curiosity_learner(self, bt) -> None:
        """B17: EnvironmentalCuriosityLearner — 环境好奇心学习引擎（双轨: KG+联网）"""
        try:
            from common.L4_0_engines.cognitive.curiosity.environment_learner import (
                EnvironmentalCuriosityLearner,
            )
            learner = EnvironmentalCuriosityLearner(
                min_novelty=0.3,
                query_cooldown=30.0,
                max_learned_concepts=100,
                kg_update_enabled=True,
            )
            env_sensor = getattr(bt, 'env_sensor', None)
            hilbert = getattr(bt, 'H', None)
            curiosity_engine = getattr(bt, 'curiosity', None)
            concept_projector = getattr(bt, 'concept_projector', None)
            web_fetcher = bt._extension_modules.get('web_fetcher')
            knowledge_graph = bt._extension_modules.get('knowledge_graph')
            # [P877] 训练侧神经概念图（与存储型 knowledge_graph 并存，独立注入）
            concept_graph = bt._extension_modules.get('concept_graph')
            learner.set_dependencies(
                environment_sensor=env_sensor,
                hilbert_space=hilbert,
                concept_projector=concept_projector,
                web_fetcher=web_fetcher,
                curiosity_engine=curiosity_engine,
                knowledge_graph=knowledge_graph,
                concept_graph=concept_graph,
            )
            bt._extension_modules['env_curiosity_learner'] = learner
            dep_status = learner.report()['dependencies']
            deps_ready = sum(1 for v in dep_status.values() if v)
            print(f"  ✅ EnvironmentalCuriosityLearner 已接入 ({deps_ready}/{len(dep_status)} 依赖就绪, 双轨KG+联网+P877概念图)")
        except Exception as e:
            print(f"  ⚠ EnvironmentalCuriosityLearner: {e}")

    def _factory_web_fetcher(self, bt) -> None:
        """联网取数通道装配 — 模型经系统访问互联网取数 (RealWebFetcher, Bing 零依赖)。

        依赖方 env_curiosity_learner / trainer_web_mixin / motor_cortex / kg on_demand
        均从 _extension_modules['web_fetcher'] 读取；此前无人装配该键 → 全部拿到 None
        → 联网取数静默断开（"模型经系统进入互联网查看数据的通道"缺失根因）。
        """
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            fetcher = RealWebFetcher()
            bt._extension_modules['web_fetcher'] = fetcher
            print(f"  ✅ 联网取数通道已装配: web_fetcher (Bing 零依赖, max_results={fetcher.max_results}, timeout={fetcher.timeout})")
        except Exception as e:
            print(f"  ⚠ 联网取数通道装配失败: {e}")

    def _factory_self_assembling_model(self, bt) -> None:
        """B20: SelfAssemblingModel — 自组装模型（硬件+任务驱动动态装配）。

        采用轻量初始化：不触发完整硬件检测和模型装配，
        只创建一个可调用的壳实例，respond_from_cognitive_state 时按需加载。
        """
        try:
            from common.L4_0_engines.modeling.self.assembling.model import SelfAssemblingModel
            # [P1033] 模型规格配置化：显式读取 configs/model/self_assembling.yaml 的 model_spec。
            # 原裸构造（无 spec）→ 全靠硬件档位推断；而 TIANDAO_SKIP_HW_DETECT=1（P403 防 XPU 崩溃）
            # 使它拿默认 HardwareProfile → 走 hw_d_model=128 / 1 层最低档（约 2.4M 参数，
            # 语言 loss 长期 1.49~5.99 波动、输出乱码）。显式 spec 可绕过档位推断，
            # 且不动 P403 的 SKIP_HW_DETECT（那是防"模型自检硬件后搬到 XPU 崩溃"，与此无关）。
            # 规格读失败 → 保持原行为（L8 降级）。
            _spec = None
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _spec = (load_yaml_config("self_assembling", required=False)
                         or {}).get("model_spec") or None
            except Exception as _spec_err:  # noqa: BLE001 — L8
                print(f"  ⚠ SelfAssemblingModel 规格读取失败（回退硬件档位）: {_spec_err}")
                _spec = None
            model = SelfAssemblingModel(model_spec=_spec)
            bt._extension_modules['self_assembling_model'] = model
            param_count = sum(p.numel() for p in model.parameters()) if hasattr(model, 'parameters') else 0
            print(f"  ✅ SelfAssemblingModel 已接入 (自组装模型, {param_count} 参数, "
                  f"spec={'显式配置' if _spec else '硬件档位'})")
        except Exception as e:
            print(f"  ⚠ SelfAssemblingModel: {e}")

    # ── 辅助查询 ──

    def list_bootstrap_rules(self) -> List[str]:
        from .group_loader import get_wiring_group_loader
        loader = get_wiring_group_loader()
        return [
            r.id for r in loader.list_wiring_rules().values()
            if r.source == "bootstrap_initiator"
        ]

    def _get_component_config(self, rule) -> Optional[Dict[str, Any]]:
        """从 wiring_rules.yaml 读取规则的 component 配置。"""
        import yaml

        config_dir = os.path.dirname(self._get_wiring_config_path())
        rules_path = os.path.join(config_dir, "wiring_rules.yaml")
        if not os.path.exists(rules_path):
            return None

        with open(rules_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or []

        # wiring_rules.yaml 是顶层列表
        if isinstance(cfg, list):
            for rule_cfg in cfg:
                if rule_cfg.get("id") == rule.id:
                    return rule_cfg.get("component")
        elif isinstance(cfg, dict):
            for rule_cfg in cfg.get("wiring_rules", []):
                if rule_cfg.get("id") == rule.id:
                    return rule_cfg.get("component")
        return None

    def _get_wiring_config_path(self) -> str:
        """获取 wiring_groups.yaml 路径"""
        from .group_loader import get_wiring_group_loader
        loader = get_wiring_group_loader()
        return loader._path


# ── 辅助函数 ──

def _safe_import(import_path: str, class_name: str):
    """安全的动态导入，失败时抛出含上下文的清楚异常。"""
    try:
        return importlib.import_module(import_path)
    except ImportError as e:
        raise ImportError(
            f"无法导入 {class_name} 从 {import_path}: {e}"
        ) from e


def _set_on_bootstrap(bt, target_attr: str, target_key, instance: Any) -> None:
    """按规则将实例设置到 bootstrap orchestrator 上。

    target_attr schema:
      - "_extension_modules" → bt._extension_modules[target_key] = instance
      - "H" / "dual_cognitive" / "working_memory" → bt.xxx = instance
    """
    if target_key is None or target_key == "~":
        setattr(bt, target_attr, instance)
    elif target_attr == "_extension_modules":
        if not hasattr(bt, '_extension_modules'):
            bt._extension_modules = {}
        bt._extension_modules[target_key] = instance
    else:
        setattr(bt, target_attr, instance)


def _register_post_init_to_extension(bt, rule, target_key, target_attr) -> None:
    """统一注册: skip_init 工厂模块 → _extension_modules

    系统归系统，模型的归模型：
    - 系统侧（BootstrapWiringAdapter）管理组件生命周期
    - 模型侧（_extension_modules）是统一注册表，所有训练组件必须在此注册
    - 此函数作为桥梁，确保 skip_init 工厂模块在 post_init 后同步到模型侧

    Args:
        bt: bootstrap orchestrator 实例
        rule: wiring rule 对象（含 id, target 字段）
        target_key: 规则中的 target_key（_extension_modules 的键名）
        target_attr: 规则中的 target_attr（设置的属性名）
    """
    if not hasattr(bt, '_extension_modules'):
        bt._extension_modules = {}

    ext = bt._extension_modules

    # 情况1: 工厂方法已直接注册到 _extension_modules（如 deep_transformer, self_state_fingerprinter）
    if target_attr == "_extension_modules" and target_key:
        if target_key in ext and ext[target_key] is not None:
            _logger.debug("skip_init [%s] 已在 _extension_modules['%s']，跳过", rule.id, target_key)
            return
        # target_key 在 ext 中但为 None → 工厂失败，不处理
        return

    # 情况2: target_key 为 null → 工厂方法将组件设置为 bt.{target_attr}
    if target_key is None and target_attr:
        # 私有属性（_开头）→ 系统侧组件（如 _topology_executor），不注册到模型侧
        if target_attr.startswith('_'):
            _logger.debug("skip_init [%s] bt.%s 是系统侧私有组件，跳过模型侧注册", rule.id, target_attr)
            return
        instance = getattr(bt, target_attr, None)
        if instance is None:
            _logger.debug("skip_init [%s] bt.%s 为 None，工厂可能失败", rule.id, target_attr)
            return
        if target_attr in ext:
            # 已存在，不覆盖
            _logger.debug("skip_init [%s] _extension_modules['%s'] 已存在", rule.id, target_attr)
            return
        ext[target_attr] = instance
        _logger.debug("skip_init unified register: bt.%s → _extension_modules['%s']", target_attr, target_attr)

    # 情况3: 其他未知情况 → 静默跳过


def _sync_direct_attrs_to_extension(bt) -> int:
    """显式同步: 将 bootstrap 直接属性中的 nn.Module 组件同步到 _extension_modules

    用于非 skip_init 但通过 _set_on_bootstrap 设置为直接属性（非 _extension_modules）的组件。
    例如: H, dual_cognitive, working_memory, gaba 等。

    与旧版粗粒度"属性同步"的区别:
    - 只同步 nn.Module 实例（精确匹配）
    - 排除以 _ 开头的系统侧私有属性
    - 排除已在 _extension_modules 中的组件

    Returns:
        同步的组件数量
    """
    if not hasattr(bt, '_extension_modules'):
        bt._extension_modules = {}

    ext = bt._extension_modules
    registered = 0

    for attr_name, attr_val in list(vars(bt).items()):
        # 跳过私有属性、None、已在 ext 中的
        if attr_name.startswith('_') or attr_val is None or attr_name in ext:
            continue
        # 只同步 nn.Module 实例（精确匹配，排除 callable 和非模型对象）
        if not isinstance(attr_val, __import__('torch').nn.Module):
            continue
        ext[attr_name] = attr_val
        _logger.debug("direct attr sync: bt.%s (nn.Module) → _extension_modules['%s']", attr_name, attr_name)
        registered += 1

    return registered


__all__ = ["BootstrapWiringAdapter"]

