# -*- coding: utf-8 -*-
"""
WholeBrainTrainingEngine 组件注册 Mixin — P168 代码长度治理提取

从 training_engine.py 提取：
  - _register_trainable_components / register_component / get_trainable_components
  - train_component_step / _compute_topo_order
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

_logger = logging.getLogger("WholeBrainTrainingEngine")

# [P741] 配置补注册目标集：causal_reasoning_network（P726 已验）+ 4 个生成侧就绪组件。
# 生成侧组件离线探针（tmp/p741_gen_backfill_probe.py）验证：均经 config_section 实例化成功、
# train_step 返回 loss 有 grad_fn、backward 梯度真实回传（4/4 OK）。
# world_model(WorldModelBase) 不纳入：基类，且 81 组已有 jepa_world_model /
# jepa_hierarchical_world_model / multi_hypothesis_world_model 三个世界模型变体，冗余。
# [P782] 柱3 latent_prior 追加：P778 翻 trainable_components.yaml enabled:true 后生产
# 第二波 warning（10:49:42）仍报"未在训练装配表中"——根因=auto_generated_components.yaml
# 顶层键为 components: 而 CognitiveComponentRegistry._load_from_module_registry 读 modules:
# （整个 auto_generated 文件被跳过），latent_prior 未进 CognitiveComponentRegistry →
# auto_register_all_trainable 不实例化 → ComponentRegistry 无其实例 → P726 backfill
# 目标集又不含它 → 三进路全断。本线将 latent_prior 补入目标集，复用同一条 backfill
# （import + 实例化 + config_section=p763 参数注入 + register_component）。
# [P790] whole_brain_ae 追加：P789 recon_system 未生产根因——whole_brain_ae 配置
# enabled=true(trainable_components.yaml:204,config_section=whole_brain_ae,brain_region=
# integration)，且 P783 已加 enc_s/dec_s 第4模态，但运行时两次"未在训练装配表中，
# 共享声明休眠"(14:49/14:59)。实查与 latent_prior 同根因：whole_brain_ae 在
# auto_generated_components.yaml:7688 有声明，仍被 components:/modules: 键不匹配整文件
# 跳过 → 不在 CognitiveComponentRegistry → ComponentRegistry 无实例 → backfill 目标集
# 又不含它 → 三进路全断。补入目标集，复用同一条 backfill（config_section=whole_brain_ae
# 参数注入，WholeBrainAE 已继承 BaseTrainableComponent、train_step 返回 TrainStepResult、
# __init__ 有 **_ignored 吸收多余 kwargs——P790 探针实证）。
_P741_BACKFILL_TARGETS = {
    "causal_reasoning_network",
    "imagination_drawing",
    "differentiable_brush_renderer",
    "pet_avatar_brush",
    "generative_vision_encoder",
    "latent_prior",  # [P782] 柱3 潜在生成先验——P778 yaml 翻门后生产仍跳过的根因补注册
    "whole_brain_ae",  # [P790] 柱1 全脑自编码器——P789 recon_system 未生产根因补注册
    "temporal_sub_network",  # [P768] 柱2 时间子网络——auto_register 截断/过滤后 TSN 未进 ComponentRegistry，补注册兜底
    "unified_latent_projector",  # [P911/P0] 统一表征投影器(256 规范空间)——yaml 已 enabled 但未进实例表，补注册使其脱离"共享声明休眠"
}


class WholeBrainComponentMixin:
    """全脑训练引擎组件 Mixin：组件注册 + 单步训练 + 拓扑排序"""

    def _register_trainable_components(self):
        """[P145] 注册所有TrainableComponent组件

        扫描orchestrator上的所有模块，发现实现了TrainableComponent协议的组件，
        注册到统一训练调度器。禁止组件自带独立Trainer。
        """
        try:
            from common.L3_0_base.base.trainer.trainable_component import (
                is_trainable_component, ComponentRegistry,
            )

            # [P714] 配置化 enabled 过滤：trainable_components.yaml 声明 enabled:false
            # 的组件（如 [P217] multimodal_perception 推理通路裁退）不得进入训练循环。
            # 此前 registry 全量注册绕过 enabled 过滤 → 裁退组件仍被装载并 train_step。
            _disabled_ids = set()
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _tcfg = load_yaml_config("trainable_components") or {}
                for _c in _tcfg.get("trainable_components", []):
                    if not _c.get("enabled", True):
                        _disabled_ids.add(_c.get("id"))
            except Exception as _de:
                _logger.debug("[P714] enabled 过滤配置读取失败(降级不拦截): %s", _de)

            # [P722] 统一装配时序同步（P721 第二根因修复）：
            # 多装配实例竞争（bootstrap_core L710 先建引擎 vs system_orchestrator L119 [P148]）——
            # 引擎装配时 registry 可能未填充 → engine._trainable_components 仅 orchestrator 属性
            # 扫描的 3 个（R6/R8/R12 实测 3 组）。registry 低于阈值（<30，预期 78）时先强制
            # [P148] 全量注册（幂等：ComponentRegistry.register 已注册跳过；内部自动 load_from_yaml）。
            # 无论训练引擎单例归属哪个装配实例，装配时 registry 必先全量 → 消除时序竞争。
            try:
                from common.L4_0_engines.training.auto_trainable_adapter import auto_register_all_trainable
                _reg_before = ComponentRegistry.get_instance().get_all()
                if len(_reg_before) < 30:
                    _logger.info(
                        "[P722] 装配时序同步: registry 仅 %d 组件(<30)，触发 [P148] 全量注册",
                        len(_reg_before))
                    auto_register_all_trainable(max_instances=300)
            except Exception as _ae:
                _logger.warning("[P722] 装配时序同步失败(降级): %s", _ae)

            # 从全局注册表获取
            registry = ComponentRegistry.get_instance()
            for name, comp in registry.get_all().items():
                if name in _disabled_ids:
                    _logger.info("[P714] 组件 %s 配置 enabled:false，跳过训练注册", name)
                    continue
                self._trainable_components[name] = comp

            # [P726] 装配兜底：配置声明组件补注册（防"注册目标/名称不一致漏装"）
            # 实证根因（P726 §十一-§十二）：causal_reasoning_network 生产只注册进
            # CentralRegistry（类表）未进装配用 ComponentRegistry（实例表），且
            # get_component_name 与配置 id 不一致 → P366 80 优化器组无它。
            # [P741] 生成侧缺口核实：同根因波及 4 个生成侧组件（imagination_drawing /
            # differentiable_brush_renderer / pet_avatar_brush / generative_vision_encoder）——
            # 均 enabled:true、BaseTrainableComponent 接口齐备、离线探针验证 loss 有 grad_fn
            # 且梯度真实回传（4/4 OK），但只注册进 CentralRegistry 类表未进实例表 → 81 组缺位。
            # 现按 P726 §12.2 参数化机制扩展目标集（causal + 4 生成组件）；其余 24 个 enabled
            # 声明残留组件（感知/情感/记忆/lr 线域等）仍移交装配线（P722）裁决，不在本范围。
            self._backfill_trainable_components(
                _disabled_ids, _P741_BACKFILL_TARGETS)

            # 扫描orchestrator上的模块
            # [N6] 属性名对齐：WholeBrainTrainingEngine.__init__ 存的是 self._orchestrator
            #   （training_engine.py:287），原误写 self.orchestrator（无下划线）→ AttributeError
            #   炸穿外层 except，导致 line 130 注册汇总日志丢失、orchestrator 属性扫描兜底整段跳过。
            #   同类 self_supervised_mixin.py:82 已用 getattr(self,'_orchestrator',None) 正确访问。
            if self._orchestrator:
                for attr_name in dir(self._orchestrator):
                    if attr_name.startswith('_'):
                        continue
                    try:
                        obj = getattr(self._orchestrator, attr_name)
                        if is_trainable_component(obj):
                            name = obj.get_component_name()
                            if name not in self._trainable_components:
                                self._trainable_components[name] = obj
                    except Exception as e:
                        _logger.warning("_register_trainable_components 执行失败: %s", e)

            if self._trainable_components:
                _logger.info(
                    "[P145] 注册TrainableComponent: %d 个组件 (%s)",
                    len(self._trainable_components),
                    ", ".join(self._trainable_components.keys()),
                )
        except Exception as e:
            _logger.debug("[P145] TrainableComponent注册失败(降级): %s", e)

        # [共享参数] 先建后连：全部组件入表后统一接线（独立 try——接线失败
        # logger.exception 全 traceback 显式暴露，不被上方 except 静默吞掉，L6）
        try:
            self._apply_shared_links()
        except Exception as e:
            _logger.warning("_register_trainable_components 执行失败: %s", e)
            _logger.exception("[共享参数] _apply_shared_links 接线失败（显式暴露，不静默）")

        # [P748-3] 逐叶子 fp16 cast：默认关（precision.enabled=false 零生效），
        # 独立 try——治理失败 logger.exception 显式暴露，不被上方 except 静默吞掉，L6。
        try:
            self._apply_precision_governance()
        except Exception as e:
            _logger.warning("_register_trainable_components 执行失败: %s", e)
            _logger.exception("[P748-3] _apply_precision_governance 治理失败（显式暴露，不静默）")

    def _backfill_trainable_components(self, _disabled_ids, _target_ids=None):
        """[P726] 配置声明组件补注册（装配兜底，配置驱动落实）

        从 trainable_components.yaml 读取 enabled:true 的组件声明，对未进入
        self._trainable_components 的 id 做单组件加载补注册（import + 实例化 +
        register_component）。已存在/enabled:false/缺 file+class 均跳过。
        幂等：register_component dict 覆盖前先查在，重复调用不重复实例化。

        范围裁决（用户拍板，P726 §十二）：_target_ids 非 None 时**只补指定 id**
        （当前 = causal_reasoning_network，生产装配 80→81 最小变化）；
        trainable_components.yaml 其余 28 个 enabled 声明残留组件（长期未进训练图）
        移交装配治理线（P722）裁决，不在此范围。裁决后可传 None 全量落实。

        根因（P726 §十一-§十二）：causal_reasoning_network 生产注册进
        CentralRegistry（类注册表）而未进装配用的 ComponentRegistry（实例表），
        且 get_component_name() 与配置 id 不一致 → 装配遍历无其实例 → P366
        80 优化器组无它。补注册使配置声明落实，不因注册目标/名称不一致漏出训练图。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _tcfg2 = load_yaml_config("trainable_components") or {}
            _filled = 0
            for _c in _tcfg2.get("trainable_components", []):
                _cid = _c.get("id")
                if not _cid or not _c.get("enabled", True):
                    continue
                if _target_ids is not None and _cid not in _target_ids:
                    continue  # 范围裁决：只补指定目标
                if _cid in _disabled_ids or _cid in self._trainable_components:
                    continue
                _fp, _cn = _c.get("file"), _c.get("class")
                if not _fp or not _cn:
                    continue
                try:
                    import importlib
                    _pp = _fp.replace('\\', '.').replace('/', '.')
                    if _pp.startswith('src.'):
                        _pp = _pp[4:]
                    if _pp.endswith('.py'):
                        _pp = _pp[:-3]
                    _mod = importlib.import_module(_pp)
                    _comp_class = getattr(_mod, _cn)
                    # config_section 存在时从 unified_training 读初始化参数，否则用类默认值
                    _init_kwargs = {}
                    if _c.get("config_section"):
                        try:
                            _ucfg = load_yaml_config("unified_training") or {}
                            _sec = _ucfg.get(_c["config_section"])
                            if isinstance(_sec, dict):
                                _init_kwargs = dict(_sec)
                        except Exception as e:
                            _logger.warning("_backfill_trainable_components 执行失败: %s", e)
                    _inst = _comp_class(**_init_kwargs)
                    if hasattr(_inst, 'train_step'):
                        self.register_component(_inst, _cid)
                        _filled += 1
                        _logger.info(
                            "[P726] 配置补注册: %s (%s) —— 声明组件已进训练装配",
                            _cid, _cn)
                    else:
                        _logger.warning("[P726] 补注册组件 %s 无 train_step，跳过", _cid)
                except Exception as _ce:
                    _logger.warning("[P726] 补注册组件 %s 失败: %s", _cid, str(_ce)[:100])
            if _filled:
                _logger.info("[P726] 配置补注册完成: %d 个组件", _filled)
        except Exception as _be:
            _logger.debug("[P726] 配置补注册失败(降级不拦截): %s", _be)

    def register_component(self, component: Any, name: Optional[str] = None) -> bool:
        """[P325] 公开接口：外部组件注册到训练引擎

        允许系统初始化时，新组件（如自监督、世界模型）动态注册进来。
        如果不传name，自动从组件的get_component_name()获取。
        """
        if not hasattr(component, 'train_step'):
            _logger.warning("组件没有 train_step 方法，无法注册")
            return False

        # 自动获取组件名
        if name is None:
            if hasattr(component, 'get_component_name'):
                name = component.get_component_name()
            else:
                name = component.__class__.__name__

        self._trainable_components[name] = component

        # [P365] 注册时自动查设备分配并迁移（用系统层传递的解析器，不自己决策）
        try:
            # 优先用系统层传递的设备解析器（决策层→执行层）
            resolver = getattr(self, '_device_resolver', None)
            if resolver is None:
                # 兜底：直接获取单例（L8 降级）
                from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
                resolver = DeviceRoleResolver.get_instance()
            # 角色路径：whole_brain.{component_name}
            role_path = f"whole_brain.{name}"
            target_dev = resolver.resolve(role_path)
            if target_dev and target_dev != "cpu":
                import torch
                target = torch.device(target_dev)
                params = list(component.parameters())
                if params and params[0].device != target:
                    component.to(target)
                    _logger.info("[P364] 组件 %s 已自动迁移到设备: %s (角色: %s)",
                               name, target_dev, role_path)
        except Exception as e:
            _logger.debug("[P364] 组件 %s 设备自动迁移跳过: %s", name, str(e)[:80])

        _logger.info("组件 %s 已注册到训练引擎", name)
        return True

    def get_trainable_components(self) -> Dict[str, Any]:
        """[P145] 获取所有已注册的可训练组件"""
        return dict(self._trainable_components)

    # [P371] 训练配置短ID → registry 实际ID 映射表
    # 解决：训练配置用短格式ID（vision_encoder），registry 用各种格式
    _TRAIN_ID_TO_REGISTRY_ID = {
        "test_self_supervised": "whole_brain_self_supervised_component",
        "vision_encoder": "vision_encoder_l425",
        "audio_encoder": "audio_encoder",
        "language_model": "four_head_language_model",
        "tactile_encoder": "touch_encoder",
        "world_model": "world_model_base",
        "generative_vision_encoder": "generative_vision_encoder",
        "vla_model": "unified_vla_model",
        "multimodal_matrix": "multimodal_cognitive_matrix",
        "amygdala_emotion": "amygdala_emotion_module",
        "cerebellum_cmac": "cerebellum_cmac_controller",
        "cerebellum_predictor": "cerebellum_predictor",
        "spiking_cnn": "spiking_cnn",
        "unified_rl": "unified_rl",
        "hilbert_consciousness": "hilbert_consciousness_space",
        "motor_cortex": "motor_cortex",
    }

    def load_trainable_components_from_config(self, config_name: str = "unified_training") -> int:
        """[P363] 从配置文件加载可训练组件（配置化注册，不硬编码）

        读取 unified_training.yaml 的 trainable_components 段，
        自动实例化并注册到训练引擎。

        配置格式：
        ```yaml
        trainable_components:
          - id: test_self_supervised
            file: src/common/.../self_supervised_component.py
            class: WholeBrainSelfSupervisedComponent
            config_section: self_supervised  # 从这个段读初始化参数
            enabled: true
        ```

        Args:
            config_name: 配置名（走 config_router）

        Returns:
            成功注册的组件数量
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            import importlib.util
            import os

            cfg = load_yaml_config(config_name)
            if cfg is None:
                _logger.warning("[P363] 配置 %s 加载失败", config_name)
                return 0

            comps_cfg = cfg.get("trainable_components", [])
            if not comps_cfg:
                _logger.info("[P363] 配置里没有 trainable_components")
                return 0

            registered = 0
            # [P372] 只有 algorithm 和 composed 类型才加入训练
            TRAINABLE_TYPES = {"algorithm", "composed", None, ""}  # None/空 = 兼容旧配置
            for comp_cfg in comps_cfg:
                if not comp_cfg.get("enabled", True):
                    continue

                # [P372] component_type 过滤
                comp_type = comp_cfg.get("component_type", "")
                if comp_type and comp_type not in TRAINABLE_TYPES:
                    _logger.info("[P372] 组件 %s 类型为 %s，不加入训练", comp_id, comp_type)
                    continue

                comp_id = comp_cfg["id"]
                # [P373修复] 每个组件重置 init_kwargs_override（防止泄漏到下一个组件）
                init_kwargs_override = {}
                file_path = comp_cfg.get("file")
                class_name = comp_cfg.get("class")
                config_section = comp_cfg.get("config_section")
                brain_region = comp_cfg.get("brain_region")  # [P371] 脑区联动

                # [P371] 如果指定了 brain_region，自动从 brain_regions 配置读取
                if brain_region and (not file_path or not class_name):
                    try:
                        from common.L3_0_base.config.config_router import load_yaml_config
                        # config_router 命名规则：configs/model/brain_regions/xxx.yaml → model_brain_regions_xxx
                        br_cfg = load_yaml_config(f"model_brain_regions_{brain_region}")
                        if br_cfg:
                            comp_info = br_cfg.get("component", {})
                            pp = comp_info.get("python_path", "")
                            # python_path（点分）→ file_path（斜杠）
                            if pp and "." in pp:
                                parts = pp.split(".")
                                # common.L4_1_models.xxx → src/common/L4_1_models/xxx.py
                                file_path = file_path or ("src/" + "/".join(parts) + ".py")
                            else:
                                file_path = file_path or pp
                            class_name = class_name or comp_info.get("class_name")
                            # [P374] 从 brain_regions 读组件特有参数（params 段）
                            br_params = br_cfg.get("params", {})
                            if br_params:
                                if not init_kwargs_override:
                                    init_kwargs_override = {}
                                init_kwargs_override.update(br_params)
                                _logger.debug("[P374] 加载组件特有参数: %s = %s", brain_region, list(br_params.keys()))
                            
                            # 从 brain_regions 读训练参数
                            br_train = br_cfg.get("training", {})
                            if br_train and not config_section:
                                if not init_kwargs_override:
                                    init_kwargs_override = {}
                                init_kwargs_override.update(br_train)
                            
                            # [P373] 从 arch_dims 加载维度配置
                            br_dims = br_cfg.get("dims", {})
                            if br_dims:
                                try:
                                    from common.L4_1_models.matrix.dim_registry import ArchitectureDims
                                    dims_reg = ArchitectureDims.get_instance()
                                    resolved_dims = {}
                                    for k, v in br_dims.items():
                                        clean_key = k[:-4] if k.endswith("_ref") else k
                                        if isinstance(v, str) and v.startswith("arch_dims."):
                                            parts = v.split(".")
                                            if len(parts) == 3:
                                                _, region, dim_key = parts
                                                val = dims_reg.get_dim(region, dim_key)
                                                resolved_dims[clean_key] = val
                                        else:
                                            resolved_dims[clean_key] = v
                                    if not init_kwargs_override:
                                        init_kwargs_override = {}
                                    init_kwargs_override.update(resolved_dims)
                                    _logger.debug("[P373] 加载维度: %s = %s", brain_region, resolved_dims)
                                except Exception as e:
                                    _logger.debug("[P373] 加载维度失败: %s", str(e)[:100])
                    except Exception as e:
                        _logger.warning("load_trainable_components_from_config 执行失败: %s", e)

                # [P371] 如果没写 file/class，从 module_registry 自动查找
                if not file_path or not class_name:
                    try:
                        from common.L3_0_base.registry.component_registry import ComponentRegistry
                        reg = ComponentRegistry.get_instance()
                        # 先尝试映射后的 registry ID，再尝试原始 ID
                        reg_id = self._TRAIN_ID_TO_REGISTRY_ID.get(comp_id, comp_id)
                        entry = reg.get(reg_id)
                        if entry is None and reg_id != comp_id:
                            entry = reg.get(comp_id)
                        if entry is not None:
                            file_path = getattr(entry, 'file', None) or getattr(entry, 'python_path', None)
                            class_name = getattr(entry, 'class_name', None) or getattr(entry, 'class', None)
                    except Exception as e:
                        _logger.warning("load_trainable_components_from_config 执行失败: %s", e)

                if not file_path or not class_name:
                    _logger.warning("[P363] 组件 %s 缺少 file/class，且 module_registry 未找到", comp_id)
                    continue

                # 动态导入类
                try:
                    # [P372] 优先用 import_module（支持相对导入）
                    # 判断是 python_path（点分）还是 file_path（斜杠）
                    if '/' not in file_path and '\\' not in file_path:
                        # 点分路径：common.xxx.yyy
                        module = importlib.import_module(file_path)
                        comp_class = getattr(module, class_name)
                    else:
                        # 文件路径：src/common/xxx/yyy.py
                        # 尝试从 brain_region 的 python_path 加载
                        python_path = file_path.replace('/', '.').replace('\\', '.')
                        if python_path.startswith('src.'):
                            python_path = python_path[4:]
                        if python_path.endswith('.py'):
                            python_path = python_path[:-3]
                        try:
                            module = importlib.import_module(python_path)
                            comp_class = getattr(module, class_name)
                        except Exception as e:
                            _logger.debug("load_trainable_components_from_config 执行失败: %s", e)
                            # 最后手段：spec_from_file_location
                            spec = importlib.util.spec_from_file_location(class_name, file_path)
                            module = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(module)
                            comp_class = getattr(module, class_name)
                except Exception as e:
                    _logger.warning("[P363] 导入组件 %s 失败: %s", comp_id, str(e)[:100])
                    continue

                # 从配置段读初始化参数
                init_kwargs = {}
                if config_section and cfg.get(config_section):
                    init_kwargs = dict(cfg[config_section])

                # [P373修复] 合并 brain_region 加载的参数（包括维度注入）
                # 只传组件实际接受的参数 + 别名映射！
                if 'init_kwargs_override' in dir() and init_kwargs_override:
                    import inspect
                    try:
                        sig = inspect.signature(comp_class.__init__)
                        accepted_params = set(sig.parameters.keys())
                        
                        # [P374] 别名映射：把标准 key 映射到组件实际参数名
                        # 比如我们传 input_dim=128，组件叫 visual_dim，就自动映射
                        ALIAS_MAP = {
                            'input_dim': ['input_dim', 'visual_dim', 'audio_dim', 'state_dim', 
                                         'latent_dim', 'entity_dim', 'd_model', 'dim', 
                                         'emotion_dim', 'in_features', 'input_size', 'n_embd'],
                            'hidden_dim': ['hidden_dim', 'd_model', 'hidden_size', 'n_hidden', 
                                          'nhid', 'n_embd', 'n_embed'],
                            'output_dim': ['output_dim', 'output_size', 'n_output', 
                                          'out_features', 'n_classes'],
                        }
                        
                        filtered = {}
                        unmapped = []
                        for std_key, value in init_kwargs_override.items():
                            # 先看组件有没有直接接受这个标准 key
                            if std_key in accepted_params:
                                filtered[std_key] = value
                                continue
                            
                            # 再看别名映射
                            aliases = ALIAS_MAP.get(std_key, [])
                            mapped = False
                            for alias in aliases:
                                if alias in accepted_params:
                                    filtered[alias] = value
                                    mapped = True
                                    _logger.debug("[P374] 别名映射: %s → %s = %s", std_key, alias, value)
                                    break
                            if not mapped:
                                unmapped.append(std_key)
                        
                        if unmapped:
                            _logger.debug("[P374] 无法映射的参数: %s", unmapped)
                        
                        init_kwargs.update(filtered)
                    except Exception as e:
                        _logger.warning("load_trainable_components_from_config 执行失败: %s", e)
                        # 检查签名失败，直接全传
                        init_kwargs.update(init_kwargs_override)

                # 实例化并注册
                try:
                    # [P543-包4a] 装配前内存判据闸门：实例化之前判断放不放得下
                    # 放不下硬失败（memory_budget_exceeded），不降级为 skip。
                    # site 锚定本行：whole_brain_component_mixin.py:512
                    # memory_budget_exceeded 必须穿透外层 try 向外抛（见下方 except 分支）。
                    try:
                        from common.L4_0_engines.training.unified_bridge.memory_budget import (
                            assert_room as _mb_assert_room,
                            memory_budget_exceeded as _mb_exc,
                        )
                    except Exception as _mb_imp_e:
                        # 闸门模块导入失败才放行（基础设施故障，不是预算不足）
                        _logger.warning("[P543-MEMBUDGET] 闸门模块导入失败（放行）: %s", str(_mb_imp_e)[:200])
                        _mb_assert_room = None
                        _mb_exc = None

                    if _mb_assert_room is not None:
                        _mb_assert_room(
                            site="whole_brain_component_mixin.py:512",
                            component_id=comp_id,
                            params=None,
                            trainable=True,
                        )

                    comp = comp_class(**init_kwargs)
                    if hasattr(comp, 'train_step'):
                        # [P372] 自动兼容层：缺什么补什么
                        self._auto_adapt_component(comp, comp_id)
                        self.register_component(comp, comp_id)
                        registered += 1
                        _logger.info("[P363] 从配置加载组件: %s (%s)", comp_id, class_name)
                    else:
                        _logger.warning("[P363] 组件 %s 没有 train_step 方法，跳过", comp_id)
                except Exception as e:
                    # [P543-包4a] memory_budget_exceeded 硬穿透：不允许被外层 try 吞掉
                    if _mb_exc is not None and isinstance(e, _mb_exc):
                        raise
                    _logger.warning("[P363] 实例化组件 %s 失败: %s", comp_id, str(e)[:100])

            return registered
        except Exception as e:
            _logger.warning("[P363] load_trainable_components_from_config 失败: %s", str(e)[:100])
            return 0

    # ── [P807] 世代间目标差异化损失（静态版，配置化查表） ──────────────────
    # 设计：世代 N 的 loss_weight 由 unified_training.generation_loss_weights.weights[N]
    # 查表驱动（P363 配置化，不硬编码）。未启用/缺省世代/未列组件 → 权重=1.0，
    # 即沿用历史行为（kill switch 向后兼容）。认知损失度量=相邻世代目标向量距离
    # （落盘进世代栈 metadata，见 training_generation.target_vector_distance）。

    def _p807_current_generation(self) -> int:
        """当前正在训练的世代号 = 磁盘/内存已 push 世代数 + 1（下一将 push 的一代）。

        冷启动内存栈为空但磁盘已有世代（跨进程），取 max(disk, mem)+1 对齐。
        不可用 → 1（首世代查表，缺省行即空 → 权重 1.0 零回归）。
        """
        try:
            from common.L2_0_tools.modeling.weights.training_generation import (
                TrainingGenerationStack,
            )
            tgs = TrainingGenerationStack.get_instance()
            disk = tgs.disk_generation_count() if getattr(tgs, "ok", False) else 0
            mem = tgs.generation_count()
            return max(int(disk), int(mem)) + 1
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_p807_current_generation 执行失败: %s", e)
            return 1

    def _p807_generation_row(self, current_gen: int) -> Dict[str, float]:
        """查世代 current_gen 的 {组件名: loss 缩放权重} 行（配置驱动）。

        未启用(kill switch)/缺省世代 → 空 dict（调用方按 1.0 处理，零回归）。
        """
        try:
            cfg = (self._load_yaml_config() or {}).get("generation_loss_weights", {}) or {}
            if not cfg.get("enabled", False):
                return {}
            table = cfg.get("weights", {}) or {}
            row = table.get(str(current_gen))
            if row is None:
                row = table.get(current_gen)
            if not isinstance(row, dict):
                return {}
            return {str(k): float(v) for k, v in row.items()}
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_p807_generation_row 执行失败: %s", e)
            return {}

    def _p807_current_target_vector(self) -> Dict[str, float]:
        """epoch 内最近一次解析到的目标向量行（供 push 落盘 metadata 记录）。"""
        return dict(getattr(self, "_p807_last_target_row", None) or {})

    def _apply_p807_generation_weight(self, component_name: str, total_loss):
        """按当前世代查表缩放组件 loss 张量；权重=1.0 或异常 → 原样返回（零回归）。

        在 backward 前调用，缩放真正改变梯度（非仅改上报数值）。
        """
        try:
            row = self._p807_generation_row(self._p807_current_generation())
            if not row:
                # [P822] 进化基因 w_main 驱动（searcher 启用；未启用 → 1.0 零回归）
                try:
                    _wm = self._p822_gene_w_main()
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("_apply_p807_generation_weight 执行失败: %s", e)
                    _wm = 1.0
                if abs(_wm - 1.0) < 1e-12:
                    return total_loss
                self._p807_last_target_row = {"w_main": _wm}
                return total_loss * _wm
            self._p807_last_target_row = row  # 缓存供 push 记录目标向量
            w = float(row.get(component_name, 1.0))
            if abs(w - 1.0) < 1e-12:
                return total_loss
            return total_loss * w
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_apply_p807_generation_weight 执行失败: %s", e)
            return total_loss

    def _apply_p810_curiosity_term(self, component_name: str, total_loss,
                                    batch: Dict[str, Any], global_step: int):
        """[P810] 动态目标最小接线——γ·Curiosity(t) 单信号

        在 P807 世代权重缩放后、backward 前，向 total_loss 加 γ_t·Curiosity(t) 项。
        γ=0（默认 kill switch）时完全不执行，零行为回归。

        设计：
        - 信号来源：IntrinsicRewardSystem.curiosity_reward_tensor()（P809 torch 化——带 grad_fn）
        - 稳定性最小版：ramp_epochs>0 → 前 N epoch 从 0 线性到 γ（防目标突跳）
        - batch 键：state/action 可配（默认 "state"/"action"）——无则跳过（零回归）
        - 设备对齐：curiosity 张量移到 total_loss 同一设备
        - L8 异常：任何环节失败 → 原样返回 total_loss（不阻断训练）
        """
        try:
            cfg = (self._load_yaml_config() or {}).get("dynamic_target", {}) or {}
            gamma = float(cfg.get("curiosity_gamma") or 0.0)
            # [P822] 进化基因 γ 覆盖（searcher 启用；未启用 → None 沿用 static γ=0）
            try:
                _g_override = self._p822_gene_gamma_override()
                if _g_override is not None:
                    gamma = float(_g_override or 0.0)
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_apply_p810_curiosity_term 执行失败: %s", e)
            if gamma <= 0:
                return total_loss  # kill switch
            # ramp：前 N epoch 从 0 线性到 gamma（与 P813 hysteresis 互补：ramp=启动期平滑，hysteresis=稳态跳变抑制）
            ramp_epochs = int(cfg.get("curiosity_ramp_epochs") or 0)
            gamma_base = gamma
            if ramp_epochs > 0:
                # 粗略 epoch 估算（每 epoch 假设 1000 step——最小版，精确 epoch 计数留待后续）
                epoch = global_step / 1000.0
                if epoch < ramp_epochs:
                    gamma_base = gamma * (epoch / ramp_epochs)
            hyst_enabled = bool(cfg.get("curiosity_hyst_enabled") or False)
            # [P813] hysteresis 默认关 → P810 原路径：gamma_base≈0 时提前返回不调 IRS（零行为回归）
            if not hyst_enabled and gamma_base <= 1e-12:
                return total_loss
            # 取 intrinsic_reward_system 组件
            comp_id = str(cfg.get("curiosity_component_id") or "intrinsic_reward_system")
            irs = self._trainable_components.get(comp_id)
            if irs is None or not hasattr(irs, "curiosity_reward_tensor"):
                return total_loss
            # 从 batch 取 state/action
            state_key = str(cfg.get("curiosity_state_key") or "state")
            action_key = str(cfg.get("curiosity_action_key") or "action")
            state = batch.get(state_key)
            action = batch.get(action_key)
            if state is None or action is None:
                return total_loss
            # 转 numpy/int（支持 torch.Tensor 或 numpy）
            import numpy as np
            if hasattr(state, "detach"):
                state_np = state.detach().cpu().numpy().flatten()
            else:
                state_np = np.asarray(state, dtype=np.float32).flatten()
            if hasattr(action, "detach"):
                action_int = int(action.detach().cpu().item())
            else:
                action_int = int(action)
            # 调用 curiosity_reward_tensor（带 grad_fn——P809）
            curiosity_t = irs.curiosity_reward_tensor(state_np, action_int)
            # 设备对齐
            if curiosity_t.device != total_loss.device:
                curiosity_t = curiosity_t.to(total_loss.device)
            # [P813] γ 档位 hysteresis 状态机（默认关→level_fraction=1.0=P810 原值）
            level_fraction = self._p813_hysteresis_update(cfg, curiosity_t)
            gamma_t = gamma_base * level_fraction
            if gamma_t <= 1e-12:
                return total_loss
            # 加到 total_loss（真改梯度——backward 时 curiosity 项梯度回传 IntrinsicRewardSystem）
            return total_loss + gamma_t * curiosity_t
        except Exception as e:  # noqa: BLE001 — L8 降级不影响训练
            _logger.debug("_apply_p810_curiosity_term 执行失败: %s", e)
            return total_loss

    def _p813_hysteresis_update(self, cfg: Dict[str, Any], curiosity_t) -> float:
        """[P813] γ 档位 hysteresis 状态机——连续 N 步超阈才升/降（Schmitt trigger）

        默认 curiosity_hyst_enabled=false → 返回 1.0（P810 行为零变化）。
        开启时：根据 curiosity 信号幅值更新 self._p813_hyst_level（0..levels-1），
        返回 level/(levels-1) 作为 gamma 缩放因子。

        状态机规则（Schmitt trigger，up_thresh > down_thresh 形成死区）：
        - curiosity > up_thresh 连续 up_steps 步 → level += 1（封顶 levels-1）
        - curiosity < down_thresh 连续 down_steps 步 → level -= 1（封底 0）
        - 中间死区（down_thresh ≤ c ≤ up_thresh）→ level 不动，清两条 streak
        - 任一条件 streak 达阈值后立即清零（防连发连跳）

        与 ramp 关系：互补——ramp=启动期 epoch 级线性平滑（0→base_gamma）；
        hysteresis=启用后 step 级档位跳变抑制（信号抖动时档位不频繁翻转）。
        两者相乘：gamma_t = base_gamma × ramp_factor × level_fraction。

        L8 异常：任何环节失败 → 返回 1.0（不阻断 P810 主路径）。
        """
        try:
            if not bool(cfg.get("curiosity_hyst_enabled") or False):
                return 1.0  # kill switch——P810 行为零变化
            levels = int(cfg.get("curiosity_hyst_levels") or 4)
            levels = max(2, levels)
            up_thresh = float(cfg.get("curiosity_hyst_up_thresh") or 0.7)
            down_thresh = float(cfg.get("curiosity_hyst_down_thresh") or 0.3)
            up_steps = max(1, int(cfg.get("curiosity_hyst_up_steps") or 3))
            down_steps = max(1, int(cfg.get("curiosity_hyst_down_steps") or 3))
            # lazy init 状态（实例级——跨 step 持久；boot 后首次调用初始化）
            if not hasattr(self, "_p813_hyst_level"):
                self._p813_hyst_level = int(cfg.get("curiosity_hyst_start_level") or 0)
                self._p813_hyst_up_streak = 0
                self._p813_hyst_down_streak = 0
            c = float(curiosity_t.detach().cpu().item())
            if c > up_thresh:
                self._p813_hyst_up_streak += 1
                self._p813_hyst_down_streak = 0
            elif c < down_thresh:
                self._p813_hyst_down_streak += 1
                self._p813_hyst_up_streak = 0
            else:
                # 死区：不升不降，清 streak（防跨段粘连）
                self._p813_hyst_up_streak = 0
                self._p813_hyst_down_streak = 0
            if self._p813_hyst_up_streak >= up_steps and self._p813_hyst_level < levels - 1:
                self._p813_hyst_level += 1
                self._p813_hyst_up_streak = 0
            if self._p813_hyst_down_streak >= down_steps and self._p813_hyst_level > 0:
                self._p813_hyst_level -= 1
                self._p813_hyst_down_streak = 0
            return float(self._p813_hyst_level) / float(levels - 1)
        except Exception as e:  # noqa: BLE001 — L8 降级不影响 P810 主路径
            _logger.debug("_p813_hysteresis_update 执行失败: %s", e)
            return 1.0

    def train_component_step(
        self, component_name: str, batch: Dict[str, Any], global_step: int,
        check_weight_safety: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """[P145] 执行单个组件的训练步骤

        统一调度入口，所有组件训练必须通过此方法。
        禁止组件自带独立Trainer。

        Args:
            component_name: 组件名称
            batch: 训练数据
            global_step: 全局步数
            check_weight_safety: [P430] 是否在本组件步末触发 weight_safety_tick。
                单组件调用默认 True（零回归）；多组件联合训练（train_all_components_step）
                传 False——退化检测应在步末用汇总 loss 统一触发，避免各组件 loss
                量纲不同互相误判（首个组件建基线后，其他组件 loss 全被判退化→频繁回滚）。

        Returns:
            训练结果字典，包含loss和metrics
        """
        component = self._trainable_components.get(component_name)
        if component is None:
            _logger.warning("[P145] 组件未注册: %s", component_name)
            return None

        if not component.is_trainable():
            return None

        # [P891] 可训练参数前置校验：组件进训练循环但优化器组无其参数
        # （双实例注册冲突——配置 id memory/hippocampus/cognitive vs
        # get_component_name hippocampus_memory/recursive_consciousness_core，
        # 34164 段实证：被冲突实例 train_step 正常分支产出无 grad_fn loss →
        # L893 backward 抛 "element 0 of tensors does not require grad"）。
        # 与优化器装配（unified_optimizer_mixin 按 p.requires_grad 过滤）对称：
        # 过滤后无可训练参数的实例直接跳过，不产 loss 不进 backward。
        try:
            _p891_params = list(component.get_trainable_params())
            if not any(getattr(_p, "requires_grad", False) for _p in _p891_params):
                _logger.warning(
                    "[P891] 组件 %s 无可训练参数(requires_grad 全 False)——跳过训练 (step=%d)",
                    component_name, global_step)
                return {
                    "loss": 0.0,
                    "metrics": {"skipped": True, "no_trainable_params": True,
                                "component": component_name},
                    "component": component_name,
                }
        except Exception as e:  # noqa: BLE001 — L8 无法判定则放行（零回归）
            _logger.warning("train_component_step 执行失败: %s", e)

        try:
            # [P652] 编码器 hidden 缓存共享 producer：在 move_batch_to_device **之前**
            # 注入——move_batch 返回新字典（浅拷贝张量引用），之后写新 dict 会被丢弃；
            # 此处直接原地 mutate 外层 batch dict，使后续所有组件步均可见。
            # producer 内部自行把输入张量移到对应 encoder 设备（P392 范式），不依赖本步 comp 设备。
            self._feed_encoder_hidden(batch, global_step)

            # [P364] 用通用工具函数自动对齐设备（避免 CPU/XPU 不匹配）
            from common.L2_0_tools.hardware.device_role import get_module_device, move_batch_to_device
            _comp_dev = get_module_device(component)
            if _comp_dev is not None:
                batch = move_batch_to_device(batch, _comp_dev)

            result = component.train_step(batch, global_step)

            # [P445 G5] 认知桥接调度建议消费：组件若暴露 observe_and_suggest（@no_grad 观测
            # 接口），训练步后读取其调度模式建议并回写 metrics，使 suggest_mode 的输出在
            # 训练循环中被**真实消费**（可观测闭环 mode_suggestion/mode_counts）。
            # 纯观测、不参与 loss/backward/优化器，零训练行为回归；L8 观测失败静默跳过。
            if hasattr(component, "observe_and_suggest"):
                try:
                    _sug = component.observe_and_suggest(batch)
                    if hasattr(result, "metrics") and isinstance(result.metrics, dict):
                        result.metrics["mode_suggestion"] = _sug.get("mode")
                        result.metrics["mode_counts"] = _sug.get("mode_counts")
                except Exception as _e:  # noqa: BLE001
                    _logger.debug("[P445] suggest_mode 消费跳过: %s", _e)

            # [P430 A1b] 组件算力配额：train_every_n_steps 跳过逻辑（MOSS/数字生命吸收）
            # 字段已声明（ComponentTrainConfig.train_every_n_steps，10+ 组件设置）但引擎此前未消费；
            # 默认 1 = 每步训练（零回归）；>1 时该组件按 N 步周期参与训练（稀疏训练=算力配额）。
            _skip_cfg = component.get_train_config()
            _tens = int(getattr(_skip_cfg, "train_every_n_steps", 1) or 1)
            if _tens > 1 and global_step % _tens != 0:
                return {
                    "loss": 0.0,
                    "metrics": {"skipped": True, "train_every_n_steps": _tens},
                    "component": component_name,
                }
            total_loss = result.total_loss()

            # [P807] 世代间目标差异化损失（静态版）：按当前世代查表缩放组件 loss。
            # 配置 unified_training.generation_loss_weights（enabled 默认 false=kill switch）；
            # 缺省世代/未列组件 → 权重=1.0（零行为回归）。L8 异常退回原 loss 不阻断。
            # 注入点选此处（total_loss 张量取出后、line 654 backward 前）——缩放真正改变梯度，
            # 而非只改上报数值（train_step_mixin 后处理 float 化会失效）。
            try:
                total_loss = self._apply_p807_generation_weight(component_name, total_loss)
            except Exception as e:  # noqa: BLE001 — L8 降级不影响训练
                _logger.debug("train_component_step 执行失败: %s", e)

            # [P810] 动态目标最小接线——γ·Curiosity(t) 单信号（P807 权重缩放后、backward 前）
            # 配置 unified_training.dynamic_target.curiosity_gamma（默认 0=kill switch）；
            # γ=0 / 无 state-action batch / 无 intrinsic_reward_system 组件 → 原样返回（零回归）。
            try:
                total_loss = self._apply_p810_curiosity_term(
                    component_name, total_loss, batch, global_step)
            except Exception as e:  # noqa: BLE001 — L8 降级不影响训练
                _logger.debug("train_component_step 执行失败: %s", e)

            # [P548] 认知一致性 EWC（防灾难性遗忘）：命中组件训练时保护世代历史权重
            # 配置化（unified_training.yaml cognitive_consistency 段，默认关——保守落地）；
            # history_dir 取最新一代 checkpoint，缺失/未命中则跳过（首世代纯任务损失，零回归）；
            # 只挂 EWC 权重距离分量（output 一致性 KL 需组件暴露输出，登记待接）。
            try:
                import os as _os
                import glob as _glob
                _ecfg = (self._load_yaml_config() or {}).get("cognitive_consistency", {})
                if (_ecfg.get("enabled")
                        and float(_ecfg.get("ewc_weight") or 0) > 0
                        and component_name in _ecfg.get("apply_components", [])):
                    _hdir = _ecfg.get("history_dir")
                    if _hdir and _os.path.isdir(_hdir):
                        _files = sorted(_glob.glob(
                            _os.path.join(_hdir, "*.pt")))
                        if _files:
                            _hist_sd = torch.load(
                                _files[-1], map_location="cpu")
                            # 当前参数（保留梯度）∩ 历史权重（固定）
                            _cur_ps = {n: p for n, p in
                                       component.named_parameters()
                                       if n in _hist_sd}
                            if _cur_ps:
                                from common.L2_0_tools.modeling.losses.cognitive_consistency import (
                                    CognitiveConsistencyLoss,
                                )
                                _ewc_crit = CognitiveConsistencyLoss(
                                    ewc_weight=float(
                                        _ecfg.get("ewc_weight")),
                                    consistency_weight=0.0,
                                    diversity_weight=0.0,
                                )
                                _terms = _ewc_crit(
                                    current_output=None,
                                    task_loss=total_loss,
                                    current_weights=_cur_ps,
                                    history_weights=[_hist_sd],
                                )
                                if float(_terms["ewc"].item()) > 0:
                                    total_loss = _terms["total"]  # task + ewc_weight×ewc
                                    _logger.debug(
                                        "[P548] EWC 保护挂接: %s ewc=%.6f",
                                        component_name, _terms["ewc"].item())
            except Exception as _ee:
                _logger.debug("[P548] EWC 挂接跳过: %s", str(_ee)[:100])

            # [P867] NaN/Inf 护栏：组件 loss 非有限（nan/inf）时跳过 backward 与权重更新。
            # 运行实证（63364 段）：R0008 vision_understander loss=nan → R0009 全体组件
            # loss 变 -1256~-1474（NaN 污染传播 → 训练发散，权重被污染方向更新）。
            # 护栏在 P807/P810/P548 处理后、backward 前检查；命中即跳过本组件更新并
            # 打 warning，防 NaN 梯度写入权重；无法判定时放行（零回归）。
            try:
                _loss_finite = bool(torch.isfinite(total_loss).all().item())
            except Exception as e:  # noqa: BLE001 — L8 无法判定则放行
                _logger.warning("train_component_step 执行失败: %s", e)
                _loss_finite = True
            if not _loss_finite:
                _logger.warning(
                    "[P867] 组件 %s loss 非有限——跳过 backward 防 NaN 传播 (step=%d)",
                    component_name, global_step)
                return {
                    "loss": 0.0,
                    "metrics": {"nan_skipped": True, "component": component_name},
                    "component": component_name,
                }

            # [P891] loss 梯度守卫：total_loss 无 requires_grad/grad_fn 时跳过 backward。
            # 对称于 P867 NaN 护栏（同为 backward 前检查）；命中即跳过本组件更新并
            # 打 warning，防"组件参数被冻结/未进优化器组却仍产出无梯度 loss"打穿
            # 整步训练（34164 段 recursive_consciousness_core 实证）。
            try:
                _p891_grad_ok = bool(getattr(total_loss, "requires_grad", False))
            except Exception as e:  # noqa: BLE001 — L8 无法判定则放行（零回归）
                _logger.warning("train_component_step 执行失败: %s", e)
                _p891_grad_ok = True
            if not _p891_grad_ok:
                _logger.warning(
                    "[P891] 组件 %s loss 无 requires_grad——跳过 backward 防训练步崩溃 (step=%d)",
                    component_name, global_step)
                return {
                    "loss": 0.0,
                    "metrics": {"grad_skipped": True, "component": component_name},
                    "component": component_name,
                }

            # 反向传播 + [P356] 梯度累积统一
            if self.optimizer is not None:
                # 读取累积步数（performance.gradient_accumulation_steps，默认1）
                _perf_cfg = (self._load_yaml_config() or {}).get("performance", {})
                grad_accum_steps = max(1, int(_perf_cfg.get("gradient_accumulation_steps", 1)))

                # 仅在累积起点清零梯度
                self._grad_accum_counter = getattr(self, '_grad_accum_counter', 0)
                if self._grad_accum_counter == 0:
                    self.optimizer.zero_grad()

                # 缩放 loss 以补偿累积
                (total_loss / grad_accum_steps).backward()

                # [P711] 梯度真实回传诊断（一次性，日志留痕）：backward 后统计本组件
                # .grad is not None 的参数数。门控=每 run 每组件仅首步打一次，避免刷屏。
                # 这是"梯度真实发生"的直接证据（optimizer=None 时整块跳过，此段不会执行）。
                try:
                    _diag_set = getattr(self, "_p711_grad_diag_logged", None)
                    if _diag_set is None:
                        _diag_set = set()
                        self._p711_grad_diag_logged = _diag_set
                    if component_name not in _diag_set:
                        _diag_set.add(component_name)
                        _cps = component.get_trainable_params() if hasattr(component, "get_trainable_params") else []
                        _cps = list(_cps)
                        _g = sum(1 for _p in _cps if getattr(_p, "grad", None) is not None)
                        _logger.info(
                            "[P711] 梯度诊断: comp=%s grads=%d/%d (backward真实发生)",
                            component_name, _g, len(_cps))
                except Exception as _de:  # noqa: BLE001
                    _logger.debug("[P711] 梯度诊断行失败(降级不影响训练): %s", str(_de)[:100])


                # 梯度裁剪（捕获 total_norm 供 [P430 A9] 行为哨兵）
                _gnorm = None
                config = component.get_train_config()
                if config.max_grad_norm:
                    _gnorm = torch.nn.utils.clip_grad_norm_(
                        component.get_trainable_params(), config.max_grad_norm
                    )
                elif self._grad_clip:
                    _gnorm = torch.nn.utils.clip_grad_norm_(
                        component.get_trainable_params(), self._grad_clip
                    )

                # grad_norm 落 metrics，供下游（报告/L2 世代 gradient_norms）消费
                if _gnorm is not None and isinstance(result.metrics, dict):
                    result.metrics["grad_norm"] = float(_gnorm.detach().cpu().item())

                # 累积计数，仅在达到阈值时步进优化器
                self._grad_accum_counter += 1
                if self._grad_accum_counter >= grad_accum_steps:
                    self.optimizer.step()
                    self._grad_accum_counter = 0
                    # [P356] 推进学习率调度器（build_optimizer 已构建，此前漏调）
                    if getattr(self, 'scheduler', None) is not None:
                        self.scheduler.step()
                    # [P356] C1/C2 权重安全：退化检测 + 自动回滚
                    if hasattr(self, 'weight_safety_tick') and check_weight_safety:
                        try:
                            self.weight_safety_tick(float(total_loss.item()))
                        except Exception as e:
                            _logger.warning("train_component_step 执行失败: %s", e)
                    # [P430 A9] 组件级行为哨兵：分项 loss 漂移 + 梯度范数失控（HAL 吸收）
                    # [P1004] 传 component_name：grad_baseline 已改为按组件分桶（weight_safety_mixin），
                    #   不传名则全部落 _default 桶 = 分桶形同未做（"算出来≠用上了"）。
                    if hasattr(self, 'behavior_safety_tick'):
                        try:
                            self.behavior_safety_tick(result.metrics, _gnorm, component_name)
                        except Exception as e:
                            _logger.warning("train_component_step 执行失败: %s", e)
                    # [P430 A8] 记忆回放：store + replay 已统一移到 train_all_components_step 末尾——
                    # 原位置逐组件触发导致 N 个组件 → N 次重复 store + N 次完整回放，
                    # 同一 batch 被存 N 份塞满 buffer（回放失效），且 global_step 恒 0 时回放门形同虚设。
                    # [P358] 训练循环内在线稀疏化（合并自原 SparsificationMixin → OnlineSparsity）
                    if hasattr(self, '_online_sparsity') and self._online_sparsity.enabled:
                        try:
                            _params = []
                            for _c in getattr(self, '_components', {}).values():
                                try:
                                    if hasattr(_c, 'get_trainable_params'):
                                        _params.extend(list(_c.get_trainable_params()))
                                    elif hasattr(_c, 'parameters'):
                                        _params.extend(list(_c.parameters()))
                                except Exception as e:
                                    _logger.warning("train_component_step 执行失败: %s", e)
                            self._online_sparsity.tick(global_step, _params)
                        except Exception as e:
                            _logger.warning("train_component_step 执行失败: %s", e)

            return {
                "loss": total_loss.item(),
                "metrics": result.metrics,
                "component": component_name,
            }
        except Exception as e:
            _logger.error("[P145] 组件训练失败 %s: %s", component_name, e)
            # [P714] 失败留痕：输出完整 traceback（供 C 类组件异常定位；一次失败记一条）
            import traceback as _tb_p714
            _logger.error("[P714] 组件 %s 失败 traceback:\n%s",
                          component_name, "".join(_tb_p714.format_exception(type(e), e, e.__traceback__))[-1800:])
            # [P379] 运行时设备 fallback：如果在 XPU/GPU 上失败，自动切 CPU 重试
            # [P430 修复-真实硬件] fallback 无论成败必须把组件恢复回原设备，
            # 否则组件永久滞留 CPU → 统一优化器混合 xpu/cpu 参数 → 后续组件连锁设备错。
            _fb_orig_dev = get_module_device(component)
            _fb_success = False
            try:
                # 不在局部 import torch，用全局的
                _comp_dev = get_module_device(component)
                if _comp_dev is not None and 'cpu' not in str(_comp_dev):
                    _logger.warning("[P379] 组件 %s 在 %s 上失败，自动切 CPU 重试", component_name, _comp_dev)
                    component.to('cpu')
                    batch_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    result = component.train_step(batch_cpu, global_step)
                    total_loss = result.total_loss()
                    _logger.info("[P379] 组件 %s CPU fallback 成功!", component_name)
                    _fb_success = True
                    # 继续后面的反向传播...
                    if self.optimizer is not None:
                        total_loss.backward()
                    return {
                        "loss": total_loss.item(),
                        "metrics": result.metrics,
                        "component": component_name,
                    }
                else:
                    # [P1004] 组件已在 CPU 上：P379 无需切换，直接标记失败
                    # 原逻辑：if 条件不成立 → 什么都不做 → 隐式返回 None → 被回放侧打印成 -1.000（伪装 NaN）
                    # 现改为：显式返回失败标记，调用方可区分"训练失败"与"loss 非有限"
                    _logger.error("[P1004] 组件 %s 已在 CPU 上训练失败（无需设备切换 fallback）", component_name)
            except Exception as e2:
                _logger.error("[P379] 组件 %s CPU fallback 也失败: %s", component_name, e2)
            finally:
                # [P430] 恢复原设备：组件与优化器参数保持设备一致（防混合设备连锁）
                if _fb_orig_dev is not None and 'cpu' not in str(_fb_orig_dev):
                    try:
                        component.to(_fb_orig_dev)
                    except Exception as e:  # noqa: BLE001
                        _logger.warning("train_component_step 执行失败: %s", e)

            # [P1004] 显式返回失败标记，不再隐式返回 None
            # 原问题：except 分支无 return → 函数末尾隐式 None → 回放侧打印成 -1.000（伪装 NaN）
            # 现改为：返回带 failed 标记的 dict，调用方可区分"训练失败"与"loss 非有限"
            return {
                "loss": None,
                "metrics": {},
                "component": component_name,
                "failed": True,
                "reason": "exception" if not _fb_success else "cpu_fallback_failed",
            }


    def _feed_encoder_hidden(self, batch: Dict[str, Any], global_step: int) -> None:
        """[P652] 编码器 hidden 缓存共享 producer：把视觉/语言编码器中间 hidden 写进训练批次。

        背景：multimodal_language_bridge（P646 消费端已就绪）按 language_bridge_feed
        候选键链取 perception_source_keys=[brain_state,visual_features,...]（期望256D）与
        language_source_keys=[standard_hidden_states]（期望896D）。语言侧 P392 已在
        training_step_mixin 循环前提取 standard_hidden_states；视觉侧 VisionEncoderL425
        .encode_flat() 输出 [B,128] 仅在其内部 train_step 喂 decoder 重建，**从不写回 batch**
        → bridge 感知侧恒缺 visual_features，对齐损失退化为零。

        本 producer 补足视觉侧缺口（+语言侧兜底）：在 train_component_step 内、
        move_batch_to_device **之前**调用（原地 mutate 外层 batch dict，使后续所有组件步可见；
        move_batch 返回新 dict，之后写会被丢弃）。每 batch 只跑一次（step 内守卫）。
        全部 detach 打断计算图（P0-2），写 batch 用引用不 clone。L8 降级：任何异常记 debug 不阻断。

        配置：unified_training.yaml data_pipeline.encoder_hidden_feed（P363 全配置化）。
        enabled=false → 直接返回（零回归）。
        """
        # 1) 配置开关 + 每 batch 一次守卫
        try:
            _cfg = (self._load_yaml_config() or {}).get("data_pipeline", {}).get("encoder_hidden_feed", {})
        except Exception as e:
            _logger.warning("_feed_encoder_hidden 执行失败: %s", e)
            _cfg = {}
        if not _cfg.get("enabled", False):
            return
        if batch.get("_encoder_hidden_produced"):
            return
        batch["_encoder_hidden_produced"] = True

        # 2) 视觉侧：image_flat → encode_flat → visual_features（[B,128]）
        try:
            vcfg = _cfg.get("vision", {}) or {}
            v_src = vcfg.get("source_key", "image_flat")
            v_out = vcfg.get("output_key", "visual_features")
            img = batch.get(v_src)
            if img is not None and v_out not in batch:
                # 多候选名查找（P512 范式：engine._trainable_components.get(...)）
                venc = None
                for _cand in ("vision_encoder", "vision_encoder_l425", "vision_region"):
                    venc = getattr(self, '_trainable_components', {}).get(_cand)
                    if venc is not None:
                        break
                if venc is not None and hasattr(venc, 'encode_flat'):
                    if not isinstance(img, torch.Tensor):
                        img = torch.as_tensor(img, dtype=torch.float32)
                    else:
                        img = img.float()
                    # 移到 vision encoder 所在设备（P392 范式：input_ids.to(next(std.parameters()).device)）
                    _vp = next(venc.parameters(), None)
                    if _vp is not None:
                        img = img.to(_vp.device)
                    if img.dim() == 1:
                        img = img.unsqueeze(0)
                    with torch.no_grad():
                        _feat = venc.encode_flat(img)
                    batch[v_out] = _feat.detach()
        except Exception as _ve:  # noqa: BLE001 — L8 降级
            _logger.debug("[P652] 视觉 hidden 注入降级: %s", str(_ve)[:80])

        # 3) 语言侧兜底：input_ids → std_model forward → standard_hidden_states（[B,T,896]）
        #    P392 已在循环前提取；本兜底覆盖 train_component_step 被独立调用（未走 P392 块）的路径。
        #    l_out not in batch 守卫避免与 P392 重复计算。
        try:
            lcfg = _cfg.get("language", {}) or {}
            l_src = lcfg.get("source_key", "input_ids")
            l_out = lcfg.get("output_key", "standard_hidden_states")
            input_ids = batch.get(l_src)
            if (input_ids is not None and l_out not in batch
                    and getattr(self, '_use_standard_language', False)
                    and getattr(self, '_standard_language_model', None) is not None):
                std_model = self._standard_language_model
                std_model.eval()
                with torch.no_grad():
                    if not isinstance(input_ids, torch.Tensor):
                        input_ids = torch.tensor(input_ids, dtype=torch.long)
                    input_ids = input_ids.to(next(std_model.parameters()).device)
                    hidden = std_model.layers["embedding"](input_ids)
                    hidden = std_model._run_core_encoder(hidden)
                    if "output_norm" in std_model.layers:
                        hidden = std_model.layers["output_norm"](hidden)
                    batch[l_out] = hidden.detach()
        except Exception as _le:  # noqa: BLE001 — L8 降级
            _logger.debug("[P652] 语言 hidden 注入降级: %s", str(_le)[:80])

    def _auto_adapt_component(self, comp, comp_id: str):
        """[P372] 自动兼容层：检测组件接口，缺什么补什么

        不用改组件代码，自动把旧接口适配成标准 TrainableComponent 接口。
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig

        # 1. 缺 get_component_name → 自动补
        if not hasattr(comp, 'get_component_name') or not callable(getattr(comp, 'get_component_name', None)):
            comp.get_component_name = lambda: comp_id
            _logger.debug("[P372] 自动补 get_component_name: %s", comp_id)

        # 2. 缺 get_train_config → 自动补默认配置
        if not hasattr(comp, 'get_train_config') or not callable(getattr(comp, 'get_train_config', None)):
            def _get_default_config():
                return ComponentTrainConfig(
                    name=comp_id,
                    enabled=True,
                    learning_rate=0.001,
                    weight_decay=0.0,
                    freeze=False,
                    grad_clip=1.0,
                    loss_weight=1.0,
                )
            comp.get_train_config = _get_default_config
            _logger.debug("[P372] 自动补 get_train_config: %s", comp_id)

        # 3. 缺 is_trainable → 自动补
        if not hasattr(comp, 'is_trainable') or not callable(getattr(comp, 'is_trainable', None)):
            comp.is_trainable = lambda: True
            _logger.debug("[P372] 自动补 is_trainable: %s", comp_id)

        # 4. 缺 get_trainable_params → 自动补（用 nn.Module.parameters）
        if not hasattr(comp, 'get_trainable_params') or not callable(getattr(comp, 'get_trainable_params', None)):
            if hasattr(comp, 'parameters'):
                comp.get_trainable_params = lambda: [p for p in comp.parameters() if p.requires_grad]
                _logger.debug("[P372] 自动补 get_trainable_params: %s", comp_id)

        # 5. train_step 返回值适配 → 自动包装成 TrainStepResult
        # [P879-10] 幂等守卫：重复适配（多次配置加载/热重载）时跳过二次包装，
        # 避免嵌套 _adapted_train_step 链叠加、或把已包装闭包误存为 original。
        if getattr(comp, '_p372_adapted', False):
            return
        original_train_step = comp.train_step
        
        def _extract_tensor_from_batch(batch: dict):
            """从 batch dict 里提取一个张量（安全版）"""
            for key in ('state', 'cognitive_input', 'visual_features', 
                        'audio_features', 'brain_state', 'input_ids', 'images'):
                if key in batch and isinstance(batch[key], torch.Tensor):
                    return batch[key]
            for v in batch.values():
                if isinstance(v, torch.Tensor):
                    return v
            return None

        # [P377] 维度自动投影：matmul 维度不匹配时自动加投影层
        _dim_projection = {}  # {input_dim: nn.Linear}

        def _get_projection(in_dim, out_dim, device):
            key = (in_dim, out_dim)
            if key not in _dim_projection:
                import torch.nn as nn
                proj = nn.Linear(in_dim, out_dim).to(device)
                _dim_projection[key] = proj
                _logger.info("[P377] 自动加维度投影: %d → %d (%s)", in_dim, out_dim, comp_id)
            return _dim_projection[key]

        # [P377] 检查组件 train_step 第一个参数是不是叫 batch
        import inspect
        _expects_batch_dict = False
        _accepts_gs = False  # [P714] 签名是否接受 global_step（降级单参调用时透传，避免 missing global_step）
        try:
            sig = inspect.signature(original_train_step)
            params = list(sig.parameters.keys())
            _accepts_gs = len(params) >= 2  # params 不含 self
            if params and params[0] in ('batch', 'x', 'input', 'data'):
                # 如果参数叫 batch，大概率接受 dict
                if params[0] == 'batch':
                    _expects_batch_dict = True
        except Exception as e:
            _logger.warning("_auto_adapt_component 执行失败: %s", e)

        def _adapted_train_step(batch: dict, global_step: int):
            # [P375] 先试传 dict，如果报 dict 相关错误，自动提取 tensor 重试
            # [P377] 但如果组件本身就接受 batch dict，就不重试（内部错误不是参数错误）
            try:
                result = original_train_step(batch, global_step)
            except (AttributeError, TypeError) as e:
                # 如果组件已经接受 batch dict，内部错误直接抛
                if _expects_batch_dict:
                    raise
                # 错误信息里有 'dict' 相关的，说明 train_step 期望 tensor 不是 dict
                err_str = str(e).lower()
                if 'dict' in err_str or 'object has no attribute' in err_str:
                    x = _extract_tensor_from_batch(batch)
                    if x is not None:
                        _logger.debug("[P375] train_step 期望 tensor，自动提取: %s", comp_id)
                        result = (original_train_step(x, global_step) if _accepts_gs
                                  else original_train_step(x))
                    else:
                        raise
                else:
                    raise
            except RuntimeError as e:
                # [P377] matmul 维度不匹配，尝试自动投影
                # [P714] dict 契约组件的内部 RuntimeError 是其真实 bug，不再劫持投影（掩盖内部缺陷）
                if _expects_batch_dict:
                    raise
                err_str = str(e).lower()
                if 'mat1 and mat2 shapes cannot be multiplied' in err_str:
                    x = _extract_tensor_from_batch(batch)
                    if x is not None and x.dim() >= 2:
                        in_dim = x.shape[-1]
                        # 从错误信息里提取期望的 out_dim
                        # 格式: "mat1 and mat2 shapes cannot be multiplied (2x128 and 256x64)"
                        import re
                        m = re.search(r'\((\d+)x(\d+)\s+and\s+(\d+)x(\d+)\)', err_str)
                        if m:
                            actual_in = int(m.group(2))
                            expected_in = int(m.group(3))
                            if actual_in != expected_in:
                                proj = _get_projection(in_dim, expected_in, x.device)
                                x_proj = proj(x)
                                _logger.info("[P377] 维度不匹配自动投影: %d→%d (%s)", in_dim, expected_in, comp_id)
                                result = (original_train_step(x_proj, global_step) if _accepts_gs
                                          else original_train_step(x_proj))
                            else:
                                raise
                        else:
                            raise
                    else:
                        raise
                else:
                    raise
            
            if isinstance(result, TrainStepResult):
                return result
            if isinstance(result, tuple) and len(result) == 2:
                loss, metrics = result
                return TrainStepResult(loss=loss, metrics=metrics, auxiliary_losses={})
            if isinstance(result, dict):
                loss = result.get('loss', 0.0)
                metrics = {k: v for k, v in result.items() if k != 'loss'}
                return TrainStepResult(loss=loss, metrics=metrics, auxiliary_losses={})
            return result

        comp.train_step = _adapted_train_step
        comp._p372_adapted = True
        _logger.debug("[P372] 自动适配 train_step: %s", comp_id)

    # ═══════════════════════════════════════════════════════════
    # [P430] 统一计算图协调步：所有注册组件依序训练 + 步级协作
    # ═══════════════════════════════════════════════════════════

    def train_all_components_step(self, batch: dict, global_step: int) -> Dict[str, Any]:
        """[P430] 统一计算图协调步：遍历全部已注册组件依序 train_component_step（统一 backward/优化器），
        步末调用 coordinate_p430_step 做跨组件协作（安全护栏/认知边界/涌现监控/统一 token）。

        返回 {组件名: 训练结果, "coordination": 协作报告}。
        零回归：不改变 train_component_step 行为，纯新增组合入口。
        """
        # [P910] kill switch：bus_contract.enabled=true → 改走拓扑序总线 tick；
        #   默认 false → 下方原"组件遍历各吃 batch"路径零变化（P853/P863 模式）。
        #   总线 tick 异常时记 error 并落回原路径（生产安全），不阻断训练。
        try:
            if getattr(self, "_bus_enabled", None) is not None and self._bus_enabled():
                return self.run_bus_topological_tick(batch, global_step)
        except Exception as _bus_e:  # noqa: BLE001 — 总线异常回退原路径
            _logger.error("[P910] 总线 tick 异常，回退原遍历路径: %s", str(_bus_e)[:160])
        results: Dict[str, Any] = {}
        comps = getattr(self, "_trainable_components", {})
        # 汇总 loss 仅用于步末 weight_safety_tick 退化检测，不构成跨组件融合优化目标，
        # 也不参与反向 / 优化器更新；逐组件反传在 train_component_step 内经共享优化器完成。
        _sum_loss = 0.0
        _n_loss = 0
        for name in list(comps.keys()):
            try:
                r = self.train_component_step(name, batch, global_step, check_weight_safety=False)
                results[name] = {
                    "loss": r.get("loss") if isinstance(r, dict) else None,
                    "metrics": r.get("metrics") if isinstance(r, dict) else {},
                    "skipped": bool(r.get("metrics", {}).get("skipped")) if isinstance(r, dict) else False,
                }
                if isinstance(r, dict) and r.get("loss"):
                    _sum_loss += float(r["loss"])
                    _n_loss += 1
            except Exception as e:  # noqa: BLE001
                _logger.error("[P430] 协调步组件 %s 训练失败: %s", name, str(e)[:100])
                results[name] = {"error": str(e)[:100]}
        # [P430] 步末统一权重安全：基于全组件汇总 loss 做退化检测（避免单组件量纲误判）；
        # 该汇总值只喂护栏，不回传计算图、不并入任何融合优化目标
        if _n_loss > 0 and hasattr(self, "weight_safety_tick"):
            try:
                self.weight_safety_tick(_sum_loss / _n_loss)
            except Exception as e:  # noqa: BLE001
                _logger.warning("train_all_components_step 执行失败: %s", e)
        # [P1004] 记忆回放统一收口到外层协调步末尾——一次训练步只 store 一次 + 只回放一次，
        # 原逐组件触发导致 N 个组件 → N 次重复 store（同一 batch 塞 N 份，buffer 被重复样本塞满，回放失效）
        # + N 次完整回放（N² 次组件级训练）。
        if hasattr(self, '_bb_store'):
            try:
                self._bb_store(batch, global_step)
            except Exception as e:  # noqa: BLE001
                _logger.warning("train_all_components_step 执行失败: %s", e)
        if hasattr(self, '_replay_tick'):
            try:
                self._replay_tick(global_step)
            except Exception as e:  # noqa: BLE001
                _logger.warning("train_all_components_step 执行失败: %s", e)
        try:
            results["coordination"] = self.coordinate_p430_step(batch, global_step)
        except Exception as e:  # noqa: BLE001
            _logger.error("[P430] 协调步失败: %s", str(e)[:100])
            results["coordination"] = {"error": str(e)[:100]}
        return results

    def coordinate_p430_step(self, batch: dict, global_step: int) -> Dict[str, Any]:
        """[P430] 全脑协调层：已注册的 P430 组件跨组件协作（零回归——未注册对应组件时返回空报告）。

        协作内容：
          1) A10 安全护栏：safety_constraint_head.check(batch) —— 训练步后校验组件输出合规
          2) A16 认知边界：confidence_marker.mark(输入特征) —— 打置信度/边界标记
          3) A5 涌现监控：emergence_predictor.predict(多源特征) —— 群体涌现度
          4) A3 统一 token：cross_modal_tokenizer.encode(batch) —— 跨模态统一表征（供下游）
        """
        coord: Dict[str, Any] = {"step": global_step}
        comps = getattr(self, "_trainable_components", {})

        sc = comps.get("safety_constraint_head")
        if sc is not None and hasattr(sc, "check"):
            try:
                coord["safety"] = sc.check(batch)
            except Exception as e:  # noqa: BLE001
                coord["safety"] = {"error": str(e)[:80]}

        cm = comps.get("confidence_marker")
        if cm is not None and hasattr(cm, "mark"):
            for key in ("visual_features", "audio_features", "brain_state"):
                x = batch.get(key)
                if x is not None:
                    try:
                        coord["confidence"] = cm.mark(x)
                        break
                    except Exception as e:  # noqa: BLE001
                        coord["confidence"] = {"error": str(e)[:80]}
                        break

        ep = comps.get("emergence_predictor")
        if ep is not None and hasattr(ep, "predict"):
            feats = [batch[k] for k in ("visual_features", "audio_features", "brain_state")
                     if batch.get(k) is not None]
            if len(feats) >= 2:
                try:
                    coord["emergence"] = float(ep.predict(feats).mean().item())
                except Exception as e:  # noqa: BLE001
                    coord["emergence"] = {"error": str(e)[:80]}

        ct = comps.get("cross_modal_tokenizer")
        if ct is not None and hasattr(ct, "encode"):
            try:
                tok = ct.encode(batch)
                coord["token_shape"] = None if tok is None else list(tok.shape)
            except Exception as e:  # noqa: BLE001
                coord["token_shape"] = {"error": str(e)[:80]}

        return coord
