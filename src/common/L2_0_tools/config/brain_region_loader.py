# -*- coding: utf-8 -*-
"""
全脑区配置加载器 - P174

从 configs/model/brain_regions/*.yaml 配置文件自动实例化脑区组件，
注册到统一ComponentRegistry，供WholeBrainTrainingEngine发现和调度。

合规性：
- 总分结构：_index.yaml总索引 + 各脑区子配置
- 每个配置文件 <= 1000行，每行 <= 100字符
- 训练和推理配置在同一文件
- 禁止硬编码import和实例化
"""
from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, Optional, Type

from common.L1_0_definitions.strict_init import handle_init_error
import yaml

logger = logging.getLogger("BrainRegionConfigLoader")


from common.L2_0_tools.config.brain_region_bind_mixin import BrainRegionBindMixin
from common.L2_0_tools.config.brain_region_protocol_mixin import BrainRegionProtocolMixin

class BrainRegionConfigLoader(BrainRegionProtocolMixin, BrainRegionBindMixin):
    """全脑区配置加载器

    从 configs/model/brain_regions/ 目录加载所有脑区配置，
    自动实例化组件并注册到统一注册表。
    """

    def __init__(self, config_dir: Optional[str] = None):
        if config_dir is None:
            # 默认路径：项目根目录下的 configs/model/brain_regions
            # brain_region_loader.py 在 src/common/L2_0_tools/config/ 下，需向上5层
            project_root = os.path.dirname(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(
                            os.path.dirname(os.path.abspath(__file__))
                        )
                    )
                )
            )
            config_dir = os.path.join(project_root, "configs", "model", "brain_regions")
        self.config_dir = config_dir
        self._configs: Dict[str, Dict[str, Any]] = {}
        self._instances: Dict[str, Any] = {}
        # [P204] 全局输出目标映射表: output_target_name -> region_name
        # 由所有脑区 yaml 的 wiring.output_targets 构建，完全配置驱动，无硬编码
        self._output_target_map: Dict[str, str] = {}
        # [P421] 全脑循环配置统一管理表：region_name -> loop 配置快照
        # 由各脑区 yaml 的 params（loop_mode/adaptive_loops/max_loops 等）驱动，
        # 供统一训练引擎/调度识别"哪些脑区具备循环能力、用什么模式"
        self._loop_configs: Dict[str, Dict[str, Any]] = {}
        # [P459] 权威脑区注册表（registry.yaml）——统一 A/B 两套脑区命名
        self._region_registry: Dict[str, Any] = {}
        self._registry_errors: List[str] = []

    def _load_region_registry(self) -> Dict[str, Any]:
        """[P459] 加载权威脑区注册表 registry.yaml（唯一真源，P363）"""
        registry_path = os.path.join(self.config_dir, "registry.yaml")
        if not os.path.exists(registry_path):
            logger.warning("权威脑区注册表缺失: %s（不启用命名校验）", registry_path)
            return {}
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                self._region_registry = yaml.safe_load(f) or {}
            return self._region_registry
        except Exception as e:  # noqa: BLE001
            handle_init_error("brain_region_loader", e, logger=logger)
            logger.error("权威脑区注册表解析失败 %s: %s", registry_path, e)
            self._registry_errors.append(f"注册表解析失败: {e}")
            return {}

    def get_registry_errors(self) -> List[str]:
        """[P459] 获取注册表命名校验错误（供启动检查/一致性检查消费）"""
        return list(self._registry_errors)

    def load_all_configs(self) -> Dict[str, Dict[str, Any]]:
        """加载所有脑区配置文件（_index.yaml与registry.yaml除外）

        [P459] 启动时按权威注册表校验每个脑区文件名，未登记则记录错误。

        Returns:
            脑区名称 -> 配置字典 的映射
        """
        if not os.path.isdir(self.config_dir):
            logger.warning("脑区配置目录不存在: %s", self.config_dir)
            return {}

        # [P459] 加载权威注册表并取合法脑区名集合
        reg = self._load_region_registry()
        model_regions = set((reg.get("model_regions") or {}).keys())
        val_cfg = reg.get("validation") or {}
        unknown_mode = val_cfg.get("unknown_region", "error")
        do_validate = bool(val_cfg.get("enabled", True))

        for filename in sorted(os.listdir(self.config_dir)):
            if not filename.endswith(".yaml"):
                continue
            if filename.startswith("_"):
                continue  # 跳过 _index.yaml 等索引文件
            if filename in ("registry.yaml",):
                continue  # [P459] 注册表本身不是脑区

            filepath = os.path.join(self.config_dir, filename)
            region_name = filename.replace(".yaml", "")

            # [P459] 命名校验：脑区名必须登记在权威注册表
            if do_validate and model_regions and region_name not in model_regions:
                msg = f"脑区 '{region_name}'（{filename}）未登记到权威注册表 registry.yaml"
                if unknown_mode == "error":
                    self._registry_errors.append(msg)
                    logger.error("[P459] %s", msg)
                else:
                    logger.warning("[P459] ⚠ %s", msg)

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
                if config and "component" in config:
                    self._configs[region_name] = config
                    logger.debug("加载脑区配置: %s (%s)", region_name, filename)
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_region_loader", e, logger=logger)
                logger.error("加载脑区配置失败 %s: %s", filename, e)

        logger.info("共加载 %d 个脑区配置", len(self._configs))
        return self._configs

    def _import_class(self, python_path: str, class_name: str) -> Type:
        """动态导入类

        Args:
            python_path: 模块路径，如 common.L4_1_models.emotion.amygdala
            class_name: 类名，如 AmygdalaEmotionModule

        Returns:
            类对象
        """
        module = importlib.import_module(python_path)
        cls = getattr(module, class_name)
        return cls

    def instantiate_all(
        self,
        device: str = "cpu",
        overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """实例化所有脑区组件

        Args:
            device: 设备（cpu/xpu/cuda）
            overrides: 参数字典覆盖，{脑区名: {参数名: 值}}

        Returns:
            模块ID -> 组件实例 的映射
        """
        if not self._configs:
            self.load_all_configs()

        overrides = overrides or {}
        self._instances = {}

        # [P204] 第一步：构建全局 output_target -> region_name 映射表
        # 完全由 wiring.output_targets 配置驱动，无硬编码
        self._output_target_map.clear()
        for _rn, _cfg in self._configs.items():
            _outputs = _cfg.get("wiring", {}).get("output_targets", []) or []
            for _target in _outputs:
                if isinstance(_target, str):
                    self._output_target_map[_target] = _rn

        for region_name, config in self._configs.items():
            try:
                instance = self._instantiate_one(
                    region_name, config, device, overrides.get(region_name, {})
                )
                if instance is not None:
                    module_id = config["component"].get("module_id", region_name)
                    # [P204] 将 wiring 信息存入实例，供共享潜空间路由使用
                    instance._wiring_input_sources = list(
                        config.get("wiring", {}).get("input_sources", []) or []
                    )
                    instance._wiring_output_targets = list(
                        config.get("wiring", {}).get("output_targets", []) or []
                    )
                    self._instances[module_id] = instance
                    logger.info(
                        "实例化脑区组件: %s -> %s",
                        region_name,
                        module_id,
                    )
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_region_loader", e, logger=logger)
                import traceback as _tb
                _err_text = _tb.format_exc()
                logger.error("实例化脑区失败 %s: %s\n%s", region_name, e, _err_text[-800:])
                # [P721] 装配错误持久化：主日志每 boot 可能被清空，装配关键失败事件写持久文件（追加，不随 boot 重置）
                try:
                    _logp = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
                        "logs", "system", "assembly_errors.log")
                    os.makedirs(os.path.dirname(_logp), exist_ok=True)
                    with open(_logp, "a", encoding="utf-8") as _f:
                        _f.write("[%s] 脑区=%s 异常=%s\n%s\n" % (
                            __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
                            region_name, e, _err_text[-800:]))
                except Exception as _pe:  # noqa: BLE001 — L8
                    logger.debug("装配错误持久化失败: %s", _pe)

        logger.info("共实例化 %d 个脑区组件", len(self._instances))
        return self._instances

    def _instantiate_one(
        self,
        region_name: str,
        config: Dict[str, Any],
        device: str,
        param_overrides: Dict[str, Any],
    ) -> Optional[Any]:
        """实例化单个脑区组件

        Args:
            region_name: 脑区名称
            config: 配置字典
            device: 设备
            param_overrides: 参数覆盖

        Returns:
            组件实例，失败返回None
        """
        component_cfg = config.get("component", {})
        python_path = component_cfg.get("python_path")
        class_name = component_cfg.get("class_name")

        if not python_path or not class_name:
            logger.warning("脑区 %s 缺少类路径或类名", region_name)
            return None

        # 合并参数：配置默认参数 + 覆盖参数
        params = dict(config.get("params", {}))
        params.update(param_overrides)

        # 动态导入并实例化
        cls = self._import_class(python_path, class_name)
        instance = cls(**params)

        # 移动到设备（如果组件有to方法）
        target_device = config.get("inference", {}).get("device", device)
        if hasattr(instance, "to") and target_device != "cpu":
            try:
                instance = instance.to(target_device)
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_region_loader", e, logger=logger)
                logger.warning("脑区 %s 移动到设备失败: %s", region_name, e)

        # [P204] 提前注入 wiring 信息，供 _bind_shared_latent 使用
        instance._wiring_input_sources = list(
            config.get("wiring", {}).get("input_sources", []) or []
        )
        instance._wiring_output_targets = list(
            config.get("wiring", {}).get("output_targets", []) or []
        )

        # P204: 统一补齐 TrainableComponent 协议缺失的方法
        # 多数脑区实现了 train_step/get_trainable_params/get_component_name
        # 但缺 get_default_train_config，导致 is_trainable_component 检查不通过
        self._ensure_trainable_component_protocol(instance, region_name)

        # [P421] 循环配置统一管理：从 params 提取循环相关配置并打标（配置驱动，不破坏无循环脑区）
        self._apply_loop_management(instance, region_name, config)

        return instance

    # [P421] 全脑循环配置统一管理（扩散全脑第一步：装配能力全脑可用 + 配置规范统一）
    def _apply_loop_management(self, instance: Any, region_name: str, config: Dict[str, Any]) -> None:
        """从脑区 yaml 的 params 提取循环配置，打标到实例并登记到统一管理表

        设计（P421-4 扩散全脑）：
        - 语言区已验证的循环三件套（loop_mode/adaptive_loops/max_loops + dim_extension）定为脑区级配置规范
        - 各脑区 yaml 的 params 里出现这些键 → 自动登记；没有 → 记为无循环配置（不装配、不破坏）
        - 实例具备循环接口（有 _loop_mode 属性）→ loop_capable=True，供统一训练引擎识别
        - 非标准 Transformer 脑区（vision/auditory/world_model 等）自然跳过，待各脑区架构支持循环后再配置
        """
        params = config.get("params", {}) or {}
        loop_keys = {
            "loop_mode", "adaptive_loops", "max_loops",
            "source_num_layers", "dim_extension_enabled",
            "dim_extension_threshold", "max_d_model",
        }
        present = {k: params[k] for k in loop_keys if k in params}
        # [P421] 循环接口判定：实例有循环属性（loop_mode/_loop_mode）或注入器绑定方法即具备循环能力
        loop_capable = (
            hasattr(instance, "loop_mode")
            or hasattr(instance, "_loop_mode")
            or hasattr(instance, "bind_loop_weight_injector")
        )
        snap = {
            "region": region_name,
            "loop_config": present,
            "loop_capable": loop_capable,
            "configured": bool(present),
        }
        self._loop_configs[region_name] = snap
        if hasattr(instance, "_loop_config"):
            try:
                instance._loop_config = snap
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_region_loader", e, logger=logger)
                logger.warning("_apply_loop_management 操作失败: %s", e)
        if present:
            logger.info("[P421] 脑区 %s 已登记循环配置: %s", region_name, present)

    def get_loop_configs(self) -> Dict[str, Dict[str, Any]]:
        """[P421] 获取全脑循环配置统一管理表

        Returns:
            region_name -> {region, loop_config, loop_capable, configured}
        """
        return dict(self._loop_configs)

    def get_loop_regions(self) -> Dict[str, Dict[str, Any]]:
        """[P421] 仅返回已配置循环的脑区（统一管理入口）

        Returns:
            region_name -> loop 配置快照（configured=True 的脑区）
        """
        return {r: s for r, s in self._loop_configs.items() if s.get("configured")}

    # [P168] 协议适配组已提取到 brain_region_protocol_mixin.py

    # [P168] 绑定方法组已提取到 brain_region_bind_mixin.py

    def register_all(self, registry: Any) -> int:
        """将所有实例注册到统一ComponentRegistry

        Args:
            registry: ComponentRegistry实例（支持register(component)）

        Returns:
            成功注册的组件数量
        """
        registered = 0
        for module_id, instance in self._instances.items():
            try:
                # 检查是否已注册
                if hasattr(registry, "get") and registry.get(module_id) is not None:
                    logger.debug("组件已注册，跳过: %s", module_id)
                    continue
                # P204: 优先用 register_instance（接受实例对象）；
                # 若 registry 不支持则回退到 register
                if hasattr(registry, "register_instance"):
                    registry.register_instance(instance, name=module_id)
                else:
                    registry.register(instance)
                registered += 1
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_region_loader", e, logger=logger)
                logger.warning("注册组件失败 %s: %s", module_id, e)

        logger.info("共注册 %d 个组件到统一注册表", registered)
        return registered

    def get_instances(self) -> Dict[str, Any]:
        """获取所有已实例化的组件

        Returns:
            模块ID -> 组件实例 的映射
        """
        return dict(self._instances)

    def get_instance(self, module_id: str) -> Optional[Any]:
        """根据模块ID获取组件实例

        Args:
            module_id: 模块ID

        Returns:
            组件实例，不存在返回None
        """
        return self._instances.get(module_id)

    def get_config(self, region_name: str) -> Optional[Dict[str, Any]]:
        """获取脑区配置

        Args:
            region_name: 脑区名称

        Returns:
            配置字典，不存在返回None
        """
        return self._configs.get(region_name)

    def get_all_configs(self) -> Dict[str, Dict[str, Any]]:
        """获取所有脑区配置"""
        return dict(self._configs)


def load_and_instantiate_brain_regions(
    device: str = "cpu",
    config_dir: Optional[str] = None,
    registry: Any = None,
    overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> BrainRegionConfigLoader:
    """便捷函数：加载配置、实例化组件、注册到注册表

    Args:
        device: 设备
        config_dir: 配置目录（默认自动检测）
        registry: 统一ComponentRegistry实例
        overrides: 参数字典覆盖

    Returns:
        BrainRegionConfigLoader实例（可通过get_instances()获取所有组件）
    """
    loader = BrainRegionConfigLoader(config_dir)
    loader.load_all_configs()
    loader.instantiate_all(device=device, overrides=overrides)

    if registry is not None:
        loader.register_all(registry)

    return loader




