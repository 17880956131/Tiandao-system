# -*- coding: utf-8 -*-
"""
变体统一工厂基类 — 根治硬编码变体接线

架构定位: L3 基类层
功能: 通过配置名动态创建变体实例，禁止直接 import variants 子模块

使用模式:
    # ❌ 禁止: 硬编码变体选择
    from common.L4_1_models.transformer.variants.hermes import HermesTransformer

    # ✅ 正确: 配置驱动
    from common.L4_1_models.transformer import TransformerFactory
    model = TransformerFactory.create("hermes_transformer", config={...})

设计原则:
    1. 每个 L4 模块提供一个 *_Factory 类，继承 VariantFactoryBase
    2. 工厂通过 cognitive_matrix_assembly.yaml 注册变体
    3. 调用方只 import 工厂，不 import 具体变体
    4. 新增变体只需: 写文件 → 注册配置 → 完成 (零代码修改)
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional, Type, Callable
from abc import ABC, abstractmethod
from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger("variant_factory")


class VariantFactoryBase(ABC):
    """变体统一工厂基类

    子类只需实现 _discover_variants() 返回 {name: (class_path, class_name)}
    或手动通过 register() 注册。
    """

    def __init__(self, registry: Optional[Any] = None):
        self._variants: Dict[str, Dict[str, Any]] = {}
        self._registry = registry
        self._discover_variants()

    # ------------------------------------------------------------------
    # 注册接口
    # ------------------------------------------------------------------
    def register(
        self,
        name: str,
        cls: Optional[Type] = None,
        class_path: str = "",
        class_name: str = "",
        default_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """注册一个变体到工厂

        Parameters
        ----------
        name : str
            变体唯一标识名（配置中使用）
        cls : Type, optional
            直接传入类对象（推荐，免反射）
        class_path : str
            模块路径（如 common.L4_1_models.transformer.variants.hermes）
        class_name : str
            类名（如 HermesTransformer）
        default_config : dict
            该变体的默认配置参数
        """
        if name in self._variants:
            _logger.warning("变体 '%s' 重复注册，覆盖旧值", name)
        self._variants[name] = {
            "cls": cls,
            "class_path": class_path,
            "class_name": class_name,
            "default_config": default_config or {},
        }

    def unregister(self, name: str) -> None:
        self._variants.pop(name, None)

    # ------------------------------------------------------------------
    # 创建接口
    # ------------------------------------------------------------------
    def create(self, name: str, **kwargs) -> Any:
        """根据变体名创建实例

        Parameters
        ----------
        name : str
            注册的变体名
        **kwargs
            传给类构造函数的参数（覆盖 default_config）

        Returns
        -------
        instance : Any
            变体实例

        Raises
        ------
        KeyError
            变体名未注册
        ImportError
            反射加载类失败
        """
        info = self._variants.get(name)
        if info is None:
            raise KeyError(
                f"变体 '{name}' 未注册。可用变体: {list(self._variants.keys())}"
            )

        # 合并配置
        config = dict(info.get("default_config", {}))
        config.update(kwargs)

        # 获取类
        cls = info.get("cls")
        if cls is None:
            cls = self._resolve_class(info["class_path"], info["class_name"])
            info["cls"] = cls  # 缓存

        return cls(**config)

    def get_class(self, name: str) -> Type:
        """获取变体类（不实例化）"""
        info = self._variants.get(name)
        if info is None:
            raise KeyError(f"变体 '{name}' 未注册")
        cls = info.get("cls")
        if cls is None:
            cls = self._resolve_class(info["class_path"], info["class_name"])
            info["cls"] = cls
        return cls

    def list_variants(self) -> Dict[str, Dict[str, Any]]:
        """列出所有已注册变体"""
        return {
            k: {sk: sv for sk, sv in v.items() if sk != "cls"}
            for k, v in self._variants.items()
        }

    # ------------------------------------------------------------------
    # 从配置批量加载
    # ------------------------------------------------------------------
    def load_from_assembly(self, component_group: str) -> int:
        """从 cognitive_matrix_assembly.yaml 加载指定组件组的变体

        Parameters
        ----------
        component_group : str
            组件组名，如 "transformer_variants"

        Returns
        -------
        count : int
            成功加载的变体数
        """
        config_path = None
        # P327 路由优先：优先经配置路由解析装配配置
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("cognitive_matrix_assembly", required=False)
            if _routed:
                config_path = _routed
        except Exception as e:  # noqa: BLE001
            handle_init_error("variant_factory", e, logger=_logger)
            _logger.debug("load_from_assembly 操作失败: %s", e)
        if config_path is None:
            try:
                from common.L2_0_tools.path.manager import PathManager
                pm = PathManager()
                config_path = str(pm.get_configs_dir() / "cognitive_matrix_assembly.yaml")
            except Exception as e:  # noqa: BLE001
                handle_init_error("variant_factory", e, logger=_logger)
                _logger.warning("PathManager 不可用，跳过 assembly 加载")
                return 0

        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                assembly = yaml.safe_load(f)
        except Exception as e:  # noqa: BLE001
            handle_init_error("variant_factory", e, logger=_logger)
            _logger.warning("加载 assembly 失败: %s", e)
            return 0

        count = 0
        for region, data in (assembly.get("cognitive_regions", {}) or {}).items():
            components = (data.get("components", {}) or {})
            for comp_name, comp in components.items():
                tags = comp.get("tags", [])
                if component_group in tags or comp.get("group") == component_group:
                    cp = comp.get("class_path", "")
                    cn = comp.get("class_name", "")
                    if cp and cn:
                        self.register(
                            name=comp_name,
                            class_path=cp,
                            class_name=cn,
                            default_config=comp.get("default_config", {}),
                        )
                        count += 1

        _logger.info("从 assembly 加载 %d 个 '%s' 变体", count, component_group)
        return count

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _resolve_class(self, class_path: str, class_name: str) -> Type:
        import importlib
        mod = importlib.import_module(class_path)
        return getattr(mod, class_name)

    @abstractmethod
    def _discover_variants(self) -> None:
        """子类实现：自动发现本模块的变体并注册

        推荐实现方式:
        1. 扫描 variants/ 子目录
        2. 从 assembly 加载
        3. 硬编码注册（最小化）
        """
        pass


class AutoDiscoverVariantFactory(VariantFactoryBase):
    """自动扫描 variants/ 子目录发现变体的工厂

    适用于变体文件遵循命名规范的模块。
    要求变体文件中定义与文件名对应的类名（驼峰命名）。
    """

    def __init__(
        self,
        package_name: str,
        variants_package: str = "variants",
        registry: Optional[Any] = None,
    ):
        self._package = package_name
        self._variants_pkg = f"{package_name}.{variants_package}"
        super().__init__(registry=registry)

    def _discover_variants(self) -> None:
        """自动扫描 variants/ 目录下的所有模块"""
        try:
            import importlib, pkgutil, inspect
            pkg = importlib.import_module(self._variants_pkg)
            for _, mod_name, is_pkg in pkgutil.iter_modules(pkg.__path__):
                if is_pkg or mod_name.startswith("_"):
                    continue
                full_mod = f"{self._variants_pkg}.{mod_name}"
                try:
                    mod = importlib.import_module(full_mod)
                    for name, obj in inspect.getmembers(mod, inspect.isclass):
                        # 排除内置类和私有类
                        if name.startswith("_") or obj.__module__ != full_mod:
                            continue
                        variant_name = self._to_snake(name)
                        self.register(
                            name=variant_name,
                            cls=obj,
                            class_path=full_mod,
                            class_name=name,
                        )
                except Exception as e:  # noqa: BLE001
                    handle_init_error("variant_factory", e, logger=_logger)
                    _logger.warning("扫描变体 %s 失败: %s", full_mod, e)
        except Exception as e:  # noqa: BLE001
            handle_init_error("variant_factory", e, logger=_logger)
            _logger.warning("自动发现变体失败（工厂空注册风险）: %s", e)

    @staticmethod
    def _to_snake(name: str) -> str:
        import re
        s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
