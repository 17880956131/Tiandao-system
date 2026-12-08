# -*- coding: utf-8 -*-
"""
Singleton & LazyModuleLoader 基类（L2层：工具层）

从L3_0_base.base.singleton.singleton下沉而来：
- 解决代码库中分散的单例模式变体（30+ 文件）和
- __getattr__ 懒加载模式（18 文件）。

用法:
    # 单例元类
    class MyService(metaclass=SingletonMeta):
        def __init__(self):
            self.ready = True

    # 单例基类
    class MyService(BaseSingleton):
        def _on_init(self):
            self.ready = True

    # 懒加载模块
    get_mod = LazyModuleLoader()(__name__)
    CognitiveCore = get_mod("tiandao.L4_1_models.cognitive.cognitive_core")
"""

from __future__ import annotations

import importlib
import logging
import threading
from typing import Any, Callable, Dict, Optional, Type, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class SingletonMeta(type):
    """
    单例元类 — 适用场景：类实例只创建一次

    用法:
        class MyService(metaclass=SingletonMeta):
            ...
        a = MyService()
        b = MyService()
        assert a is b
    """

    _instances: Dict[type, Any] = {}
    _lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            with cls._lock:
                if cls not in cls._instances:
                    cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class BaseSingleton:
    """
    单例基类（不使用元类）— 通过 __new__ 实现

    不影响类继承链，子类仍可自由选择其他元类。

    用法:
        class MyService(BaseSingleton):
            def _on_init(self):
                self.counter = 0
    """

    _instance: Optional[BaseSingleton] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    obj = super().__new__(cls)
                    obj._initialized = False
                    cls._instance = obj
        return cls._instance

    def __init__(self, *args, **kwargs):
        if self._initialized:
            return
        self._on_init(*args, **kwargs)
        self._initialized = True

    def _on_init(self, *args, **kwargs) -> None:
        """子类重写：初始化逻辑（只执行一次）"""
        pass

    @classmethod
    def get_instance(cls: Type[T], *args, **kwargs) -> Optional[T]:
        """获取单例实例（auto-create 如果不存在）"""
        if cls._instance is None:
            try:
                return cls(*args, **kwargs)
            except Exception as e:
                logger.exception("Singleton %s 初始化失败: %s", cls.__name__, e)
                return None
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """重置单例（仅用于测试）"""
        cls._instance = None


class LazyModuleLoader:
    """
    延迟模块加载器 — 解决 18 个文件中重复的 __getattr__ 懒加载代码

    用法（模块级）:
        loader = LazyModuleLoader()
        def __getattr__(name):
            return loader(name)

    用法（类级）:
        class MyClass:
            def __getattr__(self, name):
                return self._loader(name)
    """

    def __init__(self, package_hint: Optional[str] = None):
        self._package_hint = package_hint
        self._cache: Dict[str, Any] = {}

    def __call__(self, name: str) -> Any:
        """
        按名称加载并缓存模块或属性

        先尝试作为子模块导入，再尝试从缓存属性获取。
        """
        if name in self._cache:
            return self._cache[name]

        if name.startswith("_"):
            raise AttributeError(name)

        # 尝试作为子模块导入
        if self._package_hint:
            module_path = f"{self._package_hint}.{name}"
            try:
                module = importlib.import_module(module_path)
                self._cache[name] = module
                return module
            except ImportError as e:
                logger.debug("__call__ 操作失败: %s", e)

        raise AttributeError(f"Unknown attribute: {name}")

    def preload(self, module_path: str, alias: Optional[str] = None) -> None:
        """预加载模块到缓存"""
        try:
            module = importlib.import_module(module_path)
            key = alias or module_path.rsplit(".", 1)[-1]
            self._cache[key] = module
        except ImportError as e:
            logger.debug("预加载失败 %s: %s", module_path, e)

    @staticmethod
    def submodule_getattr(package_name: str, name: str) -> Any:
        """
        PEP 562 __init__.py 子模块懒加载标准实现

        用法（在 __init__.py 中替换手写的 __getattr__）:
            from common.L2_0_tools.tools_core.singleton import LazyModuleLoader
            def __getattr__(name):
                return LazyModuleLoader.submodule_getattr(__name__, name)
        """
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return importlib.import_module(f"{package_name}.{name}")
        except ImportError:
            raise AttributeError(
                f"module {package_name!r} has no attribute {name!r}"
            )

    def clear(self) -> None:
        """清除缓存"""
        self._cache.clear()
