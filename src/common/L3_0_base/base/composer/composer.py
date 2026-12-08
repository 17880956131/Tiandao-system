# -*- coding: utf-8 -*-
"""
模块组合器 - 标准化的基类组合工具

提供统一的模块组合方式，避免重复的基类组合代码。
"""

from typing import Type, List, Any, Dict
import logging

from ..module.module import BaseModule
from ..mixin.mixin import ModuleMixin


class ModuleComposer:
    """模块组合器

    用于标准化基类组合，避免重复的继承代码。

    用法:
        # 创建一个组合了 BaseStage + CacheMixin + LoggingMixin 的类
        MyComposedClass = ModuleComposer.compose(
            base=BaseStage,
            mixins=[CacheMixin, LoggingMixin],
            name="MyComposedStage"
        )
    """

    _logger = logging.getLogger("ModuleComposer")
    _composed_cache: Dict[str, Type] = {}

    @classmethod
    def compose(cls, base: Type[BaseModule],
                mixins: List[Type[ModuleMixin]],
                name: str = None) -> Type[BaseModule]:
        """组合基类和 Mixin 生成新类

        Args:
            base: 基类（必须是 BaseModule 的子类）
            mixins: Mixin 列表（按 MRO 顺序，从左到右优先级递减）
            name: 生成类的名称

        Returns:
            组合后的新类
        """
        cache_key = cls._make_cache_key(base, mixins, name)
        if cache_key in cls._composed_cache:
            return cls._composed_cache[cache_key]

        if not issubclass(base, BaseModule):
            raise TypeError(
                f"base 必须是 BaseModule 的子类，当前是 {base.__name__}")

        for mixin in mixins:
            if not issubclass(mixin, ModuleMixin):
                cls._logger.warning(
                    "Mixin %s 未继承 ModuleMixin，可能不兼容",
                    mixin.__name__)

        class_name = name or cls._default_name(base, mixins)

        bases = tuple(mixins + [base])
        composed_cls = type(class_name, bases, {})

        cls._composed_cache[cache_key] = composed_cls
        cls._logger.debug("创建组合类: %s (基类: %s, Mixin: %s)",
                          class_name, base.__name__,
                          [m.__name__ for m in mixins])

        return composed_cls

    @classmethod
    def _make_cache_key(cls, base: Type, mixins: List[Type],
                        name: str = None) -> str:
        mixin_names = "+".join(sorted(m.__name__ for m in mixins))
        return f"{name or base.__name__}:{base.__name__}:{mixin_names}"

    @classmethod
    def _default_name(cls, base: Type, mixins: List[Type]) -> str:
        mixin_part = "".join(m.__name__.replace("Mixin", "") for m in mixins)
        return f"{mixin_part}{base.__name__}"

    @classmethod
    def get_composed_count(cls) -> int:
        return len(cls._composed_cache)

    @classmethod
    def clear_cache(cls):
        cls._composed_cache.clear()
