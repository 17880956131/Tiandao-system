# -*- coding: utf-8 -*-
"""天道 (Tiandao) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.whole_brain_system (arch_name: WholeBrainSystem)

底层代码应使用中性名:
    from systems.whole_brain_system import TiandaoSystem  # 过渡期仍用品牌类名
    from systems.whole_brain_system import get_version, MID
    from systems.whole_brain_system import loop, kg_builder  # 动态稳定入口

注意: whole_brain_system 包使用 __getattr__ 动态加载稳定入口(loop/kg_builder 等),
      访问这些属性时会触发动态加载。本薄壳不显式 re-export 动态属性,
      让调用方按需触发(与直接使用 systems.whole_brain_system 行为一致)。

过渡期保留: 阶段6 将移除本薄壳,届时底层代码直接使用中性名。
"""
# re-export 中性层模块级常量(静态,不触发 __getattr__)
from systems.whole_brain_system import (  # noqa: F401
    ACTIVE_VERSION,
    __author__,
    __version__,
    __short_version__,
    __codename__,
    __all__,
)

# re-export 中性层的 __getattr__ 机制(透传动态属性访问)
# 调用方访问 systems.tiandao.loop 时,会触发下方 __getattr__,
# 转发到 systems.whole_brain_system.__getattr__,按需动态加载
import systems.whole_brain_system as _whole_brain_system


def __getattr__(name: str):
    """透传动态属性访问到中性层 systems.whole_brain_system

    whole_brain_system 包使用 __getattr__ 机制按需加载稳定入口(loop/kg_builder 等),
    本薄壳透传该机制,确保 from systems.tiandao import loop 等价于
    from systems.whole_brain_system import loop。
    """
    if hasattr(_whole_brain_system, name):
        return getattr(_whole_brain_system, name)
    raise AttributeError(
        f"'systems.tiandao' (re-export of 'systems.whole_brain_system') "
        f"has no attribute '{name}'"
    )
