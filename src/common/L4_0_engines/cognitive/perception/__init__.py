# -*- coding: utf-8 -*-
"""感知模块

子模块:
  - adapters/    — 感知适配器 (系统适配器 / 管道 / 视觉适配器)
  - loops/       — 感知循环 (认知闭环 / 听觉循环)
  - video/       — 视频理解

根目录文件:
  - base_perception.py    — 感知器抽象基类
  - temporal_perception.py — 时序感知层
  - fire_source.py        — 火源检测
  - modes.py              — 感知模式
  - sensory_cache.py      — 感知缓存
  - subscription.py       — 感知订阅管理
"""

# 懒加载聚合子模块接口
def __getattr__(name):
    if name == "adapters":
        from . import adapters
        return adapters
    if name == "loops":
        from . import loops
        return loops
    if name == "BasePerception":
        from .base_perception import BasePerception
        return BasePerception
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["adapters", "loops", "BasePerception"]
