# -*- coding: utf-8 -*-
"""
tiandao.L5_0_core 薄壳重导出层 (配置驱动 v3)

通用核心组件已迁移到 common.L5_0_core。
本文件保留兼容入口，禁止在此添加新逻辑。

配置驱动改造 (2026-07-08):
  - 映射表已下沉到 configs/common/registries/alias_registry.yaml 的 l5_0_core_thin_map 段
  - 新增/删除映射改 yaml 即可，本文件零改动
  - 加载失败时软失败回退到极简硬编码基线（禁止崩溃）
  - v3: 通用逻辑下沉到 common.L2_0_tools.importer.thin_shell

迁移记录 (2026-07-06)：
  - annotation, audio, camera, cognitive, kg, memory, permissions,
    security, video, vision 全部迁移到 common.L5_0_core
"""
from __future__ import annotations

from common.L2_0_tools.importer.thin_shell import setup_thin_shell


# v4 (2026-07-09 · 批次 C): fallback 已清空，yaml 为唯一真相源。
# 如 alias_registry.yaml 加载失败，setup_thin_shell 将返回空 dict（软降级）。
_FALLBACK_THIN_MAP: dict = {}


_THIN_MAP = setup_thin_shell(
    yaml_key="l5_0_core_thin_map",
    fallback_map=_FALLBACK_THIN_MAP,
    here_file=__file__,
    module_globals=globals(),
)
