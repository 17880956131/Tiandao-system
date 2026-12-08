# -*- coding: utf-8 -*-
"""
whole_brain_system.L5_1_system 薄壳重导出层 (配置驱动 v3)

通用系统组件已迁移到 common.L5_1_system。
tiandao_system.py 和 system_manager.py 保留在本地（系统入口）。
本文件保留兼容入口，禁止在此添加新逻辑。

配置驱动改造 (2026-07-09):
  - 映射表已下沉到 configs/common/registries/alias_registry.yaml 的 l5_1_system_thin_map 段
  - 新增/删除映射改 yaml 即可，本文件零改动
  - 加载失败时软失败回退到极简硬编码基线（禁止崩溃）
  - v3: 通用逻辑下沉到 common.L2_0_tools.importer.thin_shell

迁移记录 (2026-07-06)：
  - config, core, initializer, orchestrator, resilience, router 迁移到 common.L5_1_system
"""
from __future__ import annotations

from common.L2_0_tools.importer.thin_shell import setup_thin_shell


_FALLBACK_THIN_MAP: dict = {}  # v4 (批次 C): yaml 唯一真相源


_THIN_MAP = setup_thin_shell(
    yaml_key="l5_1_system_thin_map",
    fallback_map=_FALLBACK_THIN_MAP,
    here_file=__file__,
    module_globals=globals(),
)
