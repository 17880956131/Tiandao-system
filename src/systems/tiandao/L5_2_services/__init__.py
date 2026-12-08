# -*- coding: utf-8 -*-
"""
tiandao.L5_2_services 薄壳重导出层 (配置驱动 v4)

通用服务组件已迁移到 common.L5_2_services。
本文件保留兼容入口，禁止在此添加新逻辑。

配置驱动改造 (2026-07-09):
  - 映射表已下沉到 configs/common/registries/alias_registry.yaml 的 l5_2_services_thin_map 段
  - 新增/删除映射改 yaml 即可，本文件零改动
  - v4 (批次 C): fallback 已清空，yaml 为唯一真相源
  - v3: 通用逻辑下沉到 common.L2_0_tools.importer.thin_shell

迁移记录 (2026-07-06)：
  - core, hardware, orchestrators, sensor 迁移到 common.L5_2_services
"""
from __future__ import annotations

from common.L2_0_tools.importer.thin_shell import setup_thin_shell


_FALLBACK_THIN_MAP: dict = {}  # v4 (批次 C): yaml 唯一真相源


_THIN_MAP = setup_thin_shell(
    yaml_key="l5_2_services_thin_map",
    fallback_map=_FALLBACK_THIN_MAP,
    here_file=__file__,
    module_globals=globals(),
)
