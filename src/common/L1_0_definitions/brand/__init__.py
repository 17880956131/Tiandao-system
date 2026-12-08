# -*- coding: utf-8 -*-
"""品牌抽象层 — 架构-品牌分离原则的基础设施

[2026-07-31 阶段0] 引入品牌名单一来源 (Single Source of Truth)
- configs/common/brand/brand_config.yaml: 品牌信息配置（可切换）
- brand_resolver.py: 运行时读取 API

底层架构代码应使用中性名（如 WholeBrainSystem、IsolationLayer），
品牌展示名（如"天道"、"天牢"）由 brand_config.yaml 注入，可随用户/公司/国家切换。

用法:
    from common.L1_0_definitions.brand import BRAND, get_logger, get_c4_brand_name

    # 读取品牌信息
    print(BRAND.display_name)           # "天道"

    # 自动注入品牌前缀的日志器
    logger = get_logger("brain_soul")   # 等价于 getLogger("tiandao.brain_soul")

    # C4 系统中性名↔品牌名转换
    print(get_c4_brand_name("IsolationLayer"))  # "天牢"
"""

from common.L1_0_definitions.brand.brand_resolver import (
    BRAND,
    BrandConfig,
    get_logger,
    get_env_var,
    get_c4_brand_name,
    get_c4_arch_name,
    get_c4_brand_path,
    get_c4_system_by_role,
    list_c4_systems,
    reload_brand_config,
)

__all__ = [
    "BRAND",
    "BrandConfig",
    "get_logger",
    "get_env_var",
    "get_c4_brand_name",
    "get_c4_arch_name",
    "get_c4_brand_path",
    "get_c4_system_by_role",
    "list_c4_systems",
    "reload_brand_config",
]
