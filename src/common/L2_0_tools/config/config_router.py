# -*- coding: utf-8 -*-
"""
配置路由服务 — 统一配置文件寻址（L2层：工具层）

解决问题：代码里硬编码配置文件路径（和硬编码组件路径是同一个问题）
设计思路：代码只问"我要某某配置"，路由层负责找文件在哪

从L3_0_base.config.config_router下沉而来。

使用方式：
    from common.L2_0_tools.config.config_router import get_config_path

    # 不要写死路径！
    # config_path = "configs/common/weights/weight_hot_switch.yaml"  # ❌ 硬编码

    # 这样写：
    config_path = get_config_path("weight_hot_switch")  # ✅ 路由查询

    with open(config_path, "r") as f:
        ...
"""
from __future__ import annotations

import os
from typing import Optional, Dict

from common.L1_0_definitions.strict_init import handle_init_error

# 项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))

# ============================================
# 配置路由表（所有配置文件的"黄页"）
# ============================================
# key = 配置名（代码里用这个查）
# value = 相对项目根的路径
# ============================================
# 配置路由表（从 YAML 文件加载，不再硬编码）
# ============================================
# 原来的硬编码路由表已迁移到：
#   configs/common/routes.yaml — 共享层的路由表
#   configs/model/routes.yaml — 模型的路由表
#   configs/systems/routes.yaml — 系统的路由表
#   configs/services/routes.yaml — 服务层的路由表
#
# 现在路由表从这些 YAML 文件加载，不用硬编码在 Python 代码里面！
# 这样改路由表不用改代码，只改 YAML 文件就行！

_CONFIG_ROUTES: Dict[str, str] = {}


# ============================================
# 自动扫描：递归加载 configs/ 目录下所有配置文件
# ============================================
# PXXX 事故修复：原来路由表是硬编码的，只注册了几百个
# 但 configs/ 目录下有 232 个配置文件，24,302 个组件
# 大部分配置文件根本没被读取，所以大部分组件都在睡觉
# 修复：加自动扫描，递归读取 configs/ 目录下所有 .yaml 文件
#
# [P363 根治 2026-10-07] 自动扫描算法 v2（确定性 + 命名空间治理）
#   1. 冲突确定性：同名短名按「目录深度浅 > 路径字典序」固定解析，
#      消除 os.walk 遍历顺序导致的解析不确定性——原实现下同一短名
#      在不同环境可能命中不同文件（"配置反复失效"的潜在根因之一）。
#   2. 排除规则：_legacy/_archive/_generated 等前缀目录不注册
#      （与 ci_health_check.py 覆盖缺口检查口径一致）。
#   3. 短名准入：module_registry 分片（组件登记数据）只注册长名不注册短名，
#      避免 248 个登记分片污染命名空间；代码确查的分片短名走白名单。
#   4. routes.yaml 自身不注册短名（路由表文件非业务配置，短名 routes 无意义）。
_scanned_configs = False
_SCAN_EXCLUDED_PREFIXES = ("_legacy/", "_archive/", "_generated/", "_draft/", "_deprecated/")
_SHORT_NAME_SKIP_DIRS = ("module_registry/",)
# 代码确查 module_registry 分片短名白名单（AST 审计 2026-10-07：
#   whole_brain_system_init.py:162 load_yaml_config("operator_registry")）
_SHORT_NAME_ALLOWLIST = {"operator_registry"}


def _load_routes_from_yaml():
    """从四个 routes.yaml 文件加载路由表（配置化路由）"""
    import yaml
    
    routes_files = [
        "configs/common/routes.yaml",
        "configs/model/routes.yaml",
        "configs/systems/routes.yaml",
        "configs/services/routes.yaml",
        "configs/other/routes.yaml",
    ]
    
    loaded_count = 0
    for rel_path in routes_files:
        abs_path = os.path.join(_PROJECT_ROOT, rel_path)
        if not os.path.exists(abs_path):
            continue
        
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            
            routes = data.get("routes", {})
            for name, path in routes.items():
                if name not in _CONFIG_ROUTES:
                    _CONFIG_ROUTES[name] = path
                    loaded_count += 1
        except Exception as e:  # noqa: BLE001
            handle_init_error("config_router", e)
            try:
                import logging
                logger = logging.getLogger("config_router")
                logger.warning(f"加载路由表文件失败: {abs_path}, 错误: {e}")
            except Exception as e2:  # noqa: BLE001
                handle_init_error("config_router", e2)
                logger.debug("_load_routes_from_yaml 操作失败: %s", e2)
    
    try:
        import logging
        logger = logging.getLogger("config_router")
        logger.info(f"[路由表加载] 从 YAML 文件加载了 {loaded_count} 个配置路由")
    except Exception as e:  # noqa: BLE001
        handle_init_error("config_router", e)
        logger.debug("_load_routes_from_yaml 操作失败: %s", e)


def _auto_scan_configs():
    """自动扫描 configs/ 目录下所有 .yaml 文件，注册到路由表（v2 确定性版）"""
    global _scanned_configs
    if _scanned_configs:
        return

    configs_dir = os.path.join(_PROJECT_ROOT, "configs")
    if not os.path.exists(configs_dir):
        _scanned_configs = True
        return

    # 第一步：先从五个 routes.yaml 文件加载路由表（显式注册优先）
    _load_routes_from_yaml()

    # 第二步：收集全部候选（两阶段——先收集后解析，避免遍历顺序影响冲突裁决）
    short_candidates = {}  # short_name -> list[rel_path]
    long_count = 0
    for root, dirs, files in os.walk(configs_dir):
        for file in files:
            if not (file.endswith(".yaml") or file.endswith(".yml")):
                continue
            abs_path = os.path.join(root, file)
            rel_path = os.path.relpath(abs_path, _PROJECT_ROOT).replace("\\", "/")

            # 排除前缀目录（_legacy/_archive/_generated 等，rel_path 以 configs/ 开头）
            if rel_path.startswith(tuple("configs/" + p for p in _SCAN_EXCLUDED_PREFIXES)):
                continue

            # 长名全注册（目录路径唯一，无冲突面）
            rel_no_ext = rel_path.replace("configs/", "").replace(".yaml", "").replace(".yml", "")
            long_name = rel_no_ext.replace("/", "_").replace("\\", "_")
            if long_name not in _CONFIG_ROUTES:
                _CONFIG_ROUTES[long_name] = rel_path
                long_count += 1

            # 短名准入：仅业务配置层；module_registry 分片跳过（白名单除外）
            short_name = os.path.splitext(file)[0]
            if not short_name:
                continue
            if short_name == "routes":
                continue  # 路由表文件自身，非业务配置
            if "module_registry/" in rel_path and short_name not in _SHORT_NAME_ALLOWLIST:
                continue
            short_candidates.setdefault(short_name, []).append(rel_path)

    # 第三阶段：短名冲突确定性解析
    # 优先级：目录深度浅（更可能是业务顶层文件）> 路径字典序（固定，与遍历顺序无关）
    short_count = 0
    conflict_count = 0
    for short_name, candidates in short_candidates.items():
        if short_name in _CONFIG_ROUTES:
            continue  # routes.yaml 显式注册优先
        if len(candidates) == 1:
            _CONFIG_ROUTES[short_name] = candidates[0]
            short_count += 1
            continue
        # 冲突：确定性选优（深度浅 > 字典序），并记录日志便于发现意外冲突
        conflict_count += 1
        best = min(candidates, key=lambda rel: (rel.count("/"), rel))
        _CONFIG_ROUTES[short_name] = best
        try:
            import logging
            logger = logging.getLogger("config_router")
            logger.warning(f"[自动扫描v2] 短名 '{short_name}' 冲突，确定性解析为 {best}"
                          f"（候选 {len(candidates)} 个：{candidates}）")
        except Exception as e:  # noqa: BLE001
            handle_init_error("config_router", e)
            logger.debug("_auto_scan_configs 操作失败: %s", e)

    _scanned_configs = True
    try:
        import logging
        logger = logging.getLogger("config_router")
        logger.info(f"[自动扫描v2] 新增长名 {long_count} 个、短名 {short_count} 个，"
                    f"冲突确定性解析 {conflict_count} 个，总计 {len(_CONFIG_ROUTES)} 个配置")
    except Exception as e:  # noqa: BLE001
        handle_init_error("config_router", e)
        logger.debug("_auto_scan_configs 操作失败: %s", e)


# 模块加载时自动扫描
_auto_scan_configs()


def rescan_routes() -> int:
    """[P363 根治 2026-10-07] 路由热同步入口：重新扫描 configs/ 目录，
    增量更新路由表——配置更新后无需重启进程即可生效。

    场景：源代码改动 → 配置同步器（scripts/config_sync.py）更新/新建配置 →
    调用本入口把新注册同步进路由表（进程内生效）。

    语义：
      - routes.yaml 显式注册优先，自动扫描只补缺口（已有短名/长名不覆盖）
      - 已注册条目指向的文件若已删除：保留条目（删除由调用方/CI 僵尸检查处置）
      - 幂等：重复调用安全，新增注册数递减至 0
    返回：本次新增注册数
    """
    global _scanned_configs
    before = len(_CONFIG_ROUTES)
    _scanned_configs = False
    _auto_scan_configs()
    added = len(_CONFIG_ROUTES) - before
    try:
        import logging
        logger = logging.getLogger("config_router")
        logger.info(f"[路由热同步] 重扫完成：新增注册 {added} 个，总计 {len(_CONFIG_ROUTES)} 个")
    except Exception as e:  # noqa: BLE001
        handle_init_error("config_router", e)
        logger.debug("rescan_routes 操作失败: %s", e)
    return added



def get_config_path(config_name: str, required: bool = True) -> Optional[str]:
    """
    通过配置名获取配置文件路径（路由查询）

    Args:
        config_name: 配置名（如 "weight_hot_switch"）
        required: 是否必须存在（True=找不到报错，False=找不到返回None）

    Returns:
        配置文件的绝对路径，找不到返回None
    """
    rel_path = _CONFIG_ROUTES.get(config_name)
    if rel_path is None:
        # [P363 根治 2026-10-07] 路径名直查兜底：
        # 历史调用方把相对路径当配置名传（load_yaml_config("services/training/
        # learn_orchestrator")），短名路由不覆盖带 '/' 的名字。
        # 若 configs/<config_name>.yaml 真实存在则直接返回（无需登记路由表）。
        if "/" in config_name or "\\" in config_name:
            direct = os.path.join(
                _PROJECT_ROOT, "configs", config_name.replace("\\", "/") + ".yaml")
            if os.path.exists(direct):
                return direct
        if required:
            raise FileNotFoundError(
                f"配置 '{config_name}' 未在路由表中注册！"
                f"  请在 config_router.py 的 _CONFIG_ROUTES 中添加。"
            )
        return None

    abs_path = os.path.join(_PROJECT_ROOT, rel_path)
    if not os.path.exists(abs_path):
        if required:
            raise FileNotFoundError(
                f"配置文件不存在: {abs_path}"
                f"（配置名: {config_name}）"
            )
        return None

    return abs_path


def get_all_config_names() -> list:
    """获取所有已注册的配置名"""
    return list(_CONFIG_ROUTES.keys())


def add_config_route(config_name: str, rel_path: str) -> None:
    """
    动态添加配置路由（运行时注册新配置）

    Args:
        config_name: 配置名
        rel_path: 相对项目根的路径
    """
    _CONFIG_ROUTES[config_name] = rel_path


def load_yaml_config(config_name: str, required: bool = True) -> Optional[dict]:
    """
    直接加载yaml配置（一步到位：查路由 + 加载文件 + 配置继承）

    支持配置继承：子配置里写 `_inherits: parent_config_name`，
    就会先加载父配置，然后用子配置覆盖父配置。

    Args:
        config_name: 配置名
        required: 是否必须存在

    Returns:
        配置字典，找不到返回None
    """
    path = get_config_path(config_name, required=required)
    if path is None:
        return None

    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        # ── 多文件聚合（_includes，P363 配置化优先）──
        # 聚合入口用 `_includes: [子配置名, ...]` 引用多个拆分文件，
        # 加载时逐个合并（后 include 覆盖前 include），聚合入口自身再覆盖。
        # 作用：大配置文件可拆到主题目录，聚合入口只留索引，避免文件随组件数暴增。
        includes = config.get("_includes")
        if includes:
            import copy
            merged = {}
            for inc_name in includes:
                inc_cfg = load_yaml_config(inc_name, required=required)
                if inc_cfg is not None:
                    _deep_merge(merged, inc_cfg)
            # 聚合入口覆盖子配置（保留 _inherits 字段供后续继承处理）
            entry_inherits = config.get("_inherits")
            overlay = {k: copy.deepcopy(v) for k, v in config.items()
                       if k not in ("_includes", "_inherits")}
            _deep_merge(merged, overlay)
            if entry_inherits:
                merged["_inherits"] = entry_inherits
            config = merged

        # 配置继承机制（_inherits 单父继承，保留）
        # 如果有 _inherits 字段，就先加载父配置，然后用子配置覆盖父配置
        parent_name = config.get("_inherits")
        if parent_name:
            # 加载父配置
            parent_config = load_yaml_config(parent_name, required=required)
            if parent_config is not None:
                # 深拷贝父配置，然后用子配置覆盖
                import copy
                merged_config = copy.deepcopy(parent_config)
                # 递归合并：子配置覆盖父配置
                _deep_merge(merged_config, config)
                # 去掉 _inherits 字段
                merged_config.pop("_inherits", None)
                config = merged_config

        return config
    except Exception as e:  # noqa: BLE001
        handle_init_error("config_router", e)
        if required:
            raise RuntimeError(f"加载配置 '{config_name}' 失败: {e}")
        return None


def _deep_merge(base: dict, override: dict) -> None:
    """
    递归合并两个字典：override 覆盖 base
    """
    for key, value in override.items():
        if key in ("_inherits", "_includes"):
            continue
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
