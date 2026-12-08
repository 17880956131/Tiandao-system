# -*- coding: utf-8 -*-
"""品牌解析器 — 运行时读取品牌配置的统一 API

[2026-07-31 阶段0] 架构-品牌分离原则的基础设施

设计原则:
1. 单例缓存: BRAND 首次加载后缓存,避免重复 IO
2. 配置驱动: 所有品牌信息经 configs/common/brand/brand_config.yaml 注入
3. 向后兼容: 旧代码继续使用硬编码"天道"不报错,新代码可选使用 BRAND API
4. 零侵入: 阶段0不修改任何现有代码,仅提供新基础设施

切换品牌时只需修改 configs/common/brand/brand_config.yaml,所有读取 BRAND API 的代码自动切换。
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import threading

import yaml

_logger = logging.getLogger(__name__)

# 品牌配置文件路径（降级用；P327 迁移后实际位置见 config_router 路由）
_BRAND_CONFIG_PATH = "configs/common/brand/brand_config.yaml"

# 单例缓存
_brand_config_singleton: Optional["BrandConfig"] = None
_brand_config_lock = threading.Lock()


class BrandConfig:
    """品牌配置 — 从 brand_config.yaml 加载的品牌信息

    所有属性均为只读,切换品牌需修改 brand_config.yaml 后调用 reload_brand_config()
    """

    def __init__(self, config_dict: Dict[str, Any]):
        brand = config_dict.get("brand", {})
        c4_systems = config_dict.get("c4_systems", {})

        # 品牌标识
        self.canonical_name: str = brand.get("canonical_name", "WholeBrainSystem")
        self.display_name: str = brand.get("display_name", "天道")
        self.display_name_en: str = brand.get("display_name_en", "Tiandao")
        self.display_name_full: str = brand.get(
            "display_name_full", "天道认知意识矩阵系统"
        )

        # 架构描述（中性,不随品牌切换变化）
        self.architecture_name: str = brand.get(
            "architecture_name", "全脑认知意识人工智能系统模型架构框架"
        )
        self.architecture_name_en: str = brand.get(
            "architecture_name_en",
            "Whole-Brain Cognitive Consciousness AI System Architecture Framework",
        )

        # 运行时标识
        self.logger_prefix: str = brand.get("logger_prefix", "tiandao")
        self.cli_prompt: str = brand.get("cli_prompt", "tiandao> ")
        self.env_prefix: str = brand.get("env_prefix", "TIANDAO")
        self.config_key: str = brand.get("config_key", "tiandao")

        # 部署标识
        self.container_name: str = brand.get("container_name", "whole-brain-system")
        self.systemd_service: str = brand.get("systemd_service", "whole-brain.service")
        self.android_package: str = brand.get("android_package", "com.wholebrain.app")
        self.state_file: str = brand.get("state_file", "whole_brain_state.json")

        # 路径标识
        self.module_path: str = brand.get("module_path", "systems.whole_brain_system")
        self.data_dir: str = brand.get("data_dir", "whole_brain_system")

        # 别名与概念衍射（2026-07-31 新增）
        aliases = brand.get("aliases", {}) or {}
        self.architecture_aliases: List[str] = list(aliases.get("architecture_aliases", []) or [])
        self.brand_aliases: List[str] = list(aliases.get("brand_aliases", []) or [])
        # 概念别名：规范概念名 -> 别名列表
        self.concept_aliases: Dict[str, List[str]] = dict(aliases.get("concept_aliases", {}) or {})

        # 构建反向索引（别名 -> canonical_name/概念名），用于快速 resolve
        self._alias_index: Dict[str, Dict[str, str]] = {}
        for alias in self.architecture_aliases:
            self._alias_index[alias.lower()] = {"type": "architecture_alias", "canonical": self.canonical_name}
        for alias in self.brand_aliases:
            self._alias_index[alias.lower()] = {"type": "brand_alias", "canonical": self.canonical_name}
        for concept, alias_list in self.concept_aliases.items():
            self._alias_index[concept.lower()] = {"type": "concept_alias", "canonical": self.canonical_name, "concept": concept}
            for alias in alias_list:
                self._alias_index[alias.lower()] = {"type": "concept_alias", "canonical": self.canonical_name, "concept": concept}
        # canonical_name 自身也加入索引
        self._alias_index[self.canonical_name.lower()] = {"type": "canonical", "canonical": self.canonical_name}

        # C4 系统映射
        # arch_name -> {brand_display, brand_path, role, description, registered}
        self._c4_by_arch: Dict[str, Dict[str, Any]] = {}
        # brand_display -> arch_name
        self._c4_by_brand: Dict[str, str] = {}
        # brand_path -> arch_name
        self._c4_by_path: Dict[str, str] = {}
        # role -> arch_name
        self._c4_by_role: Dict[str, str] = {}

        for arch_name, info in c4_systems.items():
            info_copy = dict(info)
            info_copy["arch_name"] = arch_name
            info_copy.setdefault("registered", True)
            self._c4_by_arch[arch_name] = info_copy
            self._c4_by_brand[info.get("brand_display", "")] = arch_name
            self._c4_by_path[info.get("brand_path", "")] = arch_name
            self._c4_by_role[info.get("role", "")] = arch_name

        # 产品列表（P758 阶段③：三实体品牌分离）
        # 每个实体作为独立产品可有自己的品牌名 → 实体 → 架构规范名 三级可达
        self.products: List[Dict[str, Any]] = list(config_dict.get("products", []) or [])
        self._product_index: Dict[str, Dict[str, str]] = {}
        for prod in self.products:
            pname = str(prod.get("product_name", "")).strip()
            if not pname:
                continue
            entry = {
                "product": pname,
                "entity": str(prod.get("entity", "")),
                "arch_canonical": str(prod.get("arch_canonical", self.canonical_name)),
                "display_name": str(prod.get("display_name", pname)),
            }
            # product_name 自身 + aliases 衍射（复用 _alias_index 同款 lower 归一）
            self._product_index[pname.lower()] = dict(entry)
            for alias in prod.get("aliases", []) or []:
                self._product_index[str(alias).strip().lower()] = dict(entry)

    # ---------- 品牌信息读取 ----------

    def get_logger_name(self, suffix: str = "") -> str:
        """获取带品牌前缀的 logger 名

        Args:
            suffix: 日志后缀,如 "brain_soul"

        Returns:
            完整 logger 名,如 "tiandao.brain_soul"
        """
        if not suffix:
            return self.logger_prefix
        # 去除前导点
        suffix = suffix.lstrip(".")
        return f"{self.logger_prefix}.{suffix}"

    def get_env_var_name(self, var_name: str) -> str:
        """获取带品牌前缀的环境变量名

        Args:
            var_name: 变量名,如 "ENV"

        Returns:
            完整环境变量名,如 "TIANDAO_ENV"（当前品牌）或 "WB_ENV"（切换品牌后）
        """
        var_name = var_name.lstrip("_")
        return f"{self.env_prefix}_{var_name}"

    def get_legacy_env_var_name(self, var_name: str) -> str:
        """获取旧品牌前缀的环境变量名（用于兼容回退）

        [阶段4] 架构-品牌分离：切换品牌后,旧 TIANDAO_* 变量仍可被读取,
        保证部署环境平滑过渡。

        Args:
            var_name: 变量名,如 "ENV"

        Returns:
            旧品牌环境变量名,固定为 "TIANDAO_ENV"
        """
        var_name = var_name.lstrip("_")
        return f"TIANDAO_{var_name}"

    def get_env_var(self, var_name: str, default: Optional[str] = None) -> Optional[str]:
        """读取带品牌前缀的环境变量,支持旧名回退

        读取顺序:
        1. 当前品牌前缀变量（如 TIANDAO_ENV 或切换品牌后的 WB_ENV）
        2. 旧品牌前缀变量（固定为 TIANDAO_ENV,兼容历史部署）
        3. default

        Args:
            var_name: 变量名,如 "ENV"
            default: 默认值

        Returns:
            环境变量值;未设置则返回 default
        """
        # 1. 当前品牌变量
        current_name = self.get_env_var_name(var_name)
        value = os.environ.get(current_name)
        if value is not None:
            return value

        # 2. 旧品牌变量回退（仅当当前品牌变量未设置时）
        if current_name != self.get_legacy_env_var_name(var_name):
            legacy_name = self.get_legacy_env_var_name(var_name)
            value = os.environ.get(legacy_name)
            if value is not None:
                _logger.debug(
                    "环境变量 %s 未设置,回退到旧名 %s",
                    current_name, legacy_name,
                )
                return value

        # 3. 默认值
        return default

    # ---------- C4 系统查询 ----------

    def get_c4_brand_name(self, arch_name: str) -> str:
        """根据中性架构层名获取品牌展示名

        Args:
            arch_name: 中性架构层名,如 "IsolationLayer"

        Returns:
            品牌展示名,如 "天牢";未找到则返回 arch_name 本身
        """
        info = self._c4_by_arch.get(arch_name)
        return info["brand_display"] if info else arch_name

    def get_c4_arch_name(self, brand_name: str) -> str:
        """根据品牌展示名获取中性架构层名

        Args:
            brand_name: 品牌展示名,如 "天牢"

        Returns:
            中性架构层名,如 "IsolationLayer";未找到则返回 brand_name 本身
        """
        return self._c4_by_brand.get(brand_name, brand_name)

    def get_c4_brand_path(self, arch_name: str) -> str:
        """根据中性架构层名获取品牌层 Python 包路径

        Args:
            arch_name: 中性架构层名,如 "IsolationLayer"

        Returns:
            品牌层包路径,如 "systems.tianlao";未找到则返回空字符串
        """
        info = self._c4_by_arch.get(arch_name)
        return info["brand_path"] if info else ""

    def get_c4_arch_name_by_path(self, brand_path: str) -> str:
        """根据包路径获取中性架构层名

        Args:
            brand_path: 包路径（规范入口，如 "systems.isolation_layer"）

        Returns:
            中性架构层名,如 "IsolationLayer";未找到则返回 brand_path 本身
        """
        return self._c4_by_path.get(brand_path, brand_path)

    def get_c4_system_by_role(self, role: str) -> Optional[Dict[str, Any]]:
        """根据角色获取 C4 系统信息

        Args:
            role: 系统角色,如 "isolation"、"defense"

        Returns:
            C4 系统信息字典;未找到则返回 None
        """
        arch_name = self._c4_by_role.get(role)
        if arch_name is None:
            return None
        return self._c4_by_arch.get(arch_name)

    # ── 别名衍射（2026-07-31 新增）──
    def resolve(self, name: str) -> Dict[str, Any]:
        """解析任意名称到规范名（别名衍射）

        支持的输入类型：
            - canonical_name (如 "WholeBrainSystem")
            - architecture_alias (如 "WB-CCM"、"全脑认知意识架构")
            - brand_alias (如 "天道"、"Tiandao")
            - concept_alias (如 "无权重冷启动"、"L5 consciousness closure")

        Args:
            name: 任意名称（别名/简称/中英文/概念名）

        Returns:
            {
                "input": 输入名称,
                "canonical_name": 规范名（如 "WholeBrainSystem"）,
                "matched_type": 匹配类型（"canonical"/"architecture_alias"/"brand_alias"/"concept_alias"/"unknown"）,
                "concept": 匹配到的概念名（仅 concept_alias 类型，其他为 None）,
                "resolved": 是否成功解析,
            }
        """
        if not name:
            return {
                "input": name, "canonical_name": "", "matched_type": "unknown",
                "concept": None, "resolved": False,
            }

        key = name.strip().lower()
        hit = self._alias_index.get(key)
        if hit:
            return {
                "input": name,
                "canonical_name": hit["canonical"],
                "matched_type": hit["type"],
                "concept": hit.get("concept"),
                "resolved": True,
            }
        return {
            "input": name, "canonical_name": "", "matched_type": "unknown",
            "concept": None, "resolved": False,
        }

    # ── 产品解析（P758 阶段③：三实体品牌分离）──
    def resolve_product(self, name: str) -> Dict[str, Any]:
        """解析产品品牌名 → {product, entity, arch_canonical} 三级可达。

        复用 products 列表（brand_config.yaml）衍射：product_name + aliases 归一匹配。
        未命中产品时退化为现有 resolve()（entity=None，不破坏单品牌衍射）。

        Args:
            name: 产品品牌名/别名（如 "AgenticCore"/"魄"/"ComputeEngine"/"WB-CCM"）

        Returns:
            {
                "input": 输入名称,
                "product": 产品名（未命中为 ""）,
                "entity": 实体维度 agent_system|engine|model（未命中为 None）,
                "arch_canonical": 架构规范名（如 WholeBrainSystem / WB-CCM）,
                "display_name": 产品展示名,
                "resolved": 是否命中产品列表,
            }
        """
        if not name:
            return {"input": name, "product": "", "entity": None,
                    "arch_canonical": self.canonical_name, "display_name": self.display_name,
                    "resolved": False}
        hit = self._product_index.get(name.strip().lower())
        if hit:
            return {
                "input": name,
                "product": hit["product"],
                "entity": hit["entity"] or None,
                "arch_canonical": hit["arch_canonical"],
                "display_name": hit["display_name"],
                "resolved": True,
            }
        # 未命中产品：退化为现有 resolve()（兼容现状衍射）
        base = self.resolve(name)
        return {
            "input": name,
            "product": "",
            "entity": None,
            "arch_canonical": base.get("canonical_name", "") or self.canonical_name,
            "display_name": self.display_name,
            "resolved": False,
        }

    def is_alias_of(self, name: str, target: str) -> bool:
        """判断 name 是否是 target 的别名

        Args:
            name: 待判断的名称
            target: 目标规范名或别名

        Returns:
            True 如果 name 和 target 解析到同一个 canonical_name
        """
        r1 = self.resolve(name)
        r2 = self.resolve(target)
        return r1["resolved"] and r2["resolved"] and r1["canonical_name"] == r2["canonical_name"]

    def list_all_aliases(self) -> Dict[str, List[str]]:
        """列出所有别名（用于文档生成和调试）

        Returns:
            {
                "architecture_aliases": [...],
                "brand_aliases": [...],
                "concept_aliases": {概念名: [别名...]},
            }
        """
        return {
            "architecture_aliases": list(self.architecture_aliases),
            "brand_aliases": list(self.brand_aliases),
            "concept_aliases": dict(self.concept_aliases),
        }

    def get_c4_system_info(self, arch_name: str) -> Optional[Dict[str, Any]]:
        """根据中性架构层名获取完整 C4 系统信息

        Args:
            arch_name: 中性架构层名

        Returns:
            C4 系统信息字典,包含 arch_name/brand_display/brand_path/role/description/registered;
            未找到则返回 None
        """
        return self._c4_by_arch.get(arch_name)

    def list_c4_systems(self) -> List[Dict[str, Any]]:
        """列出所有 C4 系统

        Returns:
            C4 系统信息列表,每项包含 arch_name/brand_display/brand_path/role/description/registered
        """
        return list(self._c4_by_arch.values())

    def list_unregistered_c4_systems(self) -> List[Dict[str, Any]]:
        """列出未注册的 C4 系统（治理盲点）

        Returns:
            未注册的 C4 系统信息列表
        """
        return [s for s in self._c4_by_arch.values() if not s.get("registered", True)]

    def __repr__(self) -> str:
        return (
            f"BrandConfig(canonical_name={self.canonical_name!r}, "
            f"display_name={self.display_name!r}, "
            f"c4_systems={len(self._c4_by_arch)})"
        )


# ---------- 加载与单例管理 ----------


def _find_brand_config_path() -> str:
    """查找品牌配置文件路径

    优先级:
    1. 环境变量 BRAND_CONFIG_PATH
    2. 配置路由（P327，配置文件可能已迁移到 configs/brand/）
    3. 项目根目录/configs/common/brand/brand_config.yaml
    4. 当前工作目录/configs/common/brand/brand_config.yaml
    """
    env_path = os.environ.get("BRAND_CONFIG_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path

    # P327: 配置路由优先（迁移后 configs/common/brand/brand_config.yaml 已不在根目录）
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("brand_config", required=False)
        if routed and os.path.isfile(routed):
            return routed
    except Exception as e:
        _logger.debug("brand_config 路由失败，降级文件查找: %s", e)

    # 尝试从当前文件位置向上查找项目根目录
    current = Path(__file__).resolve()
    for parent in [current.parent] + list(current.parents):
        # 找到包含 src/common 的目录视为项目根
        if (parent / "src" / "common").is_dir():
            candidate = parent / _BRAND_CONFIG_PATH
            if candidate.is_file():
                return str(candidate)

    # 回退到当前工作目录
    cwd_candidate = Path.cwd() / _BRAND_CONFIG_PATH
    return str(cwd_candidate)


def _load_brand_config_from_path(config_path: str) -> BrandConfig:
    """从指定路径加载品牌配置"""
    if not os.path.isfile(config_path):
        _logger.warning(
            "品牌配置文件不存在: %s,使用默认配置(天道)", config_path
        )
        return BrandConfig({})

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}
        return BrandConfig(config_dict)
    except Exception as e:
        _logger.error("加载品牌配置失败: %s,使用默认配置(天道)", e)
        return BrandConfig({})


def _get_or_load_brand_config() -> BrandConfig:
    """获取或加载品牌配置单例"""
    global _brand_config_singleton
    if _brand_config_singleton is not None:
        return _brand_config_singleton

    with _brand_config_lock:
        # 双重检查
        if _brand_config_singleton is not None:
            return _brand_config_singleton
        config_path = _find_brand_config_path()
        _brand_config_singleton = _load_brand_config_from_path(config_path)
        _logger.debug(
            "品牌配置已加载: %s from %s",
            _brand_config_singleton.display_name,
            config_path,
        )
        return _brand_config_singleton


def reload_brand_config() -> BrandConfig:
    """重新加载品牌配置

    用于运行时切换品牌。切换后所有读取 BRAND 的代码会立即生效,
    但已创建的 logger 实例不会自动重命名。

    Returns:
        新加载的 BrandConfig 实例
    """
    global _brand_config_singleton
    with _brand_config_lock:
        config_path = _find_brand_config_path()
        _brand_config_singleton = _load_brand_config_from_path(config_path)
        _logger.info(
            "品牌配置已重新加载: %s", _brand_config_singleton.display_name
        )
        return _brand_config_singleton


# ---------- 模块级单例 ----------

class _BrandSingleton:
    """BRAND 单例代理 — 延迟加载,首次访问时才读取配置文件"""

    def __getattr__(self, name: str) -> Any:
        cfg = _get_or_load_brand_config()
        return getattr(cfg, name)

    def __repr__(self) -> str:
        cfg = _get_or_load_brand_config()
        return repr(cfg)


BRAND = _BrandSingleton()


# ---------- 便捷函数 ----------


def get_logger(name: str = "") -> logging.Logger:
    """获取带品牌前缀的 logger

    Args:
        name: 日志后缀,如 "brain_soul"

    Returns:
        logging.Logger 实例

    用法:
        from common.L1_0_definitions.brand import get_logger
        logger = get_logger("brain_soul")  # 等价于 getLogger("tiandao.brain_soul")
    """
    return logging.getLogger(BRAND.get_logger_name(name))


def get_env_var(name: str, default: Optional[str] = None) -> Optional[str]:
    """读取带品牌前缀的环境变量,支持旧名回退

    [阶段4] 架构-品牌分离：当前品牌变量优先,未设置时回退到旧 TIANDAO_* 变量,
    保证部署环境平滑过渡。

    读取顺序:
    1. 当前品牌前缀变量（如 TIANDAO_ENV 或切换品牌后的 WB_ENV）
    2. 旧品牌前缀变量（固定为 TIANDAO_ENV,兼容历史部署）
    3. default

    Args:
        name: 变量名,如 "ENV"
        default: 默认值

    Returns:
        环境变量值;未设置则返回 default

    用法:
        from common.L1_0_definitions.brand import get_env_var
        env = get_env_var("ENV")  # 优先读 TIANDAO_ENV,回退到旧名
    """
    return _get_or_load_brand_config().get_env_var(name, default)


def get_c4_brand_name(arch_name: str) -> str:
    """根据中性架构层名获取品牌展示名

    Args:
        arch_name: 中性架构层名,如 "IsolationLayer"

    Returns:
        品牌展示名,如 "天牢"
    """
    return _get_or_load_brand_config().get_c4_brand_name(arch_name)


def get_c4_arch_name(brand_name: str) -> str:
    """根据品牌展示名获取中性架构层名

    Args:
        brand_name: 品牌展示名,如 "天牢"

    Returns:
        中性架构层名,如 "IsolationLayer"
    """
    return _get_or_load_brand_config().get_c4_arch_name(brand_name)


def get_c4_brand_path(arch_name: str) -> str:
    """根据中性架构层名获取规范入口包路径

    [完整反转] brand_path 现指向中性目录（规范入口，持真实实现）。

    Args:
        arch_name: 中性架构层名,如 "IsolationLayer"

    Returns:
        规范入口包路径,如 "systems.isolation_layer"
    """
    return _get_or_load_brand_config().get_c4_brand_path(arch_name)


def get_c4_system_by_role(role: str) -> Optional[Dict[str, Any]]:
    """根据角色获取 C4 系统信息"""
    return _get_or_load_brand_config().get_c4_system_by_role(role)


def list_c4_systems() -> List[Dict[str, Any]]:
    """列出所有 C4 系统"""
    return _get_or_load_brand_config().list_c4_systems()
