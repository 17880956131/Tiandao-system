"""
common — 公共库（三才四层架构第1层：共享根）

魂魄体分离中的"公共根"。
所有通用基类、工具、定义、组件的归属 — 包含 7 个 L 层级金字塔。

依赖方向：
  upper  →  common  →  外部依赖
  （whole_brain / systems.* / tiandao 都依赖 common；
   common 不依赖任何人，是单向依赖的最底层）

七层金字塔布局：
  ┌─ L5_2_services/  服务层：80+ 业务服务（API/命令/插件/模型/知识/记忆...）
  ├─ L5_1_system/    系统层：路由/日志/核心 Web 爬虫
  ├─ L5_0_core/      核心层：知识图谱/记忆/权限/安全/视觉/相机/注释
  ├─ L4_1_models/    模型层：通用算法组件（认知矩阵/SNN/Transformer/梦境...）
  ├─ L4_0_engines/   引擎层：代理/认知循环/STC/世界模型/内存/视觉
  ├─ L3_0_base/      基类层：所有模块的根（BaseModule/BaseStage/BaseEnsemble...）
  ├─ L2_0_tools/     工具层：连接算子/路径/导入器/优化器/健康/视觉/语言
  ├─ L1_0_definitions/  纯数据：类型常量、版本、配置根
  └─ L0_0_adapters/     适配：硬件（音频/相机）外部依赖封装
"""

__version__ = "1.1.0"

# 懒加载聚合 — 按需导入，避免启动慢
__all__ = [
    # L3 基类（最常用，最先聚合）
    "BaseModule",
    "BaseSingleton",
    "BaseStage",
    "BaseEnsemble",
    # L3 业务基类
    "BaseEntityManager",
    "BaseStatefulMixin",
    "BaseBusinessSystem",
    "BaseSecurityModule",
]


# ═══════════════════════════════════════════════════════════════
#  懒加载 — 首次访问才导入
# ═══════════════════════════════════════════════════════════════

_BASE_MAP = {
    "BaseModule":          ("common.L3_0_base.base.module",          "BaseModule"),
    "BaseSingleton":       ("common.L3_0_base.base.singleton",       "BaseSingleton"),
    "BaseStage":           ("common.L3_0_base.base.stage",           "BaseStage"),
    "BaseEnsemble":        ("common.L3_0_base.base.ensemble",        "BaseEnsemble"),
    "BaseEntityManager":   ("common.L3_0_base.base.entity_manager",  "BaseEntityManager"),
    "BaseStatefulMixin":   ("common.L3_0_base.mixin.mixin",          "BaseStatefulMixin"),
    "BaseBusinessSystem":  ("common.L3_0_base.base.business_system", "BaseBusinessSystem"),
    "BaseSecurityModule":  ("common.L3_0_base.base.security_module", "BaseSecurityModule"),
}


def __getattr__(name: str):
    """懒加载 — 首次访问时才导入对应基类"""
    target = _BASE_MAP.get(name)
    if target:
        mod_path, attr = target
        import importlib
        mod = importlib.import_module(mod_path)
        obj = getattr(mod, attr)
        globals()[name] = obj  # 缓存，下次直接拿
        return obj
    raise AttributeError(f"module 'common' has no attribute {name!r}")


# ═══════════════════════════════════════════════════════════════
#  层级路径常量（供 import/校验/文档使用）
# ═══════════════════════════════════════════════════════════════

# 工具层
PATH_CONNECTORS = "common.L2_0_tools.connectors"
PATH_PATH_RESOLVER = "common.L2_0_tools.path.resolver"
PATH_IMPORTER = "common.L2_0_tools.importer"
PATH_HEALTH = "common.L2_0_tools.health"

# 基类层
PATH_BASE_MODULE = "common.L3_0_base.base.module"
PATH_BASE_BUSINESS = "common.L3_0_base.base.business_system"

# 模型层
PATH_MODELS_SNN = "common.L4_1_models.snn"
PATH_MODELS_MATRIX = "common.L4_1_models.matrix"
PATH_MODELS_TRANSFORMER = "common.L4_1_models.transformer"
PATH_MODELS_JEPA = "common.L4_1_models.jepa"

# 引擎层
PATH_ENGINES_MODULE_ID = "common.L4_0_engines.infra.module_id"
PATH_ENGINES_COGNITIVE = "common.L4_0_engines.cognitive"

# 核心层
PATH_CORE_KG = "common.L5_0_core.kg"
PATH_CORE_SECURITY = "common.L5_0_core.security"
PATH_CORE_MEMORY = "common.L5_0_core.memory"

# 系统层
PATH_SYSTEM_ROUTER = "common.L5_1_system.router"
PATH_SYSTEM_LOGGING = "common.L5_1_system.logging_config"

# 服务层（80+ 业务服务主入口）
PATH_SERVICES_COMMAND = "common.L5_2_services.command"
PATH_SERVICES_API = "common.L5_2_services.api"
PATH_SERVICES_MODEL = "common.L5_2_services.model"
PATH_SERVICES_ORCHESTRATOR = "common.L5_2_services.orchestrators"
PATH_SERVICES_CLAW_TOOL = "common.L5_2_services.claw_tool"
