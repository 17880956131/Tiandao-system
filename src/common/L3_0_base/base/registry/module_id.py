from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule

import importlib
import importlib.machinery
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

from common.L4_0_engines.infra._types import ModuleType, ModuleInfo

logger = logging.getLogger(__name__)


class MID(BaseModule):
    CORE = "common.L5_0_core"
    CORE_COMMAND = "common.L5_0_core.command"
    CORE_MODEL = "common.L5_0_core.model"
    CORE_PATH = "common.L5_0_core.path"
    CORE_SECURITY = "common.L5_0_core.security"
    CORE_TOOLS = "common.L5_0_core.tools"
    CORE_TOOLS_REGISTRY = "common.L5_2_services.claw_tool.registry"
    CORE_TOOLS_FACTORY = "common.L5_2_services.claw_tool.factory"
    CORE_MODULE_ID = "common.L5_0_core.module_id"

    MODELS = "common.L4_1_models"
    MODELS_BASE = "common.L4_1_models.base"
    MODELS_COGNITIVE = "common.L4_1_models.cognitive"
    MODELS_NEURAL = "common.L4_1_models.neural"
    MODELS_SNN = "common.L4_1_models.snn"
    MODELS_TRANSFORMER = "common.L4_1_models.transformer"
    
    # SANA 风格组件
    MODELS_TRANSFORMER_SANA_ATTENTION = "common.L4_1_models.transformer.sana_attention"
    MODELS_TRANSFORMER_ADALN = "common.L4_1_models.transformer.adaln"
    MODELS_TRANSFORMER_SANA_BLOCKS = "common.L4_1_models.transformer.sana_blocks"
    
    # 多模态组件
    MODELS_MULTIMODAL = "common.L4_1_models.multimodal"
    MODELS_MULTIMODAL_CONCEPT_GRAPH = "common.L4_1_models.multimodal.concept_graph_integration"
    MODELS_COGNITIVE_VLA_CORE = "common.L4_1_models.cognitive.vla_core"
    MODELS_COGNITIVE_VLA_SYSTEM = "common.L4_1_models.cognitive.vla_system"
    MODELS_COGNITIVE_CROSS_MODAL_ATTENTION = "common.L4_1_models.cognitive.attn_crossmodal"
    MODELS_COGNITIVE_UNIFIED_VISION = "common.L4_1_models.cognitive.unified_vision_system"

    VISUAL = "common.L4_0_engines.vision.visual"
    VISUALIZATION = "common.L4_0_engines.vision.visualization"
    UTILS = "common.L2_0_tools"
    SERVICES = "common.L5_2_services"
    SYSTEM = "systems.whole_brain_system.L5_1_system"
    TOOLS = "common.L2_0_tools"



from common.L2_0_tools.function.aliases.data import FUNCTION_ALIASES

class ModuleIdRegistry(BaseModule):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._modules = {}
            cls._instance._alias_map = {}
        return cls._instance

    def register(self, module_info):
        self._modules[module_info.module_id] = module_info
        for alias in module_info.aliases:
            self._alias_map[alias.lower()] = module_info.module_id

    def get(self, module_id):
        if module_id in self._modules:
            return self._modules[module_id]
        if module_id.lower() in self._alias_map:
            return self._modules[self._alias_map[module_id.lower()]]
        return None

    def search(self, query):
        q = query.lower()
        results = []
        for info in self._modules.values():
            if q in info.module_id.lower() or q in info.description.lower():
                results.append(info)
            elif any(q in alias.lower() for alias in info.aliases):
                results.append(info)
        return results

    def list_all(self):
        return list(self._modules.values())

    def list_children(self, parent_id):
        return [info for info in self._modules.values() if info.parent_id == parent_id]


def get_registry():
    return ModuleIdRegistry()  # [修复 2026-08-17 代码内部死引用专项] ModuleRegistry → ModuleIdRegistry


def mid_register(
    module_id: str,
    python_path: str,
    module_type: ModuleType,
    description: str,
    parent_id: Optional[str] = None,
    aliases: Optional[List[str]] = None,
    dependencies: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
):
    registry = get_registry()
    # [修复 2026-08-17 代码内部死引用专项] ModuleInfo 字段与 L5 module_discovery 实际签名对齐
    registry.register(ModuleInfo(
        module_key=module_id,
        python_path=python_path,
        module=None,
        exported_class=None,
        exports=[],
        aliases=aliases or [],
        dependencies=dependencies or [],
        description=description,
        extra=extra or {},
        module_id=module_id,
        module_type=module_type,
        parent_id=parent_id,
    ))


def mid_import(module_id: str):
    registry = get_registry()
    info = registry.get(module_id)
    if not info:
        raise ImportError(f"Module not registered: {module_id}")

    extra = info.extra or {}
    file_path = extra.get("file_path")

    if file_path and os.path.isfile(file_path):
        spec = importlib.util.spec_from_file_location(
            info.python_path, file_path)
        if spec is None:
            raise ImportError(
                f"Cannot load {module_id} from {file_path}: spec_from_file_location returned None")
        module = importlib.util.module_from_spec(spec)
        sys.modules[info.python_path] = module
        spec.loader.exec_module(module)
        return module

    return importlib.import_module(info.python_path)


# ══════════════════════════════════════════════════════════════════
# sys.meta_path 导入钩子 — 让 Python import 走 ModuleRegistry 路由
# ══════════════════════════════════════════════════════════════════

class ModuleIDPathFinder(BaseModule):
    """
    sys.meta_path 导入器 — 拦截 import 语句，按 ModuleRegistry 解析。

    工作原理:
      1. 每次 Python import tian_interfacedao.xxx.yyy → find_spec("tiandao.xxx.yyy", ...)
      2. 查询 ModuleRegistry: 是否有模块的 python_path 完全匹配？
      3. 有 → 返回该模块的 spec (可能指向 archive/ 或任意自定义路径)
      4. 无 → 返回 None (Python 继续走默认 sys.path 查找)

    配合 ModuleRegistry.redirect() 实现:
      - 已归档模块: python_path 指向 archive/ 目录
      - 拆分子模块: python_path 指向子包路径
      - 不冲突: 旧文件移出 src/ 后，默认 import 会走新实现；
                显式用 mid_import(id) 仍能加载归档版

    注意:
      - find_spec 返回 None 表示"不处理，继续找"
      - 只有 registry 中有记录的模块才会被拦截
      - 未记录的模块不受影响 (走默认 import)
    """

    def find_spec(self, fullname: str, path, target=None):
        registry = get_registry()
        module_list = registry._modules if hasattr(registry, '_modules') else {}
        for info in module_list.values():
            if info.python_path == fullname:
                if info.extra and info.extra.get("file_path"):
                    return self._spec_from_file(info)
                return self._spec_from_python_path(info)
        return None

    def _spec_from_python_path(self, info) -> Any:
        try:
            return importlib.util.find_spec(info.python_path)
        except Exception:
            return None

    def _spec_from_file(self, info) -> Any:
        file_path = info.extra.get("file_path", "")
        if not file_path or not os.path.isfile(file_path):
            return None
        try:
            loader = importlib.machinery.SourceFileLoader(info.python_path, file_path)
            return importlib.util.spec_from_loader(info.python_path, loader)
        except Exception:
            return None


_importer_instance: Optional[ModuleIDPathFinder] = None


def install_module_id_importer() -> bool:
    """将 ModuleIDPathFinder 安装到 sys.meta_path 最前面。"""
    global _importer_instance
    if any(isinstance(f, ModuleIDPathFinder) for f in sys.meta_path):
        return True
    _importer_instance = ModuleIDPathFinder()
    sys.meta_path.insert(0, _importer_instance)
    logger.info("ModuleIDPathFinder installed at sys.meta_path[0]")
    return True


def uninstall_module_id_importer() -> bool:
    global _importer_instance
    if _importer_instance is not None:
        sys.meta_path = [f for f in sys.meta_path if f is not _importer_instance]
        _importer_instance = None
        return True
    return False


# ── 便捷函数 ──

def archive_module(module_id: str, archive_dir: str) -> bool:
    """
    将模块的 python_path 重定向到 archive 目录下的文件。
    原始文件可手动移动到 archive_dir，此函数仅更新注册表。

    用法:
      # 1. 移动文件
      mv src/common/L5_0_core/old_module.py archive/common/L5_0_core/old_module.py

      # 2. 更新注册表
      archive_module("tiandao.L5_0_core.old_module", "archive/tiandao/core")
    """
    registry = get_registry()
    info = registry.get(module_id)
    if info is None:
        return False
    module_filename = module_id.split(".")[-1] + ".py"
    archive_path = os.path.join(archive_dir, module_filename)
    info.extra = info.extra or {}
    info.extra["file_path"] = os.path.abspath(archive_path)
    info.extra["archived"] = True
    return True


def redirect_module(module_id: str, new_python_path: str) -> bool:
    """
    重定向模块的 python_path（用于拆分后子模块）。

    用法:
      redirect_module("tiandao.L5_0_core.old_matrix", "tiandao.L5_0_core.matrix.dense")
    """
    registry = get_registry()
    info = registry.get(module_id)
    if info is None:
        return False
    info.python_path = new_python_path
    info.extra = info.extra or {}
    info.extra["redirected_from"] = module_id
    return True


def _load_module_registry_yaml() -> List[Dict[str, Any]]:
    try:
        import yaml
    except ImportError:
        return []

    # 切片目录优先，单文件回退（Phase 10-补丁17）
    try:
        inject_locals(globals(), "core.path_resolver", "get_configs_path")
        legacy_path = Path(get_configs_path("module_registry.yaml"))
        config_path = legacy_path.parent / "module_registry"
    except Exception:
        try:
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            config_path = PROJECT_ROOT / "configs" / "model" / "module_registry"
        except Exception:
            config_path = Path(__file__).parent.parent.parent.parent / "configs" / "model" / "module_registry"

    if config_path.is_dir():
        modules = []
        for f in sorted(config_path.rglob("[0-9]*.yaml")):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    cfg = yaml.safe_load(fh) or {}
                modules.extend(cfg.get("modules", []) or [])
            except Exception:
                continue
        return modules

    legacy_path = config_path.parent / "_archive" / "20260804_module_registry.yaml"
    if not legacy_path.exists():
        return []

    try:
        with open(legacy_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config.get("modules", [])
    except Exception:
        return []


def _register_from_yaml():
    modules = _load_module_registry_yaml()
    for module_config in modules:
        try:
            type_str = module_config.get("module_type", "utility").lower()
            valid_types = [t.value for t in ModuleType]
            module_type = ModuleType(type_str) if type_str in valid_types else ModuleType.UTILITY

            mid_register(
                module_id=module_config["module_id"],
                python_path=module_config["python_path"],
                module_type=module_type,
                description=module_config.get("description", ""),
                parent_id=module_config.get("parent_id"),
                aliases=module_config.get("aliases", []),
                dependencies=module_config.get("dependencies", []),
                extra=module_config.get("extra", {})
            )
        except Exception as e:
            logger.debug("_register_from_yaml 操作失败: %s", e)


def _register_default_modules():
    # 默认注册仅保留主系统（中性路径）；STC 等组件条目统一由
    # module_registry YAML 切片提供（module_id/python_path 均中性，如 common.L4_0_engines.stc）
    mid_register(MID.CORE, "common.L5_0_core", ModuleType.CORE, "核心模块包")
    mid_register(MID.MODELS, "common.L4_1_models", ModuleType.PACKAGE, "模型包")
    _register_from_yaml()


_register_default_modules()


__all__ = [
    "ModuleType", "ModuleInfo", "MID", "FUNCTION_ALIASES",
    "ModuleIdRegistry",  # [修复 2026-08-17 代码内部死引用专项] ModuleRegistry → ModuleIdRegistry
    "get_registry", "mid_register", "mid_import"
]
