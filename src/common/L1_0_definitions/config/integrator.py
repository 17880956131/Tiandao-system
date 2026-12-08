# -*- coding: utf-8 -*-
r"""
配置集成器 — 将三套配置文件真正联动起来

核心问题:
  1. shell_resolution.yaml 只在验证脚本中被读取，未被主系统 bootstrap 使用
  2. alias_registry.yaml 只在验证脚本中被读取，未被运行时代码使用
  3. module_integration.yaml 不自动读取前两者

联动方案 (3-Config Bridge):
                         ┌──────────────────────┐
   module_id.py/FUNCTION_ALIASES  ─读取─▶  ConfigIntegrator ◀── 读取 ─ shell_resolution.yaml
                         │         统一入口          │
                         └──▶ 注册模块到 IntegrationOrchestrator
                                  解析 alias → module_id
                                  解析 shell → real_path
                                  运行时自动初始化真实模块
"""
from __future__ import annotations

import logging
import sys
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from common.L1_0_definitions.config.integrator_scan import ConfigIntegratorScanMixin
from common.L1_0_definitions.config.integrator_resolve import ConfigIntegratorResolveMixin
from common.L1_0_definitions.config.module_registry import sharding

logger = logging.getLogger("ConfigIntegrator")



class ConfigIntegrator(ConfigIntegratorScanMixin, ConfigIntegratorResolveMixin):
    """
    三配置文件集成器:
      1. module_integration.yaml  ← 模块注册 (主配置)
      2. alias_registry.yaml       ← 别名映射 (module→真实模块名)
      3. shell_resolution.yaml     ← 空壳衍射 (shell_path→real_path)

    职责:
      - 在 bootstrap() 前完成 alias → module_id → real_path 的三级解析
      - 自动从 shell_resolution 中发现需要注册的新模块
      - 提供 get_real_module() 统一入口: "某个名字" → 真实可导入路径
    """

    _instance = None

    def __init__(self,
                 integration_path=None,
                 alias_path=None,
                 shell_path=None):
        if integration_path is None:
            integration_path = PROJECT_ROOT / "configs" / "module_integration.yaml"
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("module_integration", required=False)
                if _routed:
                    integration_path = Path(_routed)
            except Exception as e:
                logger.debug("__init__ 操作失败: %s", e)
        if alias_path is None:
            alias_path = PROJECT_ROOT / "configs" / "registries" / "alias_registry.yaml"
            # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
            # 路由不可用时降级为默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("alias_registry", required=False)
                if _routed:
                    alias_path = Path(_routed)
            except Exception as e:
                logger.debug("__init__ 操作失败: %s", e)
        if shell_path is None:
            shell_path = PROJECT_ROOT / "configs" / "shell_resolution.yaml"
            # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
            # 路由不可用时降级为默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("shell_resolution", required=False)
                if _routed:
                    shell_path = Path(_routed)
            except Exception as e:
                logger.debug("__init__ 操作失败: %s", e)

        self.integration_path = Path(integration_path)
        self.alias_path = Path(alias_path)
        self.shell_path = Path(shell_path)

        self._integration_config: Dict = {}
        self._alias_config: Dict = {}
        self._shell_config: Dict = {}

        self._modules: Dict[str, Dict] = {}        # module_id → 配置
        self._alias_to_module: Dict[str, str] = {}   # alias → module_id
        self._shell_to_real: Dict[str, str] = {}      # shell_path → real_path
        self._real_to_shell: Dict[str, str] = {}      # real_path → shell_path
        self._class_to_module: Dict[str, str] = {}    # class_name → module_id

        self._scanned_classes: Dict[str, str] = {}    # class_name → python_path (自动扫描)
        self._scanned_name_to_path: Dict[str, str] = {}  # 逻辑名(小写蛇形) → python_path
        self._scanned_path_to_class: Dict[str, str] = {}  # python_path → class_name
        self._scanned_moduleid_to_path: Dict[str, str] = {}  # module_id → python_path (来自@module注释)
        self._scanned_class_to_moduleid: Dict[str, str] = {}  # class_name → module_id
        self._scanned_class_type: Dict[str, str] = {}      # class_name → module_type
        self._scanned_class_layer: Dict[str, int] = {}     # class_name → layer
        self._scanned_class_description: Dict[str, str] = {}  # class_name → description
        self._scanned_alias_to_class: Dict[str, str] = {}  # alias → class_name (来自@module注释的aliases)

        # 概念等价注册表: alias → canonical_class_name
        self._equiv_alias_to_canonical: Dict[str, str] = {}
        self._equiv_canonical_to_path: Dict[str, str] = {}

        # 变体接线组合注册表: family_name → {variant_name → variant_config}
        self._variant_families: Dict[str, Dict] = {}
        self._variant_class_to_family: Dict[str, str] = {}  # class_name → "family:variant"
        self._variant_path_to_family: Dict[str, str] = {}   # python_path → "family:variant"

        # 冲突检测: class_name → [python_path, ...] (同名类出现在多个文件)
        self._conflict_classes: Dict[str, List[str]] = {}

        self._is_loaded = False
        self._load_all()

    @classmethod
    def get_instance(cls) -> "ConfigIntegrator":
        if cls._instance is None:
            cls._instance = ConfigIntegrator()
        return cls._instance

    # ── 加载 ─────────────────────────────────────────

    def _load_yaml(self, path: Path) -> Dict:
        try:
            import yaml
            with open(path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"YAML 加载失败 {path}: {e}")
            return {}

    def _load_all(self) -> None:
        """加载配置文件并建立联动索引"""
        self._integration_config = self._load_yaml(self.integration_path)
        self._alias_config = self._load_yaml(self.alias_path)
        self._shell_config = self._load_yaml(self.shell_path)

        # 1. 收集 modules/ 子目录中的模块注册
        submodules = {}
        modules_dir = self.integration_path.parent / "modules"
        if modules_dir.exists():
            for yf in sorted(modules_dir.glob("*.yaml")):
                try:
                    with open(yf, 'r', encoding='utf-8') as f:
                        d = yaml.safe_load(f) or {}
                    if 'modules' in d and isinstance(d['modules'], dict):
                        submodules.update(d['modules'])
                except Exception as e:
                    logger.debug(f"子文件解析失败 {yf}: {e}")

        # 2. 主文件 modules 覆盖子文件 (ConfigStack 规则)
        main_modules = self._integration_config.get('modules', {}) or {}
        submodules.update(main_modules)
        self._modules = submodules

        # 2.5 [P1统一注册] 从 module_registry 同步模块（切片目录优先，单文件回退 L8）
        #     以 module_registry 为唯一真相源，补充未在 module_integration 中注册的模块
        try:
            reg_modules = sharding.load_registry_modules()
            synced = 0
            for mod_entry in reg_modules:
                if not isinstance(mod_entry, dict):
                    continue
                mod_id = mod_entry.get('module_id', '')
                python_path = mod_entry.get('python_path', '')
                if not mod_id or not python_path:
                    continue
                # 只补充 module_integration 中没有的模块
                if mod_id not in self._modules:
                    self._modules[mod_id] = {
                        'python_path': python_path,
                        'class_name': mod_entry.get('class_name', ''),
                        'description': mod_entry.get('description', ''),
                        'module_type': mod_entry.get('module_type', ''),
                        'layer': mod_entry.get('layer', 4),
                        'aliases': mod_entry.get('aliases', []),
                        'parent_id': mod_entry.get('parent_id', ''),
                        'brain_region': mod_entry.get('brain_region', ''),
                        'source': 'module_registry',
                    }
                    synced += 1
                else:
                    # 已存在的模块，补充 layer 字段
                    if 'layer' not in self._modules[mod_id]:
                        self._modules[mod_id]['layer'] = mod_entry.get('layer', 4)
            if synced > 0:
                logger.info(f"从 module_registry 同步 {synced} 个模块")
        except Exception as e:
            logger.warning(f"module_registry 同步失败: {e}")

        # 3. 从 alias_registry.yaml 建立 alias → module_id 映射
        #    ① pipeline_module_alias: 别名 → 真实属性名
        #    ② component_name_map: 旧配置名 → 真实属性名
        for alias_name, real_name in (self._alias_config.get('pipeline_module_alias', {}) or {}).items():
            self._alias_to_module[alias_name] = real_name
        for alias_name, real_name in (self._alias_config.get('component_name_map', {}) or {}).items():
            self._alias_to_module[alias_name] = real_name

        # 4. 从 shell_resolution.yaml 建立 shell_path → real_path 映射
        for key, entry in (self._shell_config.get('resolutions', {}) or {}).items():
            if isinstance(entry, dict):
                sp = entry.get('shell_path')
                rp = entry.get('real_path')
                cls = entry.get('class_name')
                if sp and rp:
                    self._shell_to_real[sp] = rp
                    self._real_to_shell[rp] = sp
                    if cls:
                        self._class_to_module[cls] = rp

        # 5. [层级补全] 对没有 layer 字段的模块，根据 python_path 自动推导
        self._auto_derive_layers()

        # 6. [自动扫描发现] 扫描 src/common 下所有 BaseModule 子类
        #    这是 2 层映射架构的核心：配置用逻辑名，运行时自动发现真实位置
        self._auto_scan_base_modules()

        # 7. [概念等价注册表] 加载 concept_equivalence.yaml
        self._load_concept_equivalence()

        # 8. [变体接线组合注册表] 加载 concept_variants.yaml
        self._load_concept_variants()

        # 9. [冲突检测] 扫描结果中同名类出现在多个文件的情况
        self._detect_class_conflicts()

        self._is_loaded = True
        logger.info(
            f"配置联动完成: {len(self._modules)} 模块, "
            f"{len(self._alias_to_module)} 别名, "
            f"{len(self._shell_to_real)} 空壳衍射, "
            f"{len(self._scanned_classes)} 自动扫描类, "
            f"{len(self._equiv_alias_to_canonical)} 等价别名, "
            f"{len(self._variant_families)} 变体族, "
            f"{len(self._conflict_classes)} 冲突类"
        )

    def _load_concept_variants(self) -> None:
        """加载 concept_variants.yaml，建立变体族 → 变体接线配置映射"""
        var_path = PROJECT_ROOT / "configs" / "concept_variants.yaml"
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用/目标缺失 → 回退旧路径（L8 降级，不 crash）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("concept_variants", required=False)
            if _routed:
                var_path = Path(_routed)
        except Exception as e:
            logger.debug("_load_concept_variants 操作失败: %s", e)
        if not var_path.exists():
            logger.debug("concept_variants.yaml 不存在，跳过")
            return

        data = self._load_yaml(var_path)
        families = data.get('variant_families', {}) or {}

        for family_name, entry in families.items():
            if not isinstance(entry, dict):
                continue
            default_variant = entry.get('default', '')
            variants = entry.get('variants', {}) or {}

            self._variant_families[family_name] = {
                'default': default_variant,
                'description': entry.get('description', ''),
                'variants': variants,
            }

            for variant_name, vcfg in variants.items():
                if not isinstance(vcfg, dict):
                    continue
                cls_name = vcfg.get('class_name', '')
                key = f"{family_name}:{variant_name}"
                if cls_name:
                    self._variant_class_to_family[cls_name] = key
                vpath = vcfg.get('path', '')
                if vpath:
                    self._variant_path_to_family[vpath] = key

        logger.info(
            f"变体接线表加载完成: {len(self._variant_families)} 个变体族, "
            f"{len(self._variant_class_to_family)} 个变体类映射"
        )

    def _detect_class_conflicts(self) -> None:
        """检测同名类出现在多个文件中的冲突，按层级优先级选出权威版本"""
        layer_priority = [
            'L5_0_core', 'L5_1_system', 'L5_2_services',
            'L4_1_models', 'L4_0_engines',
            'L3_0_base', 'L3_1_data',
            'L2_0_tools', 'L1_0_definitions', 'L0_0_adapters',
        ]

        all_class_paths: Dict[str, List[str]] = {}
        for cls_name, mod_path in self._scanned_classes.items():
            all_class_paths.setdefault(cls_name, []).append(mod_path)

        for cls_name, paths in all_class_paths.items():
            if len(paths) <= 1:
                continue

            best_path = paths[0]
            best_priority = 999
            for p in paths:
                for i, layer in enumerate(layer_priority):
                    if layer in p and i < best_priority:
                        best_priority = i
                        best_path = p
                        break

            self._conflict_classes[cls_name] = paths
            self._scanned_classes[cls_name] = best_path

        if self._conflict_classes:
            logger.warning(
                f"冲突检测: 发现 {len(self._conflict_classes)} 个同名类冲突, "
                f"已按层级优先级选出权威版本"
            )

    def _infer_layer_from_path(self, python_path: str) -> int:
        """从 python_path 推断金字塔层级"""
        import re
        patterns = [
            (r'\bL5_\d', 5), (r'\bL4_\d', 4), (r'\bL3_\d', 3),
            (r'\bL2_\d', 2), (r'\bL1_\d', 1), (r'\bL0_\d', 0),
        ]
        for p, layer in patterns:
            if re.search(p, python_path):
                return layer
        return 4

    def _collect_new_equivalences(self, collector: Dict) -> None:
        """收集 @module 注释中的 equivalence 信息，准备写入 concept_equivalence.yaml"""
        for cls_name, mod_path in self._scanned_classes.items():
            for alias, acls in self._scanned_alias_to_class.items():
                if acls == cls_name and alias != cls_name:
                    canonical = cls_name
                    if canonical not in collector:
                        collector[canonical] = {
                            'canonical': canonical,
                            'aliases': [],
                            'preferred_path': mod_path,
                        }
                    if alias not in collector[canonical]['aliases']:
                        collector[canonical]['aliases'].append(alias)

    def _collect_new_variants(self, collector: Dict) -> None:
        """收集 @module 注释中的 variant 信息，准备写入 concept_variants.yaml"""
        for cls_name in self._scanned_classes:
            key = self._variant_class_to_family.get(cls_name, '')
            if not key or ':' not in key:
                continue
            family, variant = key.split(':', 1)
            if family not in collector:
                collector[family] = {
                    'default': variant,
                    'description': f'{family} variants',
                    'variants': {},
                }
            if variant not in collector[family]['variants']:
                vpath = self._variant_path_to_family.get('', '')
                cls_path = self._scanned_classes.get(cls_name, '')
                wiring = {}
                for vf, vdata in self._variant_families.items():
                    if vf == family:
                        existing = vdata.get('variants', {}).get(variant, {})
                        if existing:
                            wiring = existing.get('wiring', {})
                            if not cls_path:
                                cls_path = existing.get('path', '')
                        break
                collector[family]['variants'][variant] = {
                    'class_name': cls_name,
                    'path': cls_path,
                    'base_class': 'BaseModule',
                    'status': 'active',
                    'generation': 1,
                    'wiring': wiring,
                    'note': f'Auto-registered from {cls_name}',
                }

    def _append_to_registry(self, new_entries: List[Dict]) -> None:
        """将新模块追加写入 module_registry 切片（目录优先，单文件回退由 sharding 处理）"""
        try:
            added = sharding.append_modules(new_entries)
            logger.info(f"追加 {added} 个模块到 module_registry 切片")
        except Exception as e:
            logger.error(f"写入 module_registry 切片失败: {e}")

    def _append_to_equivalence(self, new_entries: Dict) -> None:
        """将新等价关系追加写入 concept_equivalence.yaml"""
        equiv_path = PROJECT_ROOT / "configs" / "concept_equivalence.yaml"
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用/目标缺失 → 回退旧路径（L8 降级，不 crash）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("concept_equivalence", required=False)
            if _routed:
                equiv_path = Path(_routed)
        except Exception as e:
            logger.debug("_append_to_equivalence 操作失败: %s", e)
        if not equiv_path.exists():
            return

        existing = self._load_yaml(equiv_path)
        equivalences = existing.get('equivalences', {}) or {}

        added = 0
        for canonical, entry in new_entries.items():
            if canonical not in equivalences:
                equivalences[canonical] = {
                    'canonical': entry['canonical'],
                    'aliases': entry['aliases'],
                    'preferred_path': entry['preferred_path'],
                    'auto_registered': True,
                }
                added += 1

        if added > 0:
            existing['equivalences'] = equivalences
            try:
                with open(equiv_path, 'w', encoding='utf-8') as f:
                    yaml.dump(existing, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                logger.info(f"追加 {added} 个等价关系到 concept_equivalence.yaml")
            except Exception as e:
                logger.error(f"写入 concept_equivalence.yaml 失败: {e}")

    def _append_to_variants(self, new_entries: Dict) -> None:
        """将新变体追加写入 concept_variants.yaml"""
        var_path = PROJECT_ROOT / "configs" / "concept_variants.yaml"
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用/目标缺失 → 回退旧路径（L8 降级，不 crash）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("concept_variants", required=False)
            if _routed:
                var_path = Path(_routed)
        except Exception as e:
            logger.debug("_append_to_variants 操作失败: %s", e)
        if not var_path.exists():
            return

        existing = self._load_yaml(var_path)
        families = existing.get('variant_families', {}) or {}

        added = 0
        for family_name, entry in new_entries.items():
            if family_name not in families:
                families[family_name] = {
                    'default': entry['default'],
                    'description': entry['description'],
                    'variants': entry['variants'],
                    'auto_registered': True,
                }
                added += 1
            else:
                existing_family = families[family_name]
                existing_variants = existing_family.get('variants', {})
                for vname, vdata in entry.get('variants', {}).items():
                    if vname not in existing_variants:
                        existing_variants[vname] = vdata
                        added += 1

        if added > 0:
            existing['variant_families'] = families
            try:
                with open(var_path, 'w', encoding='utf-8') as f:
                    yaml.dump(existing, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                logger.info(f"追加 {added} 个变体到 concept_variants.yaml")
            except Exception as e:
                logger.error(f"写入 concept_variants.yaml 失败: {e}")

    # ── 查询 API ─────────────────────────────────────

    def get_variant(self, family_name: str, variant_name: str = None) -> Optional[Dict]:
        """
        获取变体族的接线配置。概念变体 = 不同的接线组合。

        Args:
            family_name: 变体族名（如 'four_head_attention'）
            variant_name: 变体名（如 'optimized'），不传则用 default

        Returns:
            变体配置字典（class_name, path, wiring, status 等），找不到返回 None
        """
        if family_name not in self._variant_families:
            return None

        family = self._variant_families[family_name]
        if variant_name is None:
            variant_name = family.get('default', '')

        variants = family.get('variants', {})
        if variant_name not in variants:
            return None

        return variants[variant_name]

    def resolve_class(self, class_name: str) -> Optional[object]:
        """
        从类名 → 实际类对象。
        例: resolve_class("FourHeadAttention") → <class FourHeadAttention>
        """
        module_path = self._class_to_module.get(class_name)
        if module_path:
            try:
                mod = __import__(module_path, fromlist=[class_name])
                if hasattr(mod, class_name):
                    return getattr(mod, class_name)
            except Exception as e:
                logger.debug(f"类 {class_name} 从 {module_path} 导入失败: {e}")

        if class_name in self._scanned_classes:
            module_path = self._scanned_classes[class_name]
            try:
                mod = __import__(module_path, fromlist=[class_name])
                if hasattr(mod, class_name):
                    return getattr(mod, class_name)
            except Exception as e:
                logger.debug(f"[自动扫描] 类 {class_name} 从 {module_path} 导入失败: {e}")

        for mod_name, mod in list(sys.modules.items()):
            if hasattr(mod, class_name):
                cls = getattr(mod, class_name)
                if isinstance(cls, type):
                    logger.debug(f"类 {class_name} 在 {mod_name} 中找到")
                    return cls
        return None

    def get_all_registered_modules(self) -> List[str]:
        """返回所有已注册的 module_id 列表"""
        return list(self._modules.keys())

    def get_all_aliases(self) -> Dict[str, str]:
        """返回别名→真实名映射"""
        return dict(self._alias_to_module)

    def get_all_shell_mappings(self) -> Dict[str, str]:
        """返回 shell_path → real_path 映射"""
        return dict(self._shell_to_real)

    # ── 联动诊断 ─────────────────────────────────────

    def diagnose_gaps(self) -> Dict[str, Any]:
        """
        找出"在空壳或别名中存在、但 module_integration 未注册"的模块。
        即: 有实现但没被配置启动的模块 —— 这是用户关心的核心问题!
        """
        gaps = []

        # 方法 A: shell_resolution 中有真实实现但 module_integration 未注册
        for shell_path, real_path in self._shell_to_real.items():
            # 从 shell_path 推断可能的 module_id
            module_id_candidates = [
                shell_path,                           # 完整路径
                shell_path.split('.')[-1],            # 最后一段
                shell_path.replace('.', '_'),         # 替换为下划线
                real_path,
                real_path.split('.')[-1],
            ]
            # 也尝试从 shell_config 中提取 class_name
            entry = self._shell_config.get('resolutions', {}).get(shell_path, {})
            if isinstance(entry, dict) and entry.get('class_name'):
                module_id_candidates.append(entry['class_name'])

            found = False
            for c in module_id_candidates:
                if c in self._modules:
                    found = True
                    break
                for mid, cfg in self._modules.items():
                    if isinstance(cfg, dict) and c in str(cfg.get('python_path', '')):
                        found = True
                        break

            if not found:
                # 发现未注册但有真实实现的模块
                entry = self._shell_config.get('resolutions', {}).get(shell_path, {})
                class_name = entry.get('class_name', '') if isinstance(entry, dict) else ''
                gaps.append({
                    'type': 'shell_not_registered',
                    'shell_path': shell_path,
                    'real_path': real_path,
                    'class_name': class_name,
                    'suggested_module_id': shell_path.replace('common.L4_1_models.', '').replace('.', '_'),
                })

        # 方法 B: alias_registry 中存在但 module_integration 未注册
        for alias, real in self._alias_to_module.items():
            if real not in self._modules and alias not in self._modules:
                # 检查是否这个别名已经通过其他方式被使用
                already_covered = False
                for mid, cfg in self._modules.items():
                    if isinstance(cfg, dict):
                        pp = str(cfg.get('python_path', ''))
                        if real in pp or alias in pp:
                            already_covered = True
                            break

                if not already_covered:
                    gaps.append({
                        'type': 'alias_not_registered',
                        'alias': alias,
                        'real_name': real,
                        'suggested_module_id': alias,
                    })

        return {
            'total_gaps': len(gaps),
            'gaps': gaps[:50],  # 限制长度
            'total_modules': len(self._modules),
            'total_aliases': len(self._alias_to_module),
            'total_shells': len(self._shell_to_real),
        }

    # ── 自动补全: 为 gap 模块注册到 IntegrationOrchestrator ──

    def auto_register_missing_modules(self, orchestrator) -> List[str]:
        """
        将有真实实现但未在 module_integration.yaml 中注册的模块，
        自动创建内存中的注册条目。
        返回实际注册的 module_id 列表。
        """
        gaps = self.diagnose_gaps()['gaps']
        registered = []

        for gap in gaps:
            module_id = gap['suggested_module_id']
            real_path = gap.get('real_path', module_id)
            class_name = gap.get('class_name', '')

            # 尝试动态导入验证是否可加载
            try:
                mod = __import__(real_path, fromlist=['*'])
                # 尝试实例化类
                if class_name and hasattr(mod, class_name):
                    try:
                        cls = getattr(mod, class_name)
                        instance = cls()
                        # 成功! 记录为可注册模块
                        registered.append(module_id)
                        logger.debug(f"自动注册: {module_id} → {real_path}.{class_name}")
                    except Exception as e:
                        logger.debug(f"实例化失败 {class_name}: {e}")
                else:
                    # 即使没有类，也可能是函数集合模块，可注册
                    registered.append(module_id)
                    logger.debug(f"自动注册函数集合: {module_id} → {real_path}")
            except Exception as e:
                logger.debug(f"导入失败 {real_path}: {e}")

        logger.info(f"自动补全: {len(registered)} 个遗漏模块已可激活")
        return registered

    # ── 状态报告 ─────────────────────────────────────

    def report(self) -> Dict[str, Any]:
        gaps_info = self.diagnose_gaps()
        return {
            'integration_config': str(self.integration_path),
            'alias_config': str(self.alias_path),
            'shell_config': str(self.shell_path),
            'registered_modules': gaps_info['total_modules'],
            'aliases': gaps_info['total_aliases'],
            'shell_mappings': gaps_info['total_shells'],
            'gaps_total': gaps_info['total_gaps'],
            'missing_modules': [g['suggested_module_id'] for g in gaps_info['gaps'][:20]],
        }

    # ── 金字塔层级治理 ───────────────────────────────

    def get_layer_stats(self) -> Dict[int, Dict[str, Any]]:
        """统计各金字塔层级的模块分布"""
        stats = {}
        for mod_id, mod_cfg in self._modules.items():
            if not isinstance(mod_cfg, dict):
                continue
            layer = mod_cfg.get('layer', 4)
            if layer not in stats:
                stats[layer] = {'count': 0, 'modules': []}
            stats[layer]['count'] += 1
            if len(stats[layer]['modules']) < 10:
                stats[layer]['modules'].append(mod_id)
        return stats

    def validate_pyramid_dependencies(self) -> List[Dict[str, Any]]:
        """
        校验模块依赖是否符合金字塔架构规则:
          - L1 不能依赖 L2+
          - L2 不能依赖 L3+
          - 低层级不能依赖高层级
        返回违规列表
        """
        violations = []
        layer_names = {
            0: 'L0 adapters', 1: 'L1 definitions', 2: 'L2 toolkit',
            3: 'L3 foundation', 4: 'L4 engines', 5: 'L5 runtime', 6: 'L6 business'
        }

        for mod_id, mod_cfg in self._modules.items():
            if not isinstance(mod_cfg, dict):
                continue
            my_layer = mod_cfg.get('layer', 4)
            python_path = mod_cfg.get('python_path', '')

            # 检查 python_path 中是否引用了更低层级
            # 例如 L1 模块的 python_path 中出现 L2/L3/L4 等
            layer_patterns = [
                (0, r'\bL0_\d'),
                (1, r'\bL1_\d'),
                (2, r'\bL2_\d'),
                (3, r'\bL3_\d'),
                (4, r'\bL4_\d'),
                (5, r'\bL5_\d'),
            ]
            for dep_layer, pattern in layer_patterns:
                if dep_layer > my_layer:
                    # 发现依赖了更高层级 → 违规
                    if __import__('re').search(pattern, python_path):
                        violations.append({
                            'module_id': mod_id,
                            'my_layer': f"L{my_layer} {layer_names.get(my_layer, '')}",
                            'dep_layer': f"L{dep_layer} {layer_names.get(dep_layer, '')}",
                            'python_path': python_path,
                            'violation': f"{layer_names.get(my_layer, f'L{my_layer}')} 依赖了 {layer_names.get(dep_layer, f'L{dep_layer}')}",
                        })
        return violations

    # ── 全流程自动注册入口 ───────────────────────────

    def full_auto_register(self, auto_write: bool = True) -> Dict[str, Any]:
        """
        全流程自动注册: 系统启动时一键完成所有模块发现和注册。

        流程:
          1. 重新扫描所有 BaseModule 子类
          2. 自动检测同名类冲突并解决
          3. 将新模块写入 module_registry.yaml
          4. 将新的等价关系写入 concept_equivalence.yaml
          5. 将新的变体接线写入 concept_variants.yaml
          6. 回填已有模块的 brain_region / class_name 字段
          7. 更新内部索引

        Args:
            auto_write: 是否写回配置文件 (False 为 dry-run 模式)

        Returns:
            注册结果摘要
        """
        if not auto_write:
            existing = sharding.load_registry_modules()
            existing_ids = {m.get('module_id', '') for m in existing if isinstance(m, dict)}
            new_count = sum(1 for cid in self._scanned_class_to_moduleid
                          if cid not in existing_ids)
            return {
                'mode': 'dry_run',
                'scanned_classes': len(self._scanned_classes),
                'would_register': new_count,
                'conflicts': len(self._conflict_classes),
            }

        sync_result = self.auto_sync_registry()

        backfill_count = self.backfill_registry_fields()

        self._scanned_classes = {}
        self._scanned_name_to_path = {}
        self._scanned_path_to_class = {}
        self._scanned_moduleid_to_path = {}
        self._scanned_class_to_moduleid = {}
        self._scanned_class_type = {}
        self._scanned_class_layer = {}
        self._scanned_class_description = {}
        self._scanned_alias_to_class = {}
        self._equiv_alias_to_canonical = {}
        self._equiv_canonical_to_path = {}
        self._variant_families = {}
        self._variant_class_to_family = {}
        self._variant_path_to_family = {}
        self._conflict_classes = {}

        self._auto_scan_base_modules()
        self._load_concept_equivalence()
        self._load_concept_variants()
        self._detect_class_conflicts()

        self._rebuild_modules_index_from_registry()

        layer_stats = self.get_layer_stats()
        total_by_layer = {str(k): v['count'] for k, v in layer_stats.items()}

        result = {
            'status': 'ok',
            'scanned_classes': len(self._scanned_classes),
            'registered_modules': len(self._modules),
            'new_modules': sync_result.get('new_modules', 0),
            'new_equivalences': sync_result.get('new_equivalences', 0),
            'new_variants': sync_result.get('new_variants', 0),
            'backfilled_modules': backfill_count,
            'conflicts_resolved': len(self._conflict_classes),
            'layer_distribution': total_by_layer,
            'brain_region_distribution': self._get_brain_region_distribution(),
        }

        logger.info(
            f"全流程自动注册完成: {result['registered_modules']} 模块, "
            f"{result['new_modules']} 新增, "
            f"{result['backfilled_modules']} 回填脑区, "
            f"层级分布: {total_by_layer}"
        )
        return result

    def _backfill_module_fields(self, mod_entry: Dict) -> bool:
        """回填单个模块缺失字段（brain_region/class_name/layer），返回是否变更。

        Phase 10-补丁17 提取复用：backfill_registry_fields 对切片/单文件共用。
        """
        python_path = mod_entry.get('python_path', '')
        if not python_path:
            return False
        # ① _UNAVAILABLE_ 哨兵为手工占位，禁止回填覆盖（保留人工真源）
        if str(python_path).startswith('_UNAVAILABLE_'):
            return False

        changed = False

        if not mod_entry.get('brain_region'):
            mod_entry['brain_region'] = self._infer_brain_region(
                python_path, class_name=mod_entry.get('class_name', '')
            )
            changed = True

        if not mod_entry.get('class_name'):
            last_part = python_path.split('.')[-1]
            # 从扫描结果中查找匹配
            for cls_name, mod_path in self._scanned_classes.items():
                if mod_path == python_path:
                    mod_entry['class_name'] = cls_name
                    break
            if not mod_entry.get('class_name'):
                mod_entry['class_name'] = last_part
            changed = True

        if not mod_entry.get('layer'):
            mod_entry['layer'] = self._infer_layer_from_path(python_path)
            changed = True

        return changed

    def backfill_registry_fields(self) -> int:
        """
        回填 module_registry（切片目录优先，单文件回退）已有模块的缺失字段:
          - brain_region: 从 python_path 推断
          - class_name: 从 path 末尾或扫描结果推断
          - layer: 从 path 推断

        只回填缺失的字段，不覆盖已有值。

        Returns:
            被更新的模块数量
        """
        shards = list(sharding.iter_shards())
        if not shards:
            # 切片目录缺失 → 回退单文件（L8 降级）
            legacy = sharding.LEGACY_FILE
            if not legacy.exists():
                return 0
            reg_data = self._load_yaml(legacy)
            modules = reg_data.get('modules', []) or []
            import copy
            _before_data = copy.deepcopy(reg_data)
            _before = copy.deepcopy(modules)
            updated = sum(1 for m in modules if self._backfill_module_fields(m))
            # 内容守卫：回填触发但内容无实际差异（非幂等触发）→ 不写盘不更新时间戳
            if updated > 0 and _before != modules:
                if sharding.protect_if_hand_edited(legacy.name, _before_data, updated):
                    return updated
                if '_meta' not in reg_data:
                    reg_data['_meta'] = {}
                reg_data['_meta']['backfilled_at'] = __import__('datetime').datetime.now().isoformat()
                reg_data['_meta']['total'] = len(modules)
                sharding.stamp_auto_watermark(reg_data)
                try:
                    sharding.write_shard(legacy, reg_data)
                    logger.info(f"回填 {updated} 个模块的字段（单文件回退）")
                except Exception as e:
                    logger.error(f"回填 module_registry.yaml 失败: {e}")
                    return 0
            return updated

        updated_total = 0
        protected_total = 0
        for path, reg_data in shards:
            modules = reg_data.get('modules', []) or []
            import copy
            _before_data = copy.deepcopy(reg_data)
            _before = copy.deepcopy(modules)
            updated = sum(1 for m in modules if self._backfill_module_fields(m))
            # 内容守卫：回填触发但内容无实际差异（非幂等触发）→ 不写盘不更新时间戳
            if updated > 0 and _before != modules:
                if sharding.protect_if_hand_edited(path.name, _before_data, updated):
                    protected_total += updated
                    continue
                if '_meta' not in reg_data:
                    reg_data['_meta'] = {}
                reg_data['_meta']['backfilled_at'] = __import__('datetime').datetime.now().isoformat()
                reg_data['_meta']['total'] = len(modules)
                sharding.stamp_auto_watermark(reg_data)
                try:
                    sharding.write_shard(path, reg_data)
                    updated_total += updated
                except Exception as e:
                    logger.error(f"回填切片 {path.name} 失败: {e}")
                    return updated_total

        if updated_total > 0:
            logger.info(f"回填 {updated_total} 个模块的 brain_region/class_name/layer 字段")
        return updated_total

    def _rebuild_modules_index_from_registry(self) -> None:
        """从 module_registry（切片目录优先，单文件回退）重新构建 _modules 索引

        以注册表为准，始终用 YAML 中的最新数据覆盖内存索引。
        """
        reg_modules = sharding.load_registry_modules()
        if not reg_modules:
            return

        registry_ids = set()
        for mod_entry in reg_modules:
            if not isinstance(mod_entry, dict):
                continue
            mod_id = mod_entry.get('module_id', '')
            python_path = mod_entry.get('python_path', '')
            if not mod_id or not python_path:
                continue

            registry_ids.add(mod_id)
            brain_region = self._infer_brain_region(
                python_path, class_name=mod_entry.get('class_name', '')
            )
            if brain_region == 'association' and mod_entry.get('brain_region'):
                existing = mod_entry.get('brain_region')
                if existing and existing != 'association':
                    brain_region = existing
            entry = {
                'python_path': python_path,
                'class_name': mod_entry.get('class_name', ''),
                'description': mod_entry.get('description', ''),
                'module_type': mod_entry.get('module_type', ''),
                'layer': mod_entry.get('layer', 4),
                'aliases': mod_entry.get('aliases', []),
                'parent_id': mod_entry.get('parent_id', ''),
                'brain_region': brain_region,
                'source': 'module_registry',
            }
            self._modules[mod_id] = entry

        stale = [mid for mid in self._modules if mid not in registry_ids
                 and self._modules[mid].get('source') == 'module_registry']
        for mid in stale:
            del self._modules[mid]

    def _get_brain_region_distribution(self) -> Dict[str, int]:
        """统计各脑区的模块分布"""
        dist = {}
        for mod_id, mod_cfg in self._modules.items():
            if not isinstance(mod_cfg, dict):
                continue
            region = mod_cfg.get('brain_region', 'association')
            dist[region] = dist.get(region, 0) + 1
        return dist

    def get_modules_by_brain_region(self, region: str) -> List[Dict[str, Any]]:
        """按脑区查询模块"""
        result = []
        for mod_id, mod_cfg in self._modules.items():
            if not isinstance(mod_cfg, dict):
                continue
            if mod_cfg.get('brain_region') == region:
                result.append({
                    'module_id': mod_id,
                    'python_path': mod_cfg.get('python_path', ''),
                    'class_name': mod_cfg.get('class_name', ''),
                    'layer': mod_cfg.get('layer', 4),
                    'description': mod_cfg.get('description', ''),
                })
        return result
