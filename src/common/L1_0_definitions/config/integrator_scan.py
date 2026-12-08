# -*- coding: utf-8 -*-
"""
ConfigIntegratorScanMixin — 模块扫描与注册表同步（从 integrator.py 拆分）
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from common.L1_0_definitions.config.module_registry import sharding
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)


class ConfigIntegratorScanMixin:
    """模块扫描与注册表同步方法"""

    def _auto_derive_layers(self) -> None:
        """对没有 layer 字段的模块，根据 python_path 自动推导金字塔层级"""
        import re
        # 精确匹配 L0~L6 命名约定
        layer_patterns = [
            (r'\bL0_\d', 0),
            (r'\bL1_\d', 1),
            (r'\bL2_\d', 2),
            (r'\bL3_\d', 3),
            (r'\bL4_\d', 4),
            (r'\bL5_\d', 5),
        ]
        # 语义回退
        semantic_patterns = [
            (r'^systems\.(tian\w+)', 6),
            (r'\b(orchestrator|bootstrap|runtime)\b', 5),
            (r'\b(modeling|engines|cognitive|perception|vision|audio|training|models)\b', 4),
            (r'\b(foundation|baseclasses|\.base\b|abstract|mixin)\b', 3),
            (r'\b(tools|toolkit|utils|connectors|loader|path)\b', 2),
            (r'\b(definitions|constants|types|enums|config)\b', 1),
        ]
        derived = 0
        for mod_id, mod_cfg in self._modules.items():
            if not isinstance(mod_cfg, dict):
                continue
            if mod_cfg.get('layer') is not None:
                continue
            python_path = mod_cfg.get('python_path', '')
            layer = None
            for pattern, lyr in layer_patterns:
                if re.search(pattern, python_path):
                    layer = lyr
                    break
            if layer is None:
                text = f"{python_path} {mod_id} {mod_cfg.get('description', '')}"
                for pattern, lyr in semantic_patterns:
                    if re.search(pattern, text, re.IGNORECASE):
                        layer = lyr
                        break
            if layer is None:
                layer = 4  # 默认 L4 engines
            mod_cfg['layer'] = layer
            derived += 1
        if derived > 0:
            logger.info(f"自动推导 {derived} 个模块的 layer 字段")

    def _auto_scan_base_modules(self) -> None:
        """
        自动扫描 src/common 下所有 Python 文件，提取 BaseModule 子类。
        建立多重索引：类名、逻辑名(蛇形)、路径片段 → 真实 python_path。

        这是 2 层映射架构的核心：配置永远用稳定逻辑名，
        运行时通过自动扫描找到真实代码位置，金字塔重构无需改配置。

        v2.0 新增：解析类 docstring 中的 @module: 注释标记，
        自动同步 module_id、aliases、equivalence、variant 等元信息，
        实现"代码注释即配置"，金字塔重构只改注释，配置自动更新。
        """
        import re
        import ast
        import os
        import yaml
        from pathlib import Path

        src_root = PROJECT_ROOT / "src" / "common"
        if not src_root.exists():
            logger.warning(f"自动扫描目录不存在: {src_root}")
            return

        def _camel_to_snake(name: str) -> str:
            s1 = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', name)
            return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s1).lower()

        def _parse_module_docstring(node: ast.ClassDef) -> dict:
            """从类的 docstring 中解析 @module: YAML 块。"""
            docstring = ast.get_docstring(node)
            if not docstring:
                return {}
            lines = docstring.split('\n')
            in_module_block = False
            block_lines = []
            base_indent = 0
            for line in lines:
                stripped = line.strip()
                if stripped.startswith('@module:'):
                    in_module_block = True
                    base_indent = len(line) - len(line.lstrip())
                    continue
                if in_module_block:
                    if stripped == '' or stripped.startswith('@'):
                        if block_lines:
                            break
                        continue
                    current_indent = len(line) - len(line.lstrip())
                    if current_indent <= base_indent and stripped:
                        break
                    block_lines.append(line[base_indent + 2:])
            if not block_lines:
                return {}
            try:
                result = yaml.safe_load('\n'.join(block_lines))
                return result if isinstance(result, dict) else {}
            except Exception as e:  # noqa: BLE001
                handle_init_error("integrator_scan_docstring", e, logger=logger)
                return {}

        scanned = 0
        base_module_names = set()
        annotated = 0
        equiv_from_annotations = {}
        variants_from_annotations = {}

        for py_file in sorted(src_root.rglob("*.py")):
            rel_path = py_file.relative_to(PROJECT_ROOT / "src")
            module_path = str(rel_path.with_suffix('')).replace(os.sep, '.')

            # ② 包 vs 模块区分（P 项③根治）：
            # __init__.py 是包命名空间文件，其模块路径必须归一化为包路径，
            # 去掉尾部 ".__init__"，否则会登记成不可导入的幽灵模块
            # （common.xxx.pkg.__init__），与人工真源（common.xxx.pkg）不一致。
            # 类本身（如包内定义的 BaseModule 子类）仍会被发现，不丢真组件。
            if module_path.endswith(".__init__"):
                module_path = module_path[: -len(".__init__")]

            try:
                with open(py_file, 'r', encoding='utf-8-sig') as f:
                    source = f.read()
                tree = ast.parse(source, filename=str(py_file))
            except Exception as e:  # noqa: BLE001
                handle_init_error("integrator_scan_file", e, logger=logger)
                continue

            file_has_base_module = False
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue

                class_name = node.name
                bases = []
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        bases.append(base.id)
                    elif isinstance(base, ast.Attribute):
                        bases.append(base.attr)

                has_base_module = 'BaseModule' in bases
                meta = _parse_module_docstring(node)
                has_module_annotation = bool(meta)

                # 检测类体中是否有 _tiandao_meta 赋值 (如 brain_core.py 中的子模块)
                has_tiandao_meta = False
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if isinstance(target, ast.Name) and target.id == '_tiandao_meta':
                                has_tiandao_meta = True
                                break
                    elif isinstance(stmt, ast.AnnAssign):
                        if isinstance(stmt.target, ast.Name) and stmt.target.id == '_tiandao_meta':
                            has_tiandao_meta = True
                            break
                    if has_tiandao_meta:
                        break

                is_module = has_base_module or has_module_annotation or has_tiandao_meta

                if not is_module:
                    continue

                if not has_base_module and not has_module_annotation and not has_tiandao_meta:
                    continue

                if has_base_module:
                    base_module_names.add(class_name)

                file_has_base_module = True
                self._scanned_classes[class_name] = module_path
                self._scanned_path_to_class[module_path] = class_name

                snake_name = _camel_to_snake(class_name)
                self._scanned_name_to_path[snake_name] = module_path

                short_name = snake_name
                for suffix in ['_engine', '_system', '_processor', '_module', '_core']:
                    if short_name.endswith(suffix):
                        short_name = short_name[:-len(suffix)]
                        if short_name and short_name not in self._scanned_name_to_path:
                            self._scanned_name_to_path[short_name] = module_path
                        break

                meta = _parse_module_docstring(node)
                if meta:
                    annotated += 1
                    module_id = meta.get('module_id', '')
                    if module_id:
                        self._scanned_moduleid_to_path[module_id] = module_path
                        self._scanned_class_to_moduleid[class_name] = module_id
                    mtype = meta.get('type', '')
                    if mtype:
                        self._scanned_class_type[class_name] = mtype
                    layer = meta.get('layer')
                    if layer is not None:
                        self._scanned_class_layer[class_name] = layer
                    description = meta.get('description', '')
                    if description:
                        self._scanned_class_description[class_name] = description
                    aliases = meta.get('aliases', []) or []
                    for alias in aliases:
                        self._scanned_alias_to_class[alias] = class_name
                        alias_snake = _camel_to_snake(alias) if re.search(r'[A-Z]', alias) else alias
                        if alias_snake and alias_snake not in self._scanned_name_to_path:
                            self._scanned_name_to_path[alias_snake] = module_path
                    equivalence = meta.get('equivalence', '')
                    if equivalence and aliases:
                        if equivalence not in equiv_from_annotations:
                            equiv_from_annotations[equivalence] = {
                                'canonical': class_name,
                                'aliases': set(),
                                'preferred_path': module_path,
                            }
                        for alias in aliases:
                            equiv_from_annotations[equivalence]['aliases'].add(alias)
                    vfamily = meta.get('variant_family', '')
                    vname = meta.get('variant_name', '')
                    if vfamily and vname:
                        wiring = {}
                        for key in ['init_params', 'forward_params', 'requires_modules']:
                            if key in meta:
                                wiring[key] = meta[key]
                        if vfamily not in variants_from_annotations:
                            variants_from_annotations[vfamily] = {
                                'default': vname,
                                'description': meta.get('description', f'{vfamily} variants'),
                                'variants': {},
                            }
                        variants_from_annotations[vfamily]['variants'][vname] = {
                            'class_name': class_name,
                            'path': module_path,
                            'base_class': bases[0] if bases else 'BaseModule',
                            'status': meta.get('status', 'active'),
                            'generation': meta.get('generation', 1),
                            'wiring': wiring,
                            'note': meta.get('description', ''),
                        }

                base_module_names.add(class_name)
                scanned += 1

        for cls_name, mod_path in self._scanned_classes.items():
            if cls_name not in self._class_to_module:
                self._class_to_module[cls_name] = mod_path

        for equiv_name, entry in equiv_from_annotations.items():
            if equiv_name not in self._equiv_alias_to_canonical:
                canonical = entry['canonical']
                aliases = list(entry['aliases'])
                preferred = entry['preferred_path']
                self._equiv_canonical_to_path[canonical] = preferred
                for alias in aliases:
                    self._equiv_alias_to_canonical[alias] = canonical
                if canonical not in self._equiv_canonical_to_path:
                    self._equiv_canonical_to_path[canonical] = preferred

        for vfamily, fdata in variants_from_annotations.items():
            if vfamily not in self._variant_families:
                self._variant_families[vfamily] = fdata
                for vname, vdata in fdata.get('variants', {}).items():
                    key = f"{vfamily}:{vname}"
                    self._variant_class_to_family[vdata['class_name']] = key
                    self._variant_path_to_family[vdata['path']] = key

        logger.info(
            f"自动扫描完成: 发现 {scanned} 个候选模块类, "
            f"{len(base_module_names)} 个 BaseModule 子类, "
            f"{len(self._scanned_name_to_path)} 个逻辑名索引, "
            f"{annotated} 个 @module 注释标记"
        )

    def _load_concept_equivalence(self) -> None:
        """加载 concept_equivalence.yaml，建立等价别名 → 权威类名映射"""
        equiv_path = PROJECT_ROOT / "configs" / "concept_equivalence.yaml"
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用/目标缺失 → 回退旧路径（L8 降级，不 crash）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("concept_equivalence", required=False)
            if _routed:
                equiv_path = Path(_routed)
        except Exception as e:  # noqa: BLE001
            handle_init_error("integrator_scan_equiv_router", e, logger=logger)
            logger.debug("_load_concept_equivalence 操作失败: %s", e)
        if not equiv_path.exists():
            logger.debug("concept_equivalence.yaml 不存在，跳过")
            return

        data = self._load_yaml(equiv_path)
        equivalences = data.get('equivalences', {}) or {}

        for equiv_name, entry in equivalences.items():
            if not isinstance(entry, dict):
                continue
            canonical = entry.get('canonical', '')
            aliases = entry.get('aliases', []) or []
            preferred = entry.get('preferred_path', '')

            if canonical:
                self._equiv_alias_to_canonical[equiv_name] = canonical
                self._equiv_alias_to_canonical[canonical] = canonical
                for alias in aliases:
                    self._equiv_alias_to_canonical[alias] = canonical

                if preferred:
                    self._equiv_canonical_to_path[canonical] = preferred

        logger.info(f"概念等价表加载完成: {len(self._equiv_alias_to_canonical)} 个别名映射")

    def auto_sync_registry(self) -> Dict[str, Any]:
        """
        自动注册核心: 将扫描到的模块写回 module_registry.yaml,
        同时联动 concept_equivalence.yaml 和 concept_variants.yaml。

        这是"启动即注册"的核心入口:
          1. 扫描到但未在 module_registry.yaml 中的模块 → 追加写入
          2. 有 @module 注释但未在 concept_equivalence 中的 → 追加等价关系
          3. 有 variant_family 注释但未在 concept_variants 中的 → 追加变体

        Returns:
            {"new_modules": N, "new_equivalences": N, "new_variants": N, "conflicts_resolved": N}
        """
        import re
        import os

        existing_modules = sharding.load_registry_modules()
        if not existing_modules:
            logger.warning("module_registry 无模块（切片目录/单文件均缺失），跳过自动同步")
            return {"new_modules": 0, "new_equivalences": 0, "new_variants": 0}

        existing_module_ids = set()
        existing_class_names = set()
        existing_python_paths = set()
        for m in existing_modules:
            if isinstance(m, dict):
                mid = m.get('module_id', '')
                cn = m.get('class_name', '')
                pp = m.get('python_path', '')
                if mid:
                    existing_module_ids.add(mid)
                if cn:
                    existing_class_names.add(cn)
                if pp:
                    existing_python_paths.add(pp)

        new_entries = []
        new_equiv_entries = {}
        new_variant_entries = {}

        for cls_name, mod_path in self._scanned_classes.items():
            # 按类名去重; 同一文件中的多个类允许注册(如 brain_core.py)
            if cls_name in existing_class_names:
                continue

            # ① 防御：永不把 _UNAVAILABLE_ 占位/概念壳登记为真实模块
            if str(mod_path).startswith('_UNAVAILABLE_') or str(cls_name).startswith('_UNAVAILABLE_'):
                continue

            module_id = self._scanned_class_to_moduleid.get(cls_name, '')

            if not module_id:
                snake = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', cls_name)
                snake = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', snake).lower()
                module_id = snake

            if module_id in existing_module_ids:
                continue

            class_name = cls_name
            brain_region = self._infer_brain_region(mod_path, class_name=cls_name)
            layer = self._scanned_class_layer.get(cls_name, self._infer_layer_from_path(mod_path))
            mtype = self._scanned_class_type.get(cls_name, 'submodule')
            description = self._scanned_class_description.get(cls_name, f'{cls_name} 模块')
            aliases = [cls_name]
            for alias, acls in self._scanned_alias_to_class.items():
                if acls == cls_name and alias not in aliases:
                    aliases.append(alias)

            entry = {
                'module_id': module_id,
                'python_path': mod_path,
                'class_name': class_name,
                'module_type': mtype,
                'description': description,
                'layer': layer,
                'aliases': aliases,
                'brain_region': brain_region,
                'auto_registered': True,
            }
            new_entries.append(entry)
            existing_module_ids.add(module_id)
            existing_class_names.add(class_name)
            existing_python_paths.add(mod_path)

            if module_id not in self._modules:
                self._modules[module_id] = {
                    'python_path': mod_path,
                    'class_name': class_name,
                    'description': description,
                    'module_type': mtype,
                    'layer': layer,
                    'aliases': aliases,
                    'brain_region': brain_region,
                    'source': 'auto_scan',
                }

        self._collect_new_equivalences(new_equiv_entries)
        self._collect_new_variants(new_variant_entries)

        if new_entries:
            self._append_to_registry(new_entries)

        if new_equiv_entries:
            self._append_to_equivalence(new_equiv_entries)

        if new_variant_entries:
            self._append_to_variants(new_variant_entries)

        result = {
            "new_modules": len(new_entries),
            "new_equivalences": len(new_equiv_entries),
            "new_variants": len(new_variant_entries),
            "total_scanned": len(self._scanned_classes),
            "total_registered": len(self._modules),
        }

        logger.info(
            f"自动注册完成: 新增 {result['new_modules']} 个模块, "
            f"{result['new_equivalences']} 个等价关系, "
            f"{result['new_variants']} 个变体"
        )
        return result
