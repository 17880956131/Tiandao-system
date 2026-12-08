# -*- coding: utf-8 -*-
"""
模块自动发现与接入系统 — 新建模块零配置自动接入

核心理念: 模块通过 _tiandao_meta 类属性声明接入元数据，
系统在启动时自动发现、提取、生成配置并注册。

使用方式（模块开发者只需添加一个类属性）:

    class MyNewModule:
        _tiandao_meta = {
            "name": "my_new_module",
            "brain_region": "prefrontal_cortex",
            "brain_function": "我的新模块功能描述",
            "capabilities": ["reasoning", "planning"],
            "call_site": "cognitive_post",
            "call_method": "process",
            "call_interval": 5,
            "priority": 100,
            "pyramid_direction": "down",
            "target_system": "metacognition_system",
            "init_args": {"param1": 10},
            "requires": ["other_module"],
        }
        
        def process(self, state):
            # 模块逻辑
            return result

扫描器会自动:
  1. 发现 src/ 下所有含 _tiandao_meta 的类
  2. 提取元数据
  3. 生成 wiring_rules.yaml 条目
  4. 生成 call_specs.yaml 条目
  5. 更新 cognitive_matrix_assembly.yaml
  6. 启动时自动注册到 _extension_modules
  7. 训练时通过 RuntimeCallOrchestrator 自动调用
"""

from __future__ import annotations

import os
import sys
import ast
import yaml
import importlib
import logging
from typing import Dict, List, Any, Optional, Set
from pathlib import Path

logger = logging.getLogger("AutoDiscovery")


# ── 默认元数据模板 ──
DEFAULT_MODULE_META = {
    "name": "",                     # 必填: 模块唯一标识
    "brain_region": "prefrontal_cortex",
    "brain_function": "自动接入模块",
    "capabilities": [],
    "call_site": "aux_post",        # 默认在辅助阶段调用
    "call_method": "__call__",      # 默认调用 __call__
    "call_interval": 5,             # 默认每5步调用一次
    "priority": 100,
    "pyramid_direction": "down",
    "target_system": "metacognition_system",
    "role": "auxiliary",
    "init_args": {},
    "requires": [],
    "enabled": True,
    "auto_register": True,
    "trainable": False,             # 是否可训练（True=自动接入训练流程）
    "train_method": "",             # 训练方法名（空=自动检测 train_sensory_step / train_step）
    "train_interval": 1,            # 训练频率（每N步训练一次）
    "auto_wire": [],                # 自动接线规则列表，如 ["bind_upper_matrix:cognitive_system"]
}

STANDARD_CALL_SITES = [
    "sensor_acquire", "encode_pre", "forward_core",
    "cognitive_post", "loss_compute", "aux_post",
]


class ModuleAutoDiscovery:
    """模块自动发现器 — 扫描源码目录发现含 _tiandao_meta 的模块"""

    def __init__(self, project_root: str = None):
        self.project_root = project_root or self._find_project_root()
        self.src_root = os.path.join(self.project_root, "src")
        self.discovered_modules: List[Dict[str, Any]] = []

    def _find_project_root(self) -> str:
        current = os.path.abspath(__file__)
        for _ in range(6):
            current = os.path.dirname(current)
            if os.path.exists(os.path.join(current, "configs")):
                return current
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def discover_all(self) -> List[Dict[str, Any]]:
        """扫描 src/ 目录，发现所有含 _tiandao_meta 的模块"""
        self.discovered_modules = []

        if not os.path.exists(self.src_root):
            return self.discovered_modules

        for root, dirs, files in os.walk(self.src_root):
            # 跳过 __pycache__ 和测试目录
            dirs[:] = [d for d in dirs if d not in {"__pycache__", "tests", "test"}]

            for filename in files:
                if not filename.endswith(".py"):
                    continue

                filepath = os.path.join(root, filename)
                modules = self._parse_file(filepath)
                self.discovered_modules.extend(modules)

        return self.discovered_modules

    def _parse_file(self, filepath: str) -> List[Dict[str, Any]]:
        """解析单个 Python 文件，提取 _tiandao_meta"""
        found = []
        try:
            with open(filepath, "r", encoding="utf-8-sig") as f:
                source = f.read()

            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    meta = self._extract_meta_from_class(node)
                    if meta:
                        # 计算模块导入路径
                        rel_path = os.path.relpath(filepath, self.src_root)
                        module_path = rel_path.replace(os.sep, ".").replace(".py", "")
                        # 移除 "src." 前缀（如果存在）
                        if module_path.startswith("src."):
                            module_path = module_path[4:]

                        meta["_source_file"] = filepath
                        meta["_import_path"] = module_path
                        meta["_class_name"] = node.name
                        found.append(meta)

        except SyntaxError as e:
            logger.debug("_parse_file 操作失败: %s", e)
        except Exception as e:
            logger.debug("_parse_file 操作失败: %s", e)

        return found

    def _extract_meta_from_class(self, node: ast.ClassDef) -> Optional[Dict[str, Any]]:
        """从类定义中提取 _tiandao_meta"""
        for item in node.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name) and target.id == "_tiandao_meta":
                        try:
                            meta = ast.literal_eval(item.value)
                            if isinstance(meta, dict) and meta.get("name"):
                                # 合并默认值
                                merged = dict(DEFAULT_MODULE_META)
                                merged.update(meta)
                                return merged
                        except Exception as e:
                            logger.debug("_extract_meta_from_class 操作失败: %s", e)
        return None


class ConfigAutoGenerator:
    """配置自动生成器 — 根据模块元数据生成配置文件条目"""

    def __init__(self, project_root: str = None):
        self.project_root = project_root or self._find_project_root()

    def _find_project_root(self) -> str:
        current = os.path.abspath(__file__)
        for _ in range(6):
            current = os.path.dirname(current)
            if os.path.exists(os.path.join(current, "configs")):
                return current
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _load_yaml(self, rel_path: str) -> Any:
        full_path = os.path.join(self.project_root, rel_path)
        if not os.path.exists(full_path):
            return None
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return None

    def _save_yaml(self, rel_path: str, data: Any):
        full_path = os.path.join(self.project_root, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)

    def _resolve_config_path(self, config_name: str, fallback_rel: str) -> str:
        """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 项目内相对路径"""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(config_name, required=False)
            if routed:
                return routed
        except Exception as e:
            logger.debug("_resolve_config_path 操作失败: %s", e)
        return fallback_rel

    def _resolve_assembly_path(self) -> str:
        """P327 路由优先：装配配置优先经配置路由解析，失败回退 L8 旧路径"""
        return self._resolve_config_path(
            "cognitive_matrix_assembly", "configs/model/cognitive/cognitive_matrix_assembly.yaml"
        )

    def generate_for_module(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """为单个模块生成所有配置条目"""
        name = meta["name"]
        import_path = meta["_import_path"]
        class_name = meta["_class_name"]

        # 1. 生成 wiring_rules 条目
        wiring_rule = self._generate_wiring_rule(meta)

        # 2. 生成 call_specs 条目
        call_spec = self._generate_call_spec(meta)

        # 3. 生成 cognitive_matrix_assembly 条目
        assembly_entry = self._generate_assembly_entry(meta)

        return {
            "wiring_rule": wiring_rule,
            "call_spec": call_spec,
            "assembly_entry": assembly_entry,
        }

    def _generate_wiring_rule(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """生成 wiring_rules.yaml 条目"""
        name = meta["name"]
        return {
            "id": f"bootstrap_{name}",
            "source": "bootstrap_initiator",
            "target": meta.get("target_system", "metacognition_system"),
            "via": "invoke",
            "priority": meta.get("priority", 100),
            "intent": f"自动接入: {meta.get('brain_function', name)}",
            "pyramid_direction": meta.get("pyramid_direction", "down"),
            "pyramid_rationale": f"{meta.get('brain_function', name)} — 自动发现接入",
            "component": {
                "import_path": meta["_import_path"],
                "class_name": meta["_class_name"],
                "target_attr": "_extension_modules",
                "target_key": name,
                "init_args": meta.get("init_args", {}),
                "description": f"{meta['_class_name']}({meta.get('brain_function', name)})",
            },
        }

    def _generate_call_spec(self, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """生成 call_specs.yaml 条目"""
        call_site = meta.get("call_site", "aux_post")
        if call_site not in STANDARD_CALL_SITES:
            call_site = "aux_post"

        call_method = meta.get("call_method", "__call__")
        if not call_method:
            return None

        name = meta["name"]  # [修复] name 未定义
        return {
            name: [{  # 注意：这是 call_specs 的顶级 key
                "call_site": call_site,
                "call_method": call_method,
                "call_condition": {
                    "interval": meta.get("call_interval", 5),
                    "aux_only": call_site == "aux_post",
                    "requires": meta.get("requires", []),
                },
                "priority": meta.get("priority", 100),
                "output_to_state": True,
                "output_key": f"{name}_output",
            }]
        }

    def _generate_assembly_entry(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """生成 cognitive_matrix_assembly.yaml 组件条目"""
        name = meta["name"]
        return {
            "name": name,
            "role": meta.get("role", "auxiliary"),
            "class_path": meta["_import_path"],
            "class_name": meta["_class_name"],
            "brain_region": meta.get("brain_region", "prefrontal_cortex"),
            "brain_function": meta.get("brain_function", f"{name} — 自动接入模块"),
            "capabilities": meta.get("capabilities", []),
            "priority": meta.get("priority", 100),
            "enabled": meta.get("enabled", True),
            "default_config": meta.get("init_args", {}),
        }

    def integrate_module(self, meta: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        """将模块集成到所有配置文件中"""
        configs = self.generate_for_module(meta)
        changes = {"wiring_rules": False, "call_specs": False, "assembly": False}

        if dry_run:
            return {"configs": configs, "changes": changes, "dry_run": True}

        # 1. 写入 wiring_rules.yaml
        wiring_path = self._resolve_config_path(
            "model_wiring_wiring_rules", "configs/model/wiring/wiring_rules.yaml"
        )
        wiring_data = self._load_yaml(wiring_path)
        if isinstance(wiring_data, list):
            # 检查是否已存在
            existing_ids = {r.get("id") for r in wiring_data if isinstance(r, dict)}
            rule_id = configs["wiring_rule"]["id"]
            if rule_id not in existing_ids:
                wiring_data.append(configs["wiring_rule"])
                self._save_yaml(wiring_path, wiring_data)
                changes["wiring_rules"] = True

        # 2. 写入 call_specs.yaml
        call_specs_path = self._resolve_config_path(
            "model_wiring_call_specs", "configs/model/wiring/call_specs.yaml"
        )
        call_specs_data = self._load_yaml(call_specs_path)
        if isinstance(call_specs_data, dict):
            name = meta["name"]
            if name not in call_specs_data:
                call_spec_entry = configs["call_spec"]
                if call_spec_entry and name in call_spec_entry:
                    call_specs_data[name] = call_spec_entry[name]
                    self._save_yaml(call_specs_path, call_specs_data)
                    changes["call_specs"] = True

        # 3. 写入 cognitive_matrix_assembly.yaml
        assembly_path = self._resolve_assembly_path()
        assembly_data = self._load_yaml(assembly_path)
        if isinstance(assembly_data, dict):
            target_system = meta.get("target_system", "metacognition_system")
            if target_system in assembly_data:
                system_cfg = assembly_data[target_system]
                if isinstance(system_cfg, dict) and "components" in system_cfg:
                    existing_names = {c.get("name") for c in system_cfg["components"] if isinstance(c, dict)}
                    if meta["name"] not in existing_names:
                        system_cfg["components"].append(configs["assembly_entry"])
                        self._save_yaml(assembly_path, assembly_data)
                        changes["assembly"] = True

        return {"configs": configs, "changes": changes, "dry_run": False}


class AutoRegistrationEngine:
    """(P37 审计：项目共约100个Engine类。AutoRegistrationEngine是自动注册引擎(L2)，启动时自动发现+生成配置+注册模块。文件较大(334行)，建议后续拆分发现/生成/注册为独立阶段。)
    自动注册引擎 — 启动时自动发现、生成配置、注册模块"""

    def __init__(self, orchestrator_ref: Any = None, project_root: str = None):
        self._orch = orchestrator_ref
        self.project_root = project_root
        self.discoverer = ModuleAutoDiscovery(project_root)
        self.generator = ConfigAutoGenerator(project_root)

    def run(self, auto_fix: bool = True) -> Dict[str, Any]:
        """执行完整的自动发现-生成-注册流程"""
        print("\n  ── 模块自动发现与接入 ──")

        # 1. 发现所有模块
        modules = self.discoverer.discover_all()
        if not modules:
            print("  ℹ 未发现含 _tiandao_meta 的模块")
            return {"discovered": 0, "integrated": 0, "registered": 0}

        print(f"  🔍 发现 {len(modules)} 个含 _tiandao_meta 的模块")

        integrated = 0
        registered = 0
        details = []

        for meta in modules:
            name = meta["name"]
            print(f"\n  📦 模块: {name}")
            print(f"     类: {meta['_class_name']}")
            print(f"     路径: {meta['_import_path']}")
            print(f"     脑区: {meta.get('brain_region', 'unknown')}")
            print(f"     调用点: {meta.get('call_site', 'aux_post')}.{meta.get('call_method', '__call__')}")

            # [P1-2 集成] 显示金字塔层次分配
            try:
                from common.L2_0_tools.module_auto_base import get_layer_for_brain_region
                layer = get_layer_for_brain_region(meta.get("brain_region", "default"))
                print(f"     金字塔层: {layer}")
            except Exception as e:
                logger.debug("run 操作失败: %s", e)

            # 2. 生成并集成配置
            if auto_fix:
                result = self.generator.integrate_module(meta, dry_run=False)
                changes = result["changes"]
                if any(changes.values()):
                    integrated += 1
                    print(f"     ✅ 配置已生成: wiring={changes['wiring_rules']}, call_specs={changes['call_specs']}, assembly={changes['assembly']}")
                else:
                    print(f"     ℹ 配置已存在，跳过")

                # 3. 注册到 _extension_modules
                if meta.get("auto_register", True) and self._orch:
                    try:
                        self._register_module(meta)
                        registered += 1
                        print(f"     ✅ 已注册到 _extension_modules")
                    except Exception as e:
                        logger.debug("     ❌ 注册失败: %s (%s)", name, e)

            details.append({
                "name": name,
                "meta": meta,
                "integrated": auto_fix,
            })

        print(f"\n  📊 自动接入完成: 发现 {len(modules)} | 集成 {integrated} | 注册 {registered}")

        return {
            "discovered": len(modules),
            "integrated": integrated,
            "registered": registered,
            "details": details,
        }

    def _register_module(self, meta: Dict[str, Any]):
        """注册模块到 _extension_modules"""
        if not self._orch:
            return

        import_path = meta["_import_path"]
        class_name = meta["_class_name"]
        name = meta["name"]
        init_args = meta.get("init_args", {})

        # [P1-1 修复] existence 检查 — 不覆盖 wiring_rules 已初始化的实例
        ext = getattr(self._orch, '_extension_modules', {})
        if name in ext and ext[name] is not None:
            # 已由 wiring_rules 初始化，跳过自动注册避免覆盖
            return

        # 动态导入
        try:
            module = importlib.import_module(import_path)
            cls = getattr(module, class_name)
            instance = cls(**init_args) if init_args else cls()

            ext[name] = instance
            setattr(self._orch, '_extension_modules', ext)
        except Exception as e:
            raise RuntimeError(f"注册 {name} 失败: {e}")


if __name__ == "__main__":
    engine = AutoRegistrationEngine()
    report = engine.run(auto_fix=False)
    print("\n详细报告:")
    print(report)
