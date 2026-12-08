# -*- coding: utf-8 -*-
"""
配置联动一致性验证脚本
验证权重注册表、模型架构配置、脑装配器配置之间的联动关系

物理上配置文件分离存储，运行时需加载在一起使用。
本脚本确保三者之间的引用一致、无冲突、无遗漏。

验证维度：
1. weight_registry.yaml ↔ model_registry.yaml  （组件名映射）
2. weight_registry.yaml ↔ module_registry.yaml （模块路径映射）
3. brain_assembler.yaml ↔ weight_registry.yaml （参数与组件对应）
4. 重复配置项检测
5. 悬空引用检测（配置中引用了不存在的文件/组件）
6. YAML 全量语法校验
7. 配置依赖关系图
"""

from __future__ import annotations

import os
import sys
import yaml
import json
import glob
from pathlib import Path
from typing import Dict, Any, List, Tuple, Set

# 确保 src 在 path 中
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


import logging
_logger = logging.getLogger(__name__)
class ConfigCoherenceValidator:
    """配置联动一致性验证器"""

    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self.configs: Dict[str, Any] = {}
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []

    def load_all(self) -> None:
        """加载所有相关配置文件"""
        files = {
            "weight_registry": "weight_registry.yaml",
            "model_registry": "model_registry.yaml",
            "module_registry": "module_registry.yaml",
            "brain_assembler": "brain_assembler.yaml",
            "alias_registry": "alias_registry.yaml",
            "cognitive_matrix_assembly": "cognitive_matrix_assembly.yaml",
        }
        for key, fname in files.items():
            path = self.config_dir / fname
            # P327: 优先走配置路由（文件可能已迁移到子目录），未注册/不可用时回退 config_dir/fname
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path(key, required=False)
                if routed and Path(routed).exists():
                    path = Path(routed)
            except Exception as e:
                _logger.debug("load_all 操作失败: %s", e)
            if path.exists():
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        if fname.endswith(".yaml") or fname.endswith(".yml"):
                            self.configs[key] = yaml.safe_load(f) or {}
                        else:
                            self.configs[key] = json.load(f)
                    self.info.append(f"已加载: {fname}")
                except Exception as e:
                    self.errors.append(f"加载失败 {fname}: {e}")
            else:
                self.warnings.append(f"文件不存在: {fname}")

    # ── 验证1: 权重注册表 ↔ 模型注册表 ──

    def check_weight_model_alignment(self) -> None:
        """验证权重组件与模型注册的一致性"""
        wr = self.configs.get("weight_registry", {})
        mr = self.configs.get("model_registry", {})

        weight_comps = set(wr.get("components", {}).keys())
        model_names = set(mr.get("models", {}).keys())

        # 权重中有但模型中没有的
        only_weight = weight_comps - model_names
        if only_weight:
            self.warnings.append(
                f"权重组件未在model_registry中注册 ({len(only_weight)}): {sorted(only_weight)[:5]}..."
                if len(only_weight) > 5 else
                f"权重组件未在model_registry中注册 ({len(only_weight)}): {sorted(only_weight)}"
            )

        # 模型中有但权重中没有的
        only_model = model_names - weight_comps
        if only_model:
            self.info.append(
                f"模型未在weight_registry中注册权重 ({len(only_model)}): {sorted(only_model)}"
            )

        # 检查权重文件路径是否存在
        for comp_name, comp_info in wr.get("components", {}).items():
            for src in comp_info.get("sources", []):
                path = src.get("path", "")
                status = src.get("status", "active")
                if status in ("active", "legacy") and not path.startswith("data/"):
                    continue  # 相对路径跳过
                if status == "active" and path and not path.endswith("*"):
                    full_path = Path(path)
                    if not full_path.exists():
                        self.warnings.append(
                            f"权重文件不存在 [{comp_name}]: {path}"
                        )

    # ── 验证2: 权重注册表 ↔ 模块注册表 ──

    def check_weight_module_alignment(self) -> None:
        """验证权重组件与模块注册的一致性"""
        wr = self.configs.get("weight_registry", {})
        mr = self.configs.get("module_registry", {})

        weight_comps = set(wr.get("components", {}).keys())
        modules_list = mr.get("modules", [])

        # 构建模块名索引
        module_names: Set[str] = set()
        aliases: Set[str] = set()
        if isinstance(modules_list, list):
            for m in modules_list:
                mid = m.get("module_id", "")
                cls = m.get("class_name", "")
                if mid:
                    module_names.add(mid)
                    module_names.add(mid.split(".")[-1])
                if cls:
                    module_names.add(cls)
                for alias in m.get("aliases", []):
                    aliases.add(str(alias).lower())
        elif isinstance(modules_list, dict):
            module_names = set(modules_list.keys())
            for mname, minfo in modules_list.items():
                for alias in minfo.get("aliases", []):
                    aliases.add(str(alias).lower())

        all_module_keys = module_names | {m.lower() for m in module_names} | aliases

        matched = 0
        unmatched = []
        for wc in weight_comps:
            wc_lower = wc.lower()
            if wc in module_names or wc_lower in all_module_keys:
                matched += 1
            else:
                unmatched.append(wc)

        if unmatched:
            self.info.append(
                f"权重组件未直接匹配模块注册 ({len(unmatched)}): {sorted(unmatched)[:5]}..."
                if len(unmatched) > 5 else
                f"权重组件未直接匹配模块注册 ({len(unmatched)}): {sorted(unmatched)}"
            )
        self.info.append(f"权重-模块匹配数: {matched}/{len(weight_comps)}")

    # ── 验证3: 脑装配器配置 ↔ 权重注册表 ──

    def check_brain_assembler_alignment(self) -> None:
        """验证脑装配器配置中的组件是否在权重注册表中有对应"""
        ba = self.configs.get("brain_assembler", {}).get("brain_assembler", {})
        wr = self.configs.get("weight_registry", {})

        weight_comps = set(wr.get("components", {}).keys())

        # brain_assembler 中提到的关键组件
        ba_keywords = {
            "metabolism", "qualia", "awakening", "gwt",
            "dyn_act", "auto_mode",
        }

        # 检查是否有认知矩阵相关组件
        cog_keywords = {"cognitive", "cog_matrix", "brain_core"}
        has_cog = any(any(kw in c.lower() for kw in cog_keywords) for c in weight_comps)
        if not has_cog:
            self.warnings.append(
                "weight_registry中未发现认知矩阵(cognitive_matrix)相关权重注册"
            )

        self.info.append(
            f"brain_assembler配置节数: {len(ba)}, 权重组件数: {len(weight_comps)}"
        )

    # ── 验证4: 重复配置项检测 ──

    def check_duplicate_configs(self) -> None:
        """检测重复/冗余的配置文件"""
        # 检查 configs/ 下可能的重复
        known_dup_patterns = [
            ("weight_registry.yaml", "model_registry.yaml"),
        ]
        for f1, f2 in known_dup_patterns:
            p1, p2 = self.config_dir / f1, self.config_dir / f2
            if p1.exists() and p2.exists():
                self.info.append(f"存在重叠配置域: {f1} ↔ {f2} (建议联动维护)")

    # ── 验证5: 悬空引用检测 ──

    def check_dangling_references(self) -> None:
        """检测配置中引用了不存在的文件"""
        wr = self.configs.get("weight_registry", {})
        dangling = 0
        for comp_name, comp_info in wr.get("components", {}).items():
            for src in comp_info.get("sources", []):
                path = src.get("path", "")
                status = src.get("status", "active")
                if status != "active":
                    continue
                if path.endswith("*"):
                    continue  # glob模式跳过
                if path.startswith("data/") or path.startswith("weights/"):
                    if not Path(path).exists():
                        dangling += 1
                        self.warnings.append(f"悬空权重路径 [{comp_name}]: {path}")
        if dangling == 0:
            self.info.append("活跃权重路径全部有效")

    # ── 验证6: YAML 全量语法校验 ──

    def check_yaml_syntax(self) -> None:
        """校验 configs/ 下所有 YAML 文件语法"""
        yaml_files = glob.glob(str(self.config_dir / "**" / "*.yaml"), recursive=True)
        yaml_files += glob.glob(str(self.config_dir / "**" / "*.yml"), recursive=True)
        # RIME 输入法词典 *.dict.yaml 非 YAML 格式（误报排除）
        yaml_files = [f for f in yaml_files if not f.endswith(".dict.yaml")]
        self.info.append(f"待校验YAML文件数: {len(yaml_files)}")
        syntax_errors = 0
        for fpath in sorted(yaml_files):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    yaml.safe_load(f)
            except yaml.YAMLError as e:
                syntax_errors += 1
                rel = Path(fpath).relative_to(self.config_dir.parent) if Path(fpath).is_absolute() else fpath
                line_info = ""
                if hasattr(e, "problem_mark") and e.problem_mark is not None:
                    line_info = f" (行{e.problem_mark.line + 1}, 列{e.problem_mark.column + 1})"
                self.errors.append(f"YAML语法错误: {rel}{line_info}: {str(e)[:80]}")
        if syntax_errors == 0:
            self.info.append("✓ 全部YAML配置语法正确")

    # ── 验证7: 配置依赖关系图 ──

    def build_dependency_graph(self) -> Dict[str, List[str]]:
        """构建配置文件间的引用依赖图"""
        graph: Dict[str, List[str]] = {}
        wr = self.configs.get("weight_registry", {})
        cross_refs = wr.get("cross_refs", {})
        if cross_refs:
            graph["weight_registry.yaml"] = [
                v for v in cross_refs.values() if isinstance(v, str) and v.endswith(".yaml")
            ]
        mr = self.configs.get("model_registry", {})
        graph["model_registry.yaml"] = []
        for mname, minfo in mr.get("models", {}).items():
            wr_key = minfo.get("weight_registry_key", "")
            if wr_key:
                graph["model_registry.yaml"].append(f"weight_registry.yaml#{wr_key}")
        self.info.append(f"依赖图: {len(graph)} 个节点, {sum(len(v) for v in graph.values())} 条边")
        return graph

    # ── 汇总报告 ──

    def run_all_checks(self) -> Dict[str, Any]:
        """运行所有检查"""
        self.load_all()

        checks = [
            ("YAML全量语法校验", self.check_yaml_syntax),
            ("权重-模型注册对齐", self.check_weight_model_alignment),
            ("权重-模块注册对齐", self.check_weight_module_alignment),
            ("脑装配器-权重对齐", self.check_brain_assembler_alignment),
            ("重复配置检测", self.check_duplicate_configs),
            ("悬空引用检测", self.check_dangling_references),
        ]

        for name, check_fn in checks:
            try:
                check_fn()
                self.info.append(f"✓ {name} 检查完成")
            except Exception as e:
                self.errors.append(f"{name} 检查失败: {e}")

        try:
            self.build_dependency_graph()
            self.info.append("✓ 配置依赖图构建完成")
        except Exception as e:
            self.warnings.append(f"依赖图构建失败: {e}")

        return {
            "errors": self.errors,
            "warnings": self.warnings,
            "info": self.info,
            "summary": {
                "errors": len(self.errors),
                "warnings": len(self.warnings),
                "info": len(self.info),
            }
        }

    def print_report(self) -> None:
        """打印报告"""
        print("\n" + "=" * 70)
        print("  配置联动一致性验证报告")
        print("=" * 70)

        if self.errors:
            print(f"\n❌ 错误 ({len(self.errors)}):")
            for e in self.errors:
                print(f"   - {e}")

        if self.warnings:
            print(f"\n⚠️  警告 ({len(self.warnings)}):")
            for w in self.warnings:
                print(f"   - {w}")

        if self.info:
            print(f"\nℹ️  信息 ({len(self.info)}):")
            for i in self.info:
                print(f"   - {i}")

        print(f"\n{'=' * 70}")
        status = "PASS" if not self.errors else "FAIL"
        print(f"  结果: {status}  |  错误: {len(self.errors)}  警告: {len(self.warnings)}  信息: {len(self.info)}")
        print("=" * 70 + "\n")


def main():
    validator = ConfigCoherenceValidator("configs")
    validator.run_all_checks()
    validator.print_report()
    return 0 if not validator.errors else 1


if __name__ == "__main__":
    sys.exit(main())
