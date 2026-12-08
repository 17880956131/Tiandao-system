#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
变更影响分析器 — 修改文件后自动检测受影响的模块和配置。

用法:
    python scripts/change_impact_analyzer.py                    # 分析当前未提交变更
    python scripts/change_impact_analyzer.py --commit HEAD~1    # 分析最近1次提交
    python scripts/change_impact_analyzer.py --files a.py b.yaml # 分析指定文件
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# 高风险文件模式（修改这些文件需要特别关注）
HIGH_RISK_PATTERNS = [
    (r"configs/weight_registry\.yaml", "权重注册表", ["全脑模型初始化", "权重加载", "所有模型组件"]),
    (r"configs/model_registry\.yaml", "模型注册表", ["模型注册", "动态装配器", "脑区激活"]),
    (r"configs/module_registry(\.yaml|/)", "模块注册表", ["模块导入", "系统挂载", "管道初始化"]),
    (r"configs/brain_assembler\.yaml", "脑装配器配置", ["全脑模型初始化", "动态激活", "意识正则"]),
    (r"configs/alias_registry\.yaml", "别名注册表", ["路径映射", "概念对齐", "所有引用别名的模块"]),
    (r"configs/modules/_system_mount\.yaml", "系统挂载配置", ["启动流程", "所有模块初始化"]),
    (r"configs/tiandao_system\.json", "系统主配置", ["整个系统启动", "所有子系统"]),
    (r"src/common/L5_1_system/tiandao_system\.py", "主系统类", ["整个系统启动", "所有子系统协调"]),
    (r"src/common/L3_0_base", "基类库", ["所有继承基类的模块", "注册机制", "统一接口"]),
]

# 配置文件 → 受影响代码模块的映射
CONFIG_TO_CODE_MAP = {
    "weight_registry.yaml": [
        "whole_brain.assembler.dynamic",
        "common.L3_0_base.base.registry.central_registry",
    ],
    "model_registry.yaml": [
        "common.L3_0_base.base.registry.central_registry",
        "common.L4_1_models",
    ],
    "module_registry.yaml": [
        "common.L3_0_base.base.registry.central_registry",
    ],
    "brain_assembler.yaml": [
        "whole_brain.assembler.dynamic",
    ],
    "alias_registry.yaml": [
        "common.L2_0_tools.alias_registry",
    ],
    "_system_mount.yaml": [
        "common.L5_1_system.tiandao_system",
    ],
}


def get_changed_files_from_git(commit: str = None) -> List[str]:
    """从 git 获取变更文件列表"""
    try:
        if commit:
            result = subprocess.run(
                ["git", "diff", "--name-only", commit, "HEAD"],
                cwd=PROJECT_ROOT, capture_output=True, text=True
            )
        else:
            result = subprocess.run(
                ["git", "diff", "--name-only"],
                cwd=PROJECT_ROOT, capture_output=True, text=True
            )
        if result.returncode != 0:
            return []
        files = [f.strip() for f in result.stdout.strip().split("\n") if f.strip()]
        # 也加上暂存区的
        if not commit:
            result_staged = subprocess.run(
                ["git", "diff", "--cached", "--name-only"],
                cwd=PROJECT_ROOT, capture_output=True, text=True
            )
            if result_staged.returncode == 0:
                staged = [f.strip() for f in result_staged.stdout.strip().split("\n") if f.strip()]
                files = list(set(files + staged))
        return files
    except Exception:
        return []


def detect_high_risk(files: List[str]) -> List[Tuple[str, str, List[str]]]:
    """检测高风险变更"""
    hits = []
    for fpath in files:
        for pattern, name, impacts in HIGH_RISK_PATTERNS:
            if re.search(pattern, fpath):
                hits.append((fpath, name, impacts))
                break
    return hits


def find_importers(py_file: str, max_depth: int = 2) -> Dict[str, List[str]]:
    """查找哪些模块导入了指定文件（反向依赖分析）"""
    if not py_file.endswith(".py"):
        return {}

    rel_path = Path(py_file)
    if not str(rel_path).startswith("src/"):
        return {}

    module_parts = rel_path.with_suffix("").parts[1:]  # 去掉 src/
    module_name = ".".join(module_parts)

    importers = {"direct": [], "indirect": []}

    # 直接导入搜索
    import_patterns = [
        rf"import\s+{re.escape(module_name)}",
        rf"from\s+{re.escape(module_name)}\s+import",
        rf"from\s+{re.escape('.'.join(module_parts[:-1]))}\s+import.*{module_parts[-1]}",
    ]

    for src_file in SRC_DIR.rglob("*.py"):
        try:
            content = src_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in import_patterns:
            if re.search(pat, content):
                rel = src_file.relative_to(PROJECT_ROOT)
                importers["direct"].append(str(rel))
                break

    return importers


def analyze_config_impact(config_file: str) -> Dict[str, any]:
    """分析配置文件变更的影响"""
    basename = Path(config_file).name
    code_modules = CONFIG_TO_CODE_MAP.get(basename, [])

    result = {
        "config_file": config_file,
        "related_code_modules": code_modules,
        "validation_needed": [],
    }

    # 根据配置类型建议验证
    if "weight" in basename or "model" in basename or "module" in basename:
        result["validation_needed"].append("配置联动检查 (config_linkage_check.py)")
    if "brain_assembler" in basename or "system_mount" in basename:
        result["validation_needed"].append("冒烟测试 (test_smoke.py)")
    if basename.endswith(".yaml") or basename.endswith(".yml"):
        result["validation_needed"].append("YAML 语法检查")

    return result


def main():
    parser = argparse.ArgumentParser(description="变更影响分析器")
    parser.add_argument("--commit", help="分析指定提交 (如 HEAD~1)")
    parser.add_argument("--files", nargs="*", help="分析指定文件列表")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    args = parser.parse_args()

    # 获取变更文件
    if args.files:
        changed_files = args.files
    else:
        changed_files = get_changed_files_from_git(args.commit)

    if not changed_files:
        print("✅ 未检测到变更文件")
        return 0

    print(f"\n📊 变更影响分析 — 检测到 {len(changed_files)} 个变更文件\n")

    # 1. 高风险文件检测
    high_risk = detect_high_risk(changed_files)
    if high_risk:
        print("⚠️  高风险变更 (需重点验证):")
        for fpath, name, impacts in high_risk:
            print(f"   • {fpath}  [{name}]")
            for imp in impacts[:3]:
                print(f"     ↳ 可能影响: {imp}")
        print()

    # 2. 配置文件影响分析
    config_files = [f for f in changed_files if f.startswith("configs/")]
    if config_files:
        print("🔧 配置变更影响:")
        for cf in config_files:
            impact = analyze_config_impact(cf)
            print(f"   • {cf}")
            if impact["related_code_modules"]:
                print(f"     ↳ 相关模块: {', '.join(impact['related_code_modules'])}")
            if impact["validation_needed"]:
                print(f"     ↳ 建议验证: {', '.join(impact['validation_needed'])}")
        print()

    # 3. Python 文件反向依赖分析
    py_files = [f for f in changed_files if f.endswith(".py") and f.startswith("src/")]
    if py_files:
        print(f"🔗 Python 模块变更影响 ({len(py_files)} 个文件):")
        if len(py_files) <= 10:
            for pf in py_files:
                importers = find_importers(pf)
                direct = importers.get("direct", [])
                print(f"   • {pf}")
                if direct:
                    print(f"     ↳ 直接被 {len(direct)} 个模块导入")
                    if len(direct) <= 5:
                        for d in direct:
                            print(f"       - {d}")
                    else:
                        for d in direct[:3]:
                            print(f"       - {d}")
                        print(f"       ... 还有 {len(direct)-3} 个")
                else:
                    print(f"     ↳ 未检测到直接导入者 (可能是入口模块)")
        else:
            # 文件太多时只做汇总
            total_importers = 0
            high_impact = []
            for pf in py_files:
                importers = find_importers(pf)
                direct = importers.get("direct", [])
                total_importers += len(direct)
                if len(direct) >= 3:
                    high_impact.append((pf, len(direct)))
            print(f"   共 {len(py_files)} 个 Python 文件变更，涉及 {total_importers} 个导入关系")
            if high_impact:
                high_impact.sort(key=lambda x: x[1], reverse=True)
                print(f"   高影响文件 (被≥3个模块导入):")
                for pf, cnt in high_impact[:5]:
                    print(f"     • {pf} (被 {cnt} 个模块导入)")
        print()

    # 4. 建议验证步骤
    print("✅ 建议验证流程:")
    steps = []
    if any(f.endswith((".yaml", ".yml")) for f in changed_files):
        steps.append("python scripts/config_linkage_check.py")
    if py_files or config_files:
        steps.append("python -m pytest tests/test_smoke.py -v --tb=short")
    if py_files:
        steps.append("python scripts/check_import_health.py --failures-only")

    if not steps:
        steps.append("python scripts/health_check.py --smoke")

    for i, step in enumerate(steps, 1):
        print(f"   {i}. {step}")
    print()

    # 风险等级
    risk_level = "低"
    if high_risk:
        risk_level = "高"
    elif len(changed_files) > 10 or len(py_files) > 5:
        risk_level = "中"

    print(f"🎯 整体风险等级: {risk_level}")
    if risk_level == "高":
        print("   ⚠️  建议: 完整运行冒烟测试 + 配置联动检查 + 导入健康检查")
    elif risk_level == "中":
        print("   ℹ️  建议: 运行冒烟测试验证核心功能")
    else:
        print("   ✅ 建议: 快速健康检查即可")

    return 0  # 提示型钩子：风险等级仅输出建议，不阻断提交（阻断由 duplicate/imports/taxonomy/contract 承担）


if __name__ == "__main__":
    sys.exit(main())
