#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速健康检查 — 一键验证系统状态

检查项:
  1. YAML 配置语法（全量）
  2. 配置联动一致性
  3. 核心模块导入
  4. 全脑模型初始化

用法:
  python scripts/health_check.py
  python scripts/health_check.py --smoke   # 仅快速检查（<10秒）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def check_yaml_syntax() -> tuple[bool, str]:
    """检查所有 YAML 配置语法"""
    import glob
    import yaml

    yaml_files = []
    for pat in ("configs/**/*.yaml", "configs/**/*.yml"):
        yaml_files.extend(glob.glob(str(ROOT / pat), recursive=True))

    errors = []
    for fpath in sorted(yaml_files):
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
            # Rime 输入法字典（*.dict.yaml）在 YAML 文档结束符 "..." 之后是
            # 按 tab 分隔的词条表格，不属于 YAML；仅校验其 YAML 头部。
            if fpath.endswith(".dict.yaml"):
                yaml.safe_load(text.split("\n...", 1)[0] + "\n...\n")
            else:
                yaml.safe_load(text)
        except yaml.YAMLError as e:
            rel = Path(fpath).relative_to(ROOT)
            line_info = ""
            if hasattr(e, "problem_mark") and e.problem_mark is not None:
                line_info = f" (行{e.problem_mark.line + 1})"
            errors.append(f"{rel}{line_info}: {str(e)[:80]}")

    if errors:
        return False, f"发现 {len(errors)} 个YAML语法错误:\n" + "\n".join(f"  - {e}" for e in errors)
    return True, f"✓ {len(yaml_files)} 个YAML配置全部语法正确"


def check_config_linkage() -> tuple[bool, str]:
    """检查配置联动一致性"""
    from config_linkage_check import ConfigCoherenceValidator

    validator = ConfigCoherenceValidator(str(ROOT / "configs"))
    result = validator.run_all_checks()

    if result["errors"]:
        return False, f"配置联动验证失败 ({len(result['errors'])} 错误):\n" + "\n".join(
            f"  - {e}" for e in result["errors"]
        )
    status = "PASS" if not result["warnings"] else "PASS (有警告)"
    return True, f"✓ 配置联动验证 {status} (错误:{len(result['errors'])} 警告:{len(result['warnings'])})"


def check_core_imports() -> tuple[bool, str]:
    """检查核心模块导入"""
    try:
        from whole_brain import (
            DynamicBrainAssembler,
            BrainSoul,
            CognitiveMatrixCore,
        )
        from common.L2_0_tools.connectors import (
            encode_instances,
            fuse_mean,
            invoke_component,
        )
        return True, "✓ 核心模块导入正常 (whole_brain + common)"
    except ImportError as e:
        return False, f"核心模块导入失败: {e}"


def check_brain_init() -> tuple[bool, str]:
    """检查全脑模型初始化"""
    try:
        from whole_brain.assembler.dynamic import DynamicBrainAssembler

        t0 = time.time()
        brain = DynamicBrainAssembler()
        elapsed = time.time() - t0

        if not hasattr(brain, "_config") or not isinstance(brain._config, dict):
            return False, "DynamicBrainAssembler 初始化后配置为空"

        ba_config = brain._config.get("brain_assembler", {})
        if not ba_config:
            return False, "brain_assembler 配置为空"

        return True, f"✓ DynamicBrainAssembler 初始化成功 ({elapsed:.1f}s, {len(ba_config)} 配置节)"
    except Exception as e:
        return False, f"全脑模型初始化失败: {type(e).__name__}: {e}"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="天道系统健康检查")
    parser.add_argument("--smoke", action="store_true", help="仅快速检查（不含脑模型初始化）")
    args = parser.parse_args()

    checks = [
        ("YAML 语法校验", check_yaml_syntax),
        ("配置联动校验", check_config_linkage),
        ("核心模块导入", check_core_imports),
    ]
    if not args.smoke:
        checks.append(("全脑模型初始化", check_brain_init))

    print("\n" + "=" * 60)
    print("  天道系统健康检查")
    print("=" * 60 + "\n")

    passed = 0
    failed = 0
    t_total = time.time()

    for name, check_fn in checks:
        print(f"[{name}]", end=" ")
        sys.stdout.flush()
        t0 = time.time()
        try:
            ok, msg = check_fn()
            elapsed = time.time() - t0
            if ok:
                passed += 1
                print(f"✓  ({elapsed:.1f}s)")
                print(f"    {msg}")
            else:
                failed += 1
                print(f"✗  ({elapsed:.1f}s)")
                print(f"    {msg}")
        except Exception as e:
            failed += 1
            print(f"✗  异常")
            print(f"    {type(e).__name__}: {e}")
        print()

    total_time = time.time() - t_total
    print("-" * 60)
    status = "PASS" if failed == 0 else "FAIL"
    print(f"  结果: {status}  |  通过: {passed}/{len(checks)}  |  耗时: {total_time:.1f}s")
    print("=" * 60 + "\n")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
