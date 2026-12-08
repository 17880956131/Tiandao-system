#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块ID注册表检查脚本
检查所有包是否在 core/module_id 中注册
"""

import os
import sys
from pathlib import Path


def main():
    project_root = Path(__file__).parent.parent
    src_dir = project_root / 'src' / 'tiandao'

    print("=" * 60)
    print("模块ID注册表检查")
    print("=" * 60)

    # 导入 module_id 系统
    sys.path.insert(0, str(src_dir.parent))
    try:
        from systems.tiandao.L5_0_core import get_registry
        from systems.tiandao.L5_0_core import MID
        registry = get_registry()
        print(f"✅ 已加载模块注册表，当前注册 {len(registry.list_all())} 个模块")
        print()
    except Exception as e:
        print(f"❌ 加载模块注册表失败: {e}")
        return 1

    # 检查顶层包是否都注册了
    top_level_packages = [
        d.name for d in src_dir.iterdir()
        if d.is_dir() and not d.name.startswith('.') and (d / '__init__.py').exists()
    ]

    print(f"顶层包列表: {top_level_packages}")
    print()

    # 验证包注册
    all_registered = True
    for pkg in top_level_packages:
        module_id = f"tiandao.{pkg}"
        info = registry.get(module_id)
        if info:
            print(f"✅ 包已注册: {module_id} ({info.description})")
        else:
            print(f"❌ 包未注册: {module_id}")
            all_registered = False
    print()

    if all_registered:
        print("=" * 60)
        print("✅ 所有检查通过！")
        print("=" * 60)
        return 0
    else:
        print("=" * 60)
        print("❌ 发现未注册的模块！")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
