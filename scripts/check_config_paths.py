# -*- coding: utf-8 -*-
"""
配置路径一致性自动校验脚本
==========================

功能：
  扫描 configs/ 目录下所有 .yaml/.json 文件，
  检查里面引用的相对路径是否真实存在，
  找出死引用（指向不存在文件的路径）。

使用方式：
  python scripts/check_config_paths.py
  python scripts/check_config_paths.py --verbose  # 显示详细信息

创建时间：2026-09-20
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
CONFIGS_DIR = PROJECT_ROOT / "configs"

# 匹配相对路径的正则（匹配 configs/ 开头的路径，或者 ./ 开头的路径）
# 匹配模式：
#   1. configs/xxx/yyy.yaml
#   2. ./xxx/yyy.yaml
PATH_PATTERN = re.compile(
    r'(?:configs/|'  # configs/ 开头
    r'\./)'          # 或者 ./ 开头
    r'[a-zA-Z0-9_/\-]+\.(?:yaml|yml|json|py|txt)'
)


def scan_config_files() -> List[Path]:
    """扫描所有配置文件"""
    config_files = []
    for ext in ["*.yaml", "*.yml", "*.json"]:
        for p in CONFIGS_DIR.rglob(ext):
            # 跳过备份目录
            if "backup" in str(p).lower():
                continue
            config_files.append(p)
    return config_files


def extract_referenced_paths(content: str) -> List[str]:
    """从文件内容中提取引用的路径"""
    paths = set()
    for match in PATH_PATTERN.finditer(content):
        path = match.group(0)
        paths.add(path)
    return list(paths)


def check_path_exists(ref_path: str) -> bool:
    """检查引用的路径是否真实存在"""
    # 去掉 ./ 前缀
    if ref_path.startswith("./"):
        ref_path = ref_path[2:]
    
    full_path = PROJECT_ROOT / ref_path
    return full_path.exists()


def main():
    print("=" * 70)
    print("配置路径一致性校验")
    print("=" * 70)
    print(f"\n项目根目录: {PROJECT_ROOT}")
    print(f"配置目录: {CONFIGS_DIR}")
    
    # 1. 扫描所有配置文件
    print("\n[1/3] 扫描配置文件...")
    config_files = scan_config_files()
    print(f"  找到 {len(config_files)} 个配置文件")
    
    # 2. 提取所有引用的路径
    print("\n[2/3] 提取引用路径...")
    all_refs = []  # (file_path, ref_path)
    for f in config_files:
        try:
            content = f.read_text(encoding='utf-8')
            refs = extract_referenced_paths(content)
            for ref in refs:
                all_refs.append((f, ref))
        except Exception as e:
            print(f"  ⚠️  读取失败: {f.name}: {e}")
    
    print(f"  共提取 {len(all_refs)} 个路径引用")
    
    # 3. 检查路径是否存在
    print("\n[3/3] 检查路径是否存在...")
    dead_refs = []
    ok_count = 0
    for file_path, ref_path in all_refs:
        if check_path_exists(ref_path):
            ok_count += 1
        else:
            rel_file = file_path.relative_to(PROJECT_ROOT)
            dead_refs.append((rel_file, ref_path))
    
    print(f"  ✅ 有效路径: {ok_count}")
    print(f"  ❌ 死引用: {len(dead_refs)}")
    
    # 4. 输出死引用清单
    if dead_refs:
        print("\n" + "=" * 70)
        print("死引用清单（指向不存在文件的路径）")
        print("=" * 70)
        for file_path, ref_path in dead_refs:
            print(f"  📄 {file_path}")
            print(f"     → {ref_path}")
            print()
    else:
        print("\n🎉 没有死引用！所有路径都正常。")
    
    # 5. 汇总
    print("=" * 70)
    print("校验完成")
    print("=" * 70)
    
    if dead_refs:
        print(f"\n⚠️  发现 {len(dead_refs)} 个死引用，请修复！")
        sys.exit(1)
    else:
        print("\n✅ 配置路径一致性检查通过！")
        sys.exit(0)


if __name__ == "__main__":
    main()
