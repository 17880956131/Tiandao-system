#!/usr/bin/env python3
"""将 tiandao/ 下目录重命名为 L{x}_{y}_{name} 坐标格式

坐标系：(x, y) = (层级深度, 层内模块序号)
- x: 0~6，对应七层架构
- y: 层内模块序号，从 0 开始

重命名映射：
  L0_adapters/     → L0_0_adapters/
  L1_definitions/  → L1_0_definitions/
  tools/           → L2_0_tools/
  L3_foundation/   → L3_0_foundation/
  L4_engines/      → L4_0_engines/
  models/          → L4_1_models/
  L5_core/         → L5_0_core/
  system/          → L5_1_system/
  services/        → L5_2_services/
"""
from pathlib import Path
import shutil

SRC = Path("src")
TIANDAO = SRC / "tiandao"

# 重命名映射：旧名 → 新名
RENAMES = {
    "L0_adapters": "L0_0_adapters",
    "L1_definitions": "L1_0_definitions",
    "tools": "L2_0_tools",
    "L3_foundation": "L3_0_foundation",
    "L4_engines": "L4_0_engines",
    "models": "L4_1_models",
    "L5_core": "L5_0_core",
    "system": "L5_1_system",
    "services": "L5_2_services",
}

# 导入路径替换：旧路径 → 新路径
IMPORT_RENAMES = {
    # L0
    "tiandao.L0_0_adapters": "tiandao.L0_0_adapters",
    "tiandao/L0_0_adapters/": "tiandao/L0_0_adapters/",
    "src/tiandao/L0_0_adapters": "src/tiandao/L0_0_adapters",
    # L1
    "tiandao.L1_0_definitions": "tiandao.L1_0_definitions",
    "tiandao/L1_0_definitions/": "tiandao/L1_0_definitions/",
    "src/tiandao/L1_0_definitions": "src/tiandao/L1_0_definitions",
    # L2: tools → L2_0_tools
    "tiandao.L2_0_tools": "tiandao.L2_0_tools",
    "tiandao/L2_0_tools/": "tiandao/L2_0_tools/",
    "src/tiandao/L2_0_tools": "src/tiandao/L2_0_tools",
    # L3
    "common.L3_0_base": "common.L3_0_base",
    "tiandao/L3_0_foundation/": "tiandao/L3_0_foundation/",
    "src/tiandao/L3_0_foundation": "src/tiandao/L3_0_foundation",
    # L4 engines
    "tiandao.L4_0_engines": "tiandao.L4_0_engines",
    "tiandao/L4_0_engines/": "tiandao/L4_0_engines/",
    "src/tiandao/L4_0_engines": "src/tiandao/L4_0_engines",
    # L4 models
    "tiandao.L4_1_models": "tiandao.L4_1_models",
    "tiandao/L4_1_models/": "tiandao/L4_1_models/",
    "src/tiandao/L4_1_models": "src/tiandao/L4_1_models",
    # L5 core
    "tiandao.L5_0_core": "tiandao.L5_0_core",
    "tiandao/L5_0_core/": "tiandao/L5_0_core/",
    "src/tiandao/L5_0_core": "src/tiandao/L5_0_core",
    # L5 system
    "tiandao.L5_1_system": "tiandao.L5_1_system",
    "tiandao/L5_1_system/": "tiandao/L5_1_system/",
    "src/tiandao/L5_1_system": "src/tiandao/L5_1_system",
    # L5 services
    "tiandao.L5_2_services": "tiandao.L5_2_services",
    "tiandao/L5_2_services/": "tiandao/L5_2_services/",
    "src/tiandao/L5_2_services": "src/tiandao/L5_2_services",
}


import logging
_logger = logging.getLogger(__name__)
def rename_dirs():
    """重命名目录"""
    print("重命名目录:")
    for old_name, new_name in RENAMES.items():
        old_path = TIANDAO / old_name
        new_path = TIANDAO / new_name
        
        if not old_path.exists():
            print(f"  ⚠️  不存在: {old_name}")
            continue
        
        if new_path.exists():
            print(f"  ⚠️  已存在: {new_name}")
            continue
        
        old_path.rename(new_path)
        py_count = len(list(new_path.rglob("*.py")))
        print(f"  ✅ {old_name} → {new_name} ({py_count} py)")
    
    # 删除 __pycache__ 目录（会导致旧导入缓存问题）
    pycache = TIANDAO / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)
        print(f"  🗑️  删除: __pycache__")


def update_file(filepath: Path, replacements: list) -> bool:
    """更新文件中的内容"""
    try:
        text = filepath.read_text(encoding="utf-8")
    except Exception as e:
        return False
    
    original = text
    # 按长度降序排列，避免部分匹配
    for old, new in sorted(replacements, key=lambda x: len(x[0]), reverse=True):
        text = text.replace(old, new)
    
    if text != original:
        filepath.write_text(text, encoding="utf-8")
        return True
    return False


def update_all_paths():
    """更新所有文件中的路径"""
    replacements = list(IMPORT_RENAMES.items())
    
    # Python 文件
    py_updated = 0
    for py_file in SRC.rglob("*.py"):
        if update_file(py_file, replacements):
            py_updated += 1
    print(f"  Python 文件: 更新了 {py_updated} 个")
    
    # 配置文件
    cfg_updated = 0
    config_dir = Path("configs")
    if config_dir.exists():
        for cfg_file in list(config_dir.rglob("*.yaml")) + list(config_dir.rglob("*.yml")) + list(config_dir.rglob("*.json")):
            if update_file(cfg_file, replacements):
                cfg_updated += 1
    print(f"  配置文件: 更新了 {cfg_updated} 个")
    
    # 脚本文件
    script_updated = 0
    scripts_dir = Path("scripts")
    if scripts_dir.exists():
        for py_file in scripts_dir.rglob("*.py"):
            if update_file(py_file, replacements):
                script_updated += 1
    print(f"  脚本文件: 更新了 {script_updated} 个")
    
    # 文档文件
    doc_updated = 0
    docs_dir = Path("docs")
    if docs_dir.exists():
        for md_file in docs_dir.rglob("*.md"):
            if update_file(md_file, replacements):
                doc_updated += 1
    print(f"  文档文件: 更新了 {doc_updated} 个")
    
    return py_updated + cfg_updated + script_updated + doc_updated


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="实际执行")
    args = parser.parse_args()
    
    print("=" * 70)
    print("将 tiandao/ 目录重命名为 L{x}_{y}_{name} 坐标格式")
    print("=" * 70)
    
    print("\n当前目录:")
    for d in sorted(TIANDAO.iterdir()):
        if d.is_dir() and d.name != "__pycache__":
            py_count = len(list(d.rglob("*.py")))
            new_name = RENAMES.get(d.name, d.name)
            coord = f"({new_name[1]},{new_name[3]})" if new_name.startswith("L") and "_" in new_name[2:] else "?"
            print(f"  {d.name:20s} → {new_name:20s}  {coord}")
    
    if not args.execute:
        print("\n预览模式（加 --execute 实际执行）")
        return
    
    print("\n第一步：重命名目录")
    rename_dirs()
    
    print("\n第二步：更新导入路径")
    total = update_all_paths()
    
    print(f"\n总计更新了 {total} 个文件")


if __name__ == "__main__":
    main()
