# -*- coding: utf-8 -*-
"""
清理空目录（只有 __init__.py 的目录）
"""

import os
import shutil
from pathlib import Path

import logging
_logger = logging.getLogger(__name__)
def is_empty_module_dir(dir_path):
    """检查目录是否只有 __init__.py 文件"""
    try:
        files = [f for f in os.listdir(dir_path) if f != '__pycache__']
        if len(files) == 1 and files[0] == '__init__.py':
            return True
        return False
    except Exception as e:
        return False

def main():
    print("=" * 60)
    print("清理空模块目录")
    print("=" * 60)
    
    core_dir = str(Path(__file__).resolve().parent.parent / "src" / "common" / "L5_0_core")
    removed_count = 0
    kept_count = 0
    
    # 获取所有子目录
    for item in os.listdir(core_dir):
        item_path = os.path.join(core_dir, item)
        if not os.path.isdir(item_path):
            continue
        
        # 跳过 __pycache__
        if item == '__pycache__':
            continue
        
        if is_empty_module_dir(item_path):
            print(f"❌ 删除空目录: {item}")
            shutil.rmtree(item_path)
            removed_count += 1
        else:
            print(f"✅ 保留有效目录: {item}")
            kept_count += 1
    
    print("\n" + "=" * 60)
    print(f"完成！")
    print(f"删除空目录: {removed_count}")
    print(f"保留有效目录: {kept_count}")
    print("=" * 60)

if __name__ == "__main__":
    main()