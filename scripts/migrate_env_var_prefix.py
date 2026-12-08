# -*- coding: utf-8 -*-
"""阶段4: 环境变量前缀迁移脚本

将代码中硬编码的 os.environ.get("TIANDAO_XXX") / os.getenv("TIANDAO_XXX")
替换为 get_env_var("XXX"), 使环境变量前缀由 brand_config.yaml 驱动。

迁移规则:
  1. os.environ.get("TIANDAO_XXX", default)  → get_env_var("XXX", default)
  2. os.getenv("TIANDAO_XXX", default)       → get_env_var("XXX", default)
  3. os.environ.get("TIANDAO_XXX")           → get_env_var("XXX")
  4. os.getenv("TIANDAO_XXX")                → get_env_var("XXX")
  5. 添加 from common.L1_0_definitions.brand import get_env_var 导入
  6. 保留 import os (其他地方可能用到 os.path 等)
  7. 跳过 brand/ 包自身文件(避免循环导入)
  8. 跳过 scripts/_legacy/ 下的旧脚本(历史归档,不修改)

注意: 仅替换 os.environ.get/os.getenv 形式,
      不替换 os.environ["TIANDAO_XXX"] 形式(赋值语义不同,需手动检查)。

用法:
  python scripts/migrate_env_var_prefix.py          # dry-run(只报告)
  python scripts/migrate_env_var_prefix.py --apply  # 实际修改
"""
import re
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

# 匹配模式: os.environ.get("TIANDAO_XXX", default) 或 os.getenv("TIANDAO_XXX", default)
# 保留 default 参数(可能是字符串字面量、变量名、None 等)
# 注意: 处理单引号和双引号两种形式
PATTERN_ENVIRON = re.compile(
    r'os\.environ\.get\(\s*["\']TIANDAO_([A-Z_][A-Z0-9_]*)["\']\s*(?:,\s*([^)]+))?\)'
)
PATTERN_GETENV = re.compile(
    r'os\.getenv\(\s*["\']TIANDAO_([A-Z_][A-Z0-9_]*)["\']\s*(?:,\s*([^)]+))?\)'
)

IMPORT_LINE = "from common.L1_0_definitions.brand import get_env_var"

# 跳过的目录
SKIP_DIRS = {
    str(SRC_DIR / "common" / "L1_0_definitions" / "brand"),  # 避免循环导入
    str(PROJECT_ROOT / "scripts" / "_legacy"),                 # 历史归档
    str(PROJECT_ROOT / "logs"),                                # 日志目录
}


import logging
_logger = logging.getLogger(__name__)
def should_skip(filepath: str) -> bool:
    """检查文件是否应跳过"""
    norm = os.path.normpath(filepath)
    for skip_dir in SKIP_DIRS:
        if norm.startswith(skip_dir):
            return True
    return False


def find_files_with_tiandao_env(src_dir: Path) -> list:
    """查找所有包含 os.environ.get('TIANDAO_*') 的 .py 文件"""
    matches = []
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            if should_skip(fpath):
                continue
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                if PATTERN_ENVIRON.search(content) or PATTERN_GETENV.search(content):
                    matches.append(fpath)
            except Exception as e:
                _logger.debug("find_files_with_tiandao_env 操作失败: %s", e)
    return matches


def replace_pattern(content: str, pattern, replacer) -> tuple:
    """执行替换并返回 (新内容, 替换数)"""
    count = 0

    def _replace(match):
        nonlocal count
        count += 1
        return replacer(match)

    new_content = pattern.sub(_replace, content)
    return new_content, count


def make_replacement(match) -> str:
    """生成替换字符串

    Args:
        match: 正则匹配对象

    Returns:
        替换后的字符串
    """
    var_name = match.group(1)  # XXX 部分
    default = match.group(2)   # default 参数(可能为 None)

    if default is not None:
        return f'get_env_var("{var_name}", {default.strip()})'
    else:
        return f'get_env_var("{var_name}")'


def add_import_if_needed(content: str) -> tuple:
    """如果需要,添加 brand import

    Returns:
        (新内容, 是否添加了 import)
    """
    # 检查是否已有 brand import
    has_import = (
        "from common.L1_0_definitions.brand import get_env_var" in content
        or "from common.L1_0_definitions.brand.brand_resolver import get_env_var" in content
    )

    if has_import:
        return content, False

    # 在模块级 import 区域添加
    lines = content.split("\n")
    inserted = False

    # 优先位置: import os 之后
    for i, line in enumerate(lines):
        if line == "import os":
            # 检查下一行是否已有 brand 导入
            next_line = lines[i + 1] if i + 1 < len(lines) else ""
            if "from common.L1_0_definitions.brand" not in next_line:
                lines.insert(i + 1, IMPORT_LINE)
                inserted = True
            break

    if not inserted:
        # 回退: 在第一个顶层 import 之后
        for i, line in enumerate(lines):
            stripped = line.strip()
            # 跳过空行、注释、docstring
            if not stripped or stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                continue
            if stripped.startswith("import ") or stripped.startswith("from "):
                # 找最后一个顶层 import
                j = i
                while j + 1 < len(lines):
                    next_stripped = lines[j + 1].strip()
                    if next_stripped.startswith("import ") or next_stripped.startswith("from "):
                        j += 1
                    else:
                        break
                lines.insert(j + 1, IMPORT_LINE)
                inserted = True
                break

    if inserted:
        return "\n".join(lines), True
    return content, False


def process_file(filepath: str, apply: bool = False) -> dict:
    """处理单个文件"""
    result = {
        "filepath": filepath,
        "changed": False,
        "replacements": 0,
        "import_added": False,
        "error": None,
    }

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        original = content

        # 执行替换
        content, count1 = replace_pattern(content, PATTERN_ENVIRON, make_replacement)
        content, count2 = replace_pattern(content, PATTERN_GETENV, make_replacement)
        total_replacements = count1 + count2

        if total_replacements == 0:
            return result

        # 添加 import
        content, import_added = add_import_if_needed(content)

        if content != original:
            result["changed"] = True
            result["replacements"] = total_replacements
            result["import_added"] = import_added
            if apply:
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)

    except Exception as e:
        result["error"] = str(e)

    return result


def main():
    apply = "--apply" in sys.argv

    print("=" * 60)
    if apply:
        print("  阶段4 环境变量前缀迁移 (--apply 模式)")
    else:
        print("  阶段4 环境变量前缀迁移 (dry-run 模式)")
    print("=" * 60)

    files = find_files_with_tiandao_env(SRC_DIR)
    print(f"扫描文件: {len(files)}")

    total_replacements = 0
    total_imports_added = 0
    changed_files = 0
    errors = []

    for filepath in files:
        r = process_file(filepath, apply=apply)
        if r["error"]:
            errors.append(r)
            continue
        if r["changed"]:
            changed_files += 1
            total_replacements += r["replacements"]
            if r["import_added"]:
                total_imports_added += 1
            rel = os.path.relpath(filepath, PROJECT_ROOT)
            print(f"  [{'APPLY' if apply else 'DRY'}] {rel}: {r['replacements']} 替换, import_added={r['import_added']}")

    print()
    print(f"=== 汇总 ===")
    print(f"扫描文件: {len(files)}")
    print(f"修改文件: {changed_files}")
    print(f"总替换数: {total_replacements}")
    print(f"新增导入: {total_imports_added}")
    if errors:
        print(f"错误: {len(errors)}")
        for e in errors:
            print(f"  [ERR] {e['filepath']}: {e['error']}")

    if not apply:
        print()
        print("提示: 这是 dry-run 模式。要实际修改, 运行:")
        print("  python scripts/migrate_env_var_prefix.py --apply")


if __name__ == "__main__":
    main()
