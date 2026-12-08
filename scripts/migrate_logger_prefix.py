# -*- coding: utf-8 -*-
"""阶段3: 日志前缀集中化迁移脚本

将 logging.getLogger("tiandao.xxx") 替换为 get_logger("xxx"),
使日志前缀由 brand_config.yaml 驱动,支持品牌切换。

迁移规则:
  1. logging.getLogger("tiandao.xxx")  → get_logger("xxx")
  2. logging.getLogger("tiandao")      → get_logger()
  3. 添加 from common.L1_0_definitions.brand import get_logger 导入
  4. 保留 import logging (其他地方可能用到 logging.WARNING 等)
  5. 跳过 brand/ 包自身文件(避免循环导入)

用法:
  python scripts/migrate_logger_prefix.py          # dry-run(只报告)
  python scripts/migrate_logger_prefix.py --apply  # 实际修改
"""
import re
import os
import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

# 匹配模式
PATTERN_DOTTED = re.compile(r'logging\.getLogger\(["\']tiandao\.([^"\']+)["\']\)')
PATTERN_PLAIN = re.compile(r'logging\.getLogger\(["\']tiandao["\']\)')

IMPORT_LINE = "from common.L1_0_definitions.brand import get_logger"

# 跳过的文件(brand 包自身,避免循环导入)
SKIP_DIRS = {
    str(SRC_DIR / "common" / "L1_0_definitions" / "brand"),
}


import logging
_logger = logging.getLogger(__name__)
def should_skip(filepath: str) -> bool:
    """检查文件是否应该跳过"""
    for skip_dir in SKIP_DIRS:
        if filepath.replace("\\", "/").startswith(skip_dir.replace("\\", "/")):
            return True
    return False


def find_files_with_tiandao_logger(src_dir: Path) -> list:
    """查找所有包含 getLogger("tiandao...") 的 .py 文件"""
    matches = []
    for root, dirs, files in os.walk(src_dir):
        # 跳过 __pycache__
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
                if PATTERN_DOTTED.search(content) or PATTERN_PLAIN.search(content):
                    matches.append(fpath)
            except Exception as e:
                _logger.debug("find_files_with_tiandao_logger 操作失败: %s", e)
    return matches


def process_file(filepath: str, apply: bool = False) -> dict:
    """处理单个文件

    Returns:
        dict with keys: filepath, changed, replacements, import_added, error
    """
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

        # 统计替换数
        dotted_count = len(PATTERN_DOTTED.findall(content))
        plain_count = len(PATTERN_PLAIN.findall(content))
        total_replacements = dotted_count + plain_count

        if total_replacements == 0:
            return result

        # 执行替换
        content = PATTERN_DOTTED.sub(r'get_logger("\1")', content)
        content = PATTERN_PLAIN.sub("get_logger()", content)

        # 检查是否已有 get_logger 导入
        has_import = (
            "from common.L1_0_definitions.brand import get_logger" in content
            or "from common.L1_0_definitions.brand.brand_resolver import get_logger" in content
        )

        if not has_import:
            # 在模块级 import logging 后添加导入
            lines = content.split("\n")
            inserted = False
            for i, line in enumerate(lines):
                # 匹配模块级 import logging (不在函数/类内部)
                stripped = line.strip()
                if stripped == "import logging":
                    # 检查下一行是否已有 brand 导入
                    next_line = lines[i + 1] if i + 1 < len(lines) else ""
                    if "from common.L1_0_definitions.brand" not in next_line:
                        lines.insert(i + 1, IMPORT_LINE)
                        inserted = True
                    break

            if not inserted:
                # 如果没有模块级 import logging,在文件第一个 import 之后添加
                for i, line in enumerate(lines):
                    stripped = line.strip()
                    if stripped.startswith("import ") or stripped.startswith("from "):
                        # 找到最后一个顶层 import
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
                content = "\n".join(lines)
                result["import_added"] = True

        if content != original:
            result["changed"] = True
            result["replacements"] = total_replacements
            if apply:
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)

    except Exception as e:
        result["error"] = str(e)

    return result


def main():
    apply = "--apply" in sys.argv

    print("=" * 60)
    print("  阶段3: 日志前缀集中化迁移")
    print(f"  模式: {'APPLY (实际修改)' if apply else 'DRY-RUN (只报告)'}")
    print("=" * 60)
    print()

    # 查找文件
    files = find_files_with_tiandao_logger(SRC_DIR)
    print(f"找到 {len(files)} 个文件包含 getLogger('tiandao.*')")
    print()

    # 处理文件
    changed_files = 0
    total_replacements = 0
    import_added_count = 0
    errors = []

    for fpath in sorted(files):
        rel_path = os.path.relpath(fpath, PROJECT_ROOT)
        result = process_file(fpath, apply=apply)

        if result["error"]:
            errors.append((rel_path, result["error"]))
            print(f"  ERROR  {rel_path}: {result['error']}")
            continue

        if result["changed"]:
            changed_files += 1
            total_replacements += result["replacements"]
            if result["import_added"]:
                import_added_count += 1
            status = "MODIFIED" if apply else "WOULD MODIFY"
            print(
                f"  {status} {rel_path} "
                f"({result['replacements']} 替换"
                f"{', +import' if result['import_added'] else ''})"
            )

    print()
    print("=" * 60)
    print(f"  汇总:")
    print(f"    扫描文件: {len(files)}")
    print(f"    {'修改' if apply else '将修改'}文件: {changed_files}")
    print(f"    总替换数: {total_replacements}")
    print(f"    新增导入: {import_added_count}")
    if errors:
        print(f"    错误: {len(errors)}")
    if not apply:
        print()
        print("  这是 DRY-RUN。运行 python scripts/migrate_logger_prefix.py --apply 执行修改")
    print("=" * 60)


if __name__ == "__main__":
    main()
