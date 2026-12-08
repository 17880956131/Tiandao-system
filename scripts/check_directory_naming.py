"""项目目录命名规范违规检测脚本

用途：
    检测项目根目录是否出现禁用的目录名称（如 `config/`、`conf/` 等），
    以及源代码中是否出现违规的硬编码配置路径。

执行：
    python scripts/check_directory_naming.py

参考：
    - .trae/rules/directory-naming.md
    - docs/CONFIG_DIRECTORY_UNIFIED_DESIGN.md
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_DIRS = {
    "config": "configs",
    "conf": "configs",
    "cfg": "configs",
    "settings": "configs",
    "doc": "docs",
    "documentation": "docs",
    "log": "logs",
    "test": "tests",
    "testing": "tests",
    "script": "scripts",
    "temp": "tmp",
    "cache": "tmp",
    "deploy": "deployments",
    "deployment": "deployments",
    "build": "bin",
    "dist": "bin",
    "backup": "backups",
    "output": "logs/output",
    "tools": "scripts",
}

FORBIDDEN_PATH_PATTERN = re.compile(
    r"""["']\.?/?(?P<dir>config|conf|cfg|settings|doc|documentation|log|"""
    r"""test|testing|script|temp|cache|deploy|deployment|build|dist|backup|output|tools)/""")

ALLOWED_PATH_EXCEPTIONS = (
    "~/.config/",
    ".config/pip",
    "tiandao.L5_0_core.config",
    ".vscode/cspell",
    "automation_system/config",
    "/test/path/",
    "test/test_data.json",
    "test/data.txt",
    "test/../path",
    "cache/embeddings",
    "cache/intermediate",
    "tools/list",
    "tools/call",
)

# 路径重定向配置的正确目标路径（出现这些表示是重定向配置数据，非真实目录引用）
REDIRECT_TARGETS = ("configs/", "docs/", "scripts/", "tests/", "data/", "logs/", "tmp/", "backups/")

SCAN_EXTENSIONS = {".py", ".yaml", ".yml", ".json", ".toml"}
SKIP_DIRS = {
    "backup", "__pycache__", ".git", "node_modules", "tmp", "bin",
    ".venv", "venv", "env", ".env", "site-packages",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
    "mujoco210", "stc", ".trae",
    "third_party", "dependency-management",
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "client", "examples",
}

SKIP_FILES = {
    "backup_source_code.py",
    "migrate_data_structure.py",
}

SCAN_ROOT_DIRS = ("src", "scripts", "configs", "tests")


def check_root_directories() -> list[str]:
    violations: list[str] = []
    for child in PROJECT_ROOT.iterdir():
        if child.is_dir() and child.name in FORBIDDEN_DIRS:
            correct = FORBIDDEN_DIRS[child.name]
            violations.append(
                f"[ROOT-DIR] '{child.name}/' is forbidden, use '{correct}/' instead"
            )
    return violations


def _is_exception(line: str) -> bool:
    if any(token in line for token in ALLOWED_PATH_EXCEPTIONS):
        return True
    # 识别路径重定向配置数据（如 path/manager.py 中的 forbidden_variants 列表）
    # 模式：行中同时包含错误路径和正确路径，如 ("cfg/", "configs/")
    if any(target in line for target in REDIRECT_TARGETS):
        return True
    return False


def check_source_paths() -> list[str]:
    violations: list[str] = []
    for root_name in SCAN_ROOT_DIRS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in SCAN_EXTENSIONS:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.name == Path(__file__).name:
                continue
            if path.name in SKIP_FILES:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                match = FORBIDDEN_PATH_PATTERN.search(line)
                if not match:
                    continue
                if _is_exception(line):
                    continue
                rel = path.relative_to(PROJECT_ROOT)
                bad = match.group("dir")
                correct = FORBIDDEN_DIRS.get(bad, "<see-rule>")
                violations.append(
                    f"[SRC-PATH] {rel}:{lineno}: '{bad}/' -> use '{correct}/' | {line.strip()[:120]}"
                )
    return violations


def main() -> int:
    print("=" * 70)
    print("Tiandao Directory Naming Compliance Check")
    print("=" * 70)

    root_violations = check_root_directories()
    src_violations = check_source_paths()

    if root_violations:
        print("\n[X] Root directory violations:")
        for v in root_violations:
            print(f"  {v}")
    else:
        print("\n[OK] No root directory violations")

    if src_violations:
        print(f"\n[X] Source path violations: {len(src_violations)}")
        for v in src_violations[:50]:
            print(f"  {v}")
        if len(src_violations) > 50:
            print(f"  ... and {len(src_violations) - 50} more")
    else:
        print("[OK] No source path violations")

    total = len(root_violations) + len(src_violations)
    print("\n" + "=" * 70)
    if total == 0:
        print("[PASS] All checks passed.")
        return 0
    print(f"[FAIL] Found {total} violations. See .trae/rules/directory-naming.md")
    return 1


if __name__ == "__main__":
    sys.exit(main())
