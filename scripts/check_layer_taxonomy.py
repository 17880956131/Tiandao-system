"""层级分类法冻结与硬编码绝对路径检测脚本（防复发门禁 1）

用途：
    1. 冻结 src/common 的 L0–L5 目录分类法（禁止新增/重命名/移动 L 层）。
    2. 依据 configs/common/path/path_registry.yaml 校验项目根目录白名单。
    3. 检测源代码中硬编码的本地绝对路径（Windows 用户目录 / POSIX 家目录 / 项目绝对路径）。

    本脚本与既有脚本互补，不重复其职责：
      - check_directory_naming.py：根目录"禁用名黑名单" + 源码违规配置路径
      - check_config_paths.py    ：configs 内死引用
      - 本脚本                   ：L 层目录分类法冻结 + 根目录白名单 + 硬编码绝对路径

设计原则（追加式约束，不改动现有功能）：
    - 只检查"已被 Git 跟踪"的目录，纯运行时/生成目录（resources/ storage/ tmp/
      __pycache__/ build/ src/common/data/ 等）不纳入结构判定，避免误伤本地产物。
    - 历史存量违规以"基线快照"冻结（仅告警不阻断）；只有"新增"违规才阻断。
      基线快照见 scripts/layer_taxonomy_baseline.json，存量治理完成后可随时收敛。

执行：
    python scripts/check_layer_taxonomy.py
    python scripts/check_layer_taxonomy.py --ci
    python scripts/check_layer_taxonomy.py --update-baseline   # 冻结当前存量（生成/刷新基线）
    python scripts/check_layer_taxonomy.py --report-json data/tmp/layer_taxonomy.json

参考：
    - .trae/rules/directory-naming.md
    - configs/common/path/path_registry.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATH_REGISTRY = PROJECT_ROOT / "configs" / "common" / "path" / "path_registry.yaml"

LAYER_DIR = PROJECT_ROOT / "src" / "common"

BASELINE_FILE = PROJECT_ROOT / "scripts" / "layer_taxonomy_baseline.json"

# 冻结的 L 层分类法（禁止新增、重命名、移动；如需变更须先修订规则并同步本清单）
FROZEN_LAYERS = (
    "L0_0_adapters",
    "L1_0_definitions",
    "L2_0_tools",
    "L3_0_base",
    "L4_0_engines",
    "L4_1_models",
    "L5_0_core",
    "L5_1_system",
    "L5_2_services",
)

# 根目录白名单补充项：已批准但未在 path_registry.yaml 中单独声明的目录
EXTRA_ALLOWED_ROOTS = {
    "client",
    "deployments",
    "requirements",
}

# 硬编码绝对路径模式
WINDOWS_USER_PATH = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\s\"']+")
WINDOWS_PROJECT_PATH = re.compile(
    r"[A-Za-z]:[\\/][^\s\"']*Tiandao-system[^\s\"']*", re.IGNORECASE
)
POSIX_HOME_PATH = re.compile(r"(?<![\w.])/(?:home|Users)/([A-Za-z0-9_.-]+)/")
# 允许的 POSIX 家目录用户：manus 为沙箱虚拟文件系统语义，非本机真实路径
POSIX_ALLOWED_USERS = {"manus"}

SCAN_ROOTS = ("src", "scripts", "configs", "tests")
SCAN_EXTENSIONS = {".py", ".yaml", ".yml", ".json", ".toml", ".ps1", ".bat", ".sh"}
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".env",
    "node_modules",
    "tmp",
    "bin",
    "third_party",
    "site-packages",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "过期硬编码",
    "backup",
    "backups",
}


# [P1017-续 2026-11-13] git 不在 PATH 时回退常见安装位置（与 check_bat_crlf.py 同一处置）。
# 原实现直接把 "git" 交给 subprocess：找不到就返回 None，而 None 的语义是
# "不过滤、扫描磁盘全部目录"，于是 build/ resources/ storage/ torchinductor_*/
# tiandao_audio_worker/ 等未跟踪运行目录被误判为『新增根目录违规』，门禁永久 exit=1。
_GIT_CANDIDATES = (
    r"C:\Program Files\Git\cmd\git.exe",
    r"C:\Program Files\Git\bin\git.exe",
    r"C:\Program Files (x86)\Git\cmd\git.exe",
)


def _git_exe() -> str:
    exe = shutil.which("git")
    if exe:
        return exe
    for cand in _GIT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return "git"


def _run_git(args: list[str]) -> str | None:
    """执行只读 git 命令；失败（无 git / 非仓库）返回 None 以退化为不过滤。"""
    try:
        proc = subprocess.run(
            [_git_exe(), "-c", "core.quotePath=false", *args],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def tracked_top_level_dirs() -> set[str] | None:
    """HEAD 中被跟踪的顶层条目名（含文件）；用于剔除纯运行时目录。"""
    out = _run_git(["ls-tree", "HEAD", "--name-only"])
    if out is None:
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def tracked_layers() -> set[str] | None:
    """HEAD 中被跟踪的 src/common 子层级名。"""
    out = _run_git(["ls-tree", "HEAD:src/common", "--name-only"])
    if out is None:
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def load_registry_roots() -> set[str]:
    """从 path_registry.yaml 的 paths: 段解析顶层根目录（不含 '/' 的规范路径）"""
    if not PATH_REGISTRY.exists():
        return set()
    roots: set[str] = set()
    in_paths = False
    for raw in PATH_REGISTRY.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if not line[:1].isspace():
            in_paths = line.strip() == "paths:"
            continue
        if not in_paths:
            continue
        match = re.match(r"^\s{4}path:\s*(\S+)\s*$", line)
        if not match:
            continue
        value = match.group(1).strip().strip("'\"")
        if value and "/" not in value and not value.startswith("."):
            roots.add(value)
    return roots


def load_baseline() -> dict:
    if BASELINE_FILE.exists():
        try:
            data = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"root_dirs": [], "abs_paths": []}
        return {
            "root_dirs": list(data.get("root_dirs", [])),
            "abs_paths": list(data.get("abs_paths", [])),
        }
    return {"root_dirs": [], "abs_paths": []}


def check_l_layer_taxonomy(tracked: set[str] | None) -> list[str]:
    """L 层分类法冻结检查（存量结构，不做基线豁免：层级移动/改名必须阻断）"""
    violations: list[str] = []
    if not LAYER_DIR.exists():
        return [f"[LAYER] 缺少 {LAYER_DIR.relative_to(PROJECT_ROOT).as_posix()}"]

    actual = {
        child.name
        for child in LAYER_DIR.iterdir()
        if child.is_dir() and not child.name.startswith(".") and child.name != "__pycache__"
    }
    if tracked is not None:
        actual &= tracked
    frozen = set(FROZEN_LAYERS)

    for name in sorted(actual - frozen):
        violations.append(
            f"[LAYER] src/common/{name}/ 不在冻结分类法中（L 层禁止新增/重命名）"
        )
    for name in sorted(frozen - actual):
        violations.append(f"[LAYER] src/common/{name}/ 缺失（分类法被破坏）")
    return violations


def collect_root_candidates(
    tracked: set[str] | None,
) -> list[tuple[str, str]]:
    """返回 (key, message)：未在白名单中的根目录。key 用于基线比对。"""
    whitelist = load_registry_roots() | EXTRA_ALLOWED_ROOTS
    items: list[tuple[str, str]] = []
    for child in sorted(PROJECT_ROOT.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name in whitelist:
            continue
        if tracked is not None and child.name not in tracked:
            continue
        items.append(
            (
                child.name,
                f"[ROOT-DIR] '{child.name}/' 未在 path_registry.yaml 白名单中"
                "（新增根目录须先在 path_registry.yaml 声明）",
            )
        )
    return items


def _iter_abs_matches(line: str) -> list[str]:
    """提取行内硬编码绝对路径；重叠匹配取最长，避免父子路径重复计数。"""
    spans: list[tuple[int, int, str]] = []
    for match in WINDOWS_USER_PATH.finditer(line):
        spans.append((match.start(), match.end(), match.group(0)))
    for match in WINDOWS_PROJECT_PATH.finditer(line):
        spans.append((match.start(), match.end(), match.group(0)))
    for match in POSIX_HOME_PATH.finditer(line):
        if match.group(1) in POSIX_ALLOWED_USERS:
            continue
        spans.append((match.start(), match.end(), match.group(0)))

    kept: list[str] = []
    seen: set[str] = set()
    for start, end, text in spans:
        contained = any(
            s <= start and end <= e and (s, e) != (start, end)
            for s, e, _ in spans
        )
        if contained or text in seen:
            continue
        seen.add(text)
        kept.append(text)
    return kept


def collect_abs_candidates() -> list[tuple[str, str]]:
    """返回 (key, message)：硬编码绝对路径。key = "{rel}::{matched}"。"""
    items: list[tuple[str, str]] = []
    self_name = Path(__file__).name
    for root_name in SCAN_ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in SCAN_EXTENSIONS:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.name in (self_name, BASELINE_FILE.name):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if "://" in line:
                    continue
                for matched in _iter_abs_matches(line):
                    key = f"{rel}::{matched}"
                    msg = (
                        f"[ABS-PATH] {rel}:{lineno}: 硬编码绝对路径 "
                        f"'{matched[:80]}' | {line.strip()[:100]}"
                    )
                    items.append((key, msg))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="层级分类法冻结 + 硬编码绝对路径检测（防复发门禁 1）"
    )
    parser.add_argument("--ci", action="store_true", help="CI 模式：基线告警也视为失败")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="将当前全部存量违规写入基线快照（存量治理用）",
    )
    parser.add_argument(
        "--report-json", metavar="PATH", default=None, help="将结果写入 JSON 报告"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Tiandao Layer Taxonomy & Absolute Path Gate (门禁 1)")
    print("=" * 70)

    tracked = tracked_top_level_dirs()
    tracked_lyr = tracked_layers()

    layer_violations = check_l_layer_taxonomy(tracked_lyr)
    if tracked is None:
        print(
            "\n[SKIP] git 不可用（PATH 与常见安装位置均未找到）：本项跳过，不计违规。"
            "\n       『扫描磁盘全部目录』会把未跟踪运行目录（build/ resources/ storage/"
            "\n       torchinductor_*/ tiandao_audio_worker/ …）误判为新增根目录，见 P1017 §九。"
        )
        root_items: list[tuple[str, str]] = []
    else:
        root_items = collect_root_candidates(tracked)
    abs_items = collect_abs_candidates()

    if args.update_baseline:
        payload = {
            "_comment": "存量为防复发门禁 1 冻结的基线；仅『新增』违规会阻断。",
            "root_dirs": sorted({key for key, _ in root_items}),
            "abs_paths": sorted({key for key, _ in abs_items}),
        }
        BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n[BASELINE] 已写入 {BASELINE_FILE.name}：")
        print(f"  根目录 {len(payload['root_dirs'])} 条 / 绝对路径 {len(payload['abs_paths'])} 条")
        return 0

    baseline = load_baseline()
    base_root = set(baseline["root_dirs"])
    base_abs = set(baseline["abs_paths"])

    root_violations = [msg for key, msg in root_items if key not in base_root]
    root_warnings = [msg + "（已知遗留，基线冻结）" for key, msg in root_items if key in base_root]
    abs_violations = [msg for key, msg in abs_items if key not in base_abs]
    abs_warnings = [msg + "（已知遗留，基线冻结）" for key, msg in abs_items if key in base_abs]

    def report(title: str, violations: list[str], warnings: list[str]) -> None:
        if violations:
            print(f"\n[X] {title}: {len(violations)} 条")
            for item in violations[:50]:
                print(f"  {item}")
            if len(violations) > 50:
                print(f"  ... 其余 {len(violations) - 50} 条省略")
        else:
            print(f"\n[OK] {title}")
        if warnings:
            print(f"  [!] 基线遗留 {len(warnings)} 条（不阻断）：")
            for item in warnings[:20]:
                print(f"      {item}")
            if len(warnings) > 20:
                print(f"      ... 其余 {len(warnings) - 20} 条省略")

    report("L 层分类法冻结", layer_violations, [])
    report("根目录白名单", root_violations, root_warnings)
    report("硬编码绝对路径", abs_violations, abs_warnings)

    violations = layer_violations + root_violations + abs_violations
    warnings = root_warnings + abs_warnings

    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"violations": violations, "warnings": warnings},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n" + "=" * 70)
    if violations:
        print(
            f"[FAIL] 发现 {len(violations)} 条新增违规。"
            "参见 .trae/rules/project_rules.md 与 .trae/rules/directory-naming.md"
        )
        return 1
    if args.ci and warnings:
        print(
            f"[FAIL] 严格模式（--ci）：基线遗留 {len(warnings)} 条告警视为失败。"
            "如为存量治理阶段，请勿使用 --ci。"
        )
        return 1
    print(f"[PASS] 无新增违规（基线遗留 {len(warnings)} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
