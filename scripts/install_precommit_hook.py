"""生成 .git/hooks/pre-commit：提交阶段走 `run --files`，绕开 pre-commit 的 stash（幂等安装器）。

三层根因（2026-11-13 实测，见 docs/validation/P1017 续 §九、§十）：
    1) 默认缓存 ~/.cache/pre-commit 在 .venv Python 可写范围之外：sqlite 报
       "attempt to write a readonly database"，log/.lock 报 PermissionError，
       **任何提交在启动阶段即失败**。→ 缓存改到 <repo>/.git/pc-home。
    2) .pre-commit-config.yaml 里 pre-commit-hooks / ruff-pre-commit 两个远程仓库的 9 个 hook
       全是 stages: [manual]，提交阶段不执行；但 Store 仍按整份 config 做 install
       （git clone + submodule update）。本机无国际网络，且 ucrt64 git spawn usr/bin/sh
       在受限 Job 下崩溃（0xC0000022）。→ 提交阶段改指 .pre-commit-config.local.yaml。
    3) `hook-impl` 形态会进入 staged_files_only：`git checkout -- .` 丢弃**全部未暂存改动**，
       hook 跑完再 `git apply` 还原；还原失败即把他线改动留在"已丢弃"状态。
       本仓多执行线共享工作区，实测发生过一次（约 140 条他线改动未回到工作区）。
       → 改为 `run --files <暂存列表>`：`run.py:344 stash = not args.all_files and not args.files`，
         传了 files 就不 stash，不 checkout、不 apply，工作区零接触（实测 DELTA=0）。

用法：
    python scripts/install_precommit_hook.py           # 生成/覆盖 hook
    python scripts/install_precommit_hook.py --check   # 只校验，exit=0 表示已是新形态

注意：`pre-commit install` 会重新生成 hook 并覆盖本改造，重装后需再跑一次本脚本。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOCAL_CONFIG = ".pre-commit-config.local.yaml"
RUNNER_REL = "scripts/precommit_staged_runner.py"

MARKER_RUNNER = "precommit_staged_runner.py"
MARKER_HOME = "PRE_COMMIT_HOME="
MARKER_OLD_FORM = "hook-impl"

HOOK_TEMPLATE = """#!/bin/sh
# [P1017续 §十 2026-11-13] 提交阶段闸门：run --files，不 stash、不动工作区
# 由 scripts/install_precommit_hook.py 生成；`pre-commit install` 会覆盖，重装后请重跑安装器
INSTALL_PYTHON='{python}'
HERE="$(cd "$(dirname "$0")" && pwd -W)"
PRE_COMMIT_HOME="$(cd "$HERE/.." && pwd -W)/pc-home"
export PRE_COMMIT_HOME
exec "$INSTALL_PYTHON" "$HERE/../../{runner}"
"""


import logging
_logger = logging.getLogger(__name__)
def git_dir() -> Path:
    """取 .git 绝对路径；git 不可用时退化为 <repo>/.git。"""
    for exe in ("git", r"C:\Program Files\Git\cmd\git.exe"):
        try:
            out = subprocess.run(
                [exe, "rev-parse", "--absolute-git-dir"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            if out.returncode == 0 and out.stdout.strip():
                return Path(out.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            continue
    return PROJECT_ROOT / ".git"


def _existing_python(hook: Path) -> str | None:
    """从既有 hook 提取 INSTALL_PYTHON，保证沿用同一个解释器。"""
    if not hook.exists():
        return None
    text = hook.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"INSTALL_PYTHON=(?:'|\")(.+?)(?:'|\")", text)
    return match.group(1) if match else None


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 pre-commit hook（run --files 形态，幂等）")
    parser.add_argument("--check", action="store_true", help="只检查形态，不写入")
    args = parser.parse_args()

    if not (PROJECT_ROOT / LOCAL_CONFIG).exists():
        print(f"[FAIL] 缺少 {LOCAL_CONFIG}（提交阶段配置），拒绝生成")
        return 1
    if not (PROJECT_ROOT / RUNNER_REL).exists():
        print(f"[FAIL] 缺少 {RUNNER_REL}，拒绝生成")
        return 1

    hooks_dir = git_dir() / "hooks"
    hook = hooks_dir / "pre-commit"
    python = _existing_python(hook) or sys.executable

    text = hook.read_text(encoding="utf-8", errors="replace") if hook.exists() else ""
    is_new_form = MARKER_RUNNER in text

    if is_new_form:
        print(f"[OK] 已是新形态（run --files，不 stash）：{hook}")
        return 0

    if args.check:
        legacy = MARKER_OLD_FORM in text
        print(
            f"[FAIL] 未改造：hook-impl={legacy} cache={MARKER_HOME in text}：{hook}\n"
            f"       现行形态仍会 stash，需运行 python scripts/install_precommit_hook.py"
        )
        return 1

    hooks_dir.mkdir(parents=True, exist_ok=True)
    content = HOOK_TEMPLATE.format(python=python, runner=RUNNER_REL)
    Path(hook).write_text(content, encoding="utf-8", newline="\n")
    try:
        Path(hook).chmod(0o755)
    except OSError as e:
        _logger.debug("main 操作失败: %s", e)

    print(f"[OK] 已生成：{hook}")
    print(f"     interpreter = {python}")
    print(f"     runner      = {RUNNER_REL}（run --files，不 stash）")
    print(f"     cache       = {git_dir() / 'pc-home'}")
    print(f"     config      = {LOCAL_CONFIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
