"""提交阶段闸门运行器：用 `pre-commit run --files` 替代 `hook-impl`，规避 stash 破坏工作区。

为什么必须绕开（2026-11-13 实测，见 docs/validation/P1017 续 §十）：
    pre-commit 的 `hook-impl` 会进入 `staged_files_only` 上下文：
        `.venv/Lib/site-packages/pre_commit/commands/run.py:420`  `if stash:` 无条件进入，
        而 `hook_impl.py:108` 把 `files=()` 写死 → `run.py:344 stash = not args.files` 恒为 True。
    该上下文的行为是：
        1) `git write-tree` + `git diff-index` 判有无未暂存改动；
        2) 有 → 把未暂存改动存成 patch，再 `git checkout -- .` **丢弃工作区全部未暂存改动**；
        3) hook 跑完 `finally` 里 `git apply` 还原。
    第 3 步一旦失败（文件被其他执行线占用 / unlink 失败 / CRLF 冲突），未暂存改动停在"已丢弃"状态。
    本仓多执行线共享同一工作区，实测已发生过一次：约 140 条他线未暂存状态未回到工作区。

为什么 `run --files` 是官方支持且无副作用：
    `run.py:344  stash = not args.all_files and not args.files`
    → 只要 `--files` 非空，`stash=False`，**不进入** `staged_files_only`，不 checkout、不 apply。
    hook 只跑传入的文件列表，工作区其余文件零接触。已实测：10 闸门全 Passed，脏文件数 DELTA=0。

代价（必须知情，不是零成本）：
    `--files` 模式下 pre-commit 读的是**工作区文件内容**，不是 index 内容。
    - 用 `git commit -- <pathspec>` 提交时，提交的正是工作区内容 → 两者一致，无问题。
    - 若先 `git add` 又继续编辑（index ≠ 工作区），闸门检查的是新版而提交的是旧版。
      → 本脚本对该情形打印 [WARN] 但**不阻断**（阻断会把他线的部分暂存场景变成硬失败）。

用法（由 .git/hooks/pre-commit 调用，一般不需要手动执行）：
    python scripts/precommit_staged_runner.py
    python scripts/precommit_staged_runner.py --verbose
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_CONFIG = ".pre-commit-config.local.yaml"

GIT_FALLBACKS = (
    r"C:\Program Files\Git\cmd\git.exe",
    r"C:\Program Files\Git\bin\git.exe",
)


def _resolve_git() -> str | None:
    found = shutil.which("git")
    if found:
        return found
    for candidate in GIT_FALLBACKS:
        if Path(candidate).exists():
            return candidate
    return None


def _git_env() -> dict[str, str]:
    """把 git 所在目录注入 PATH：pre-commit 内部以 `git` 裸名调用，本机 PATH 常常没有。"""
    env = dict(os.environ)
    git = _resolve_git()
    if git:
        git_dir = str(Path(git).parent)
        parts = env.get("PATH", "").split(os.pathsep)
        if git_dir not in parts:
            env["PATH"] = git_dir + os.pathsep + env.get("PATH", "")
    return env


def _git(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    git = _resolve_git()
    if not git:
        raise SystemExit("[FAIL] 找不到 git，无法取暂存文件列表")
    return subprocess.run(
        [git, *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def staged_files(env: dict[str, str]) -> list[str]:
    """暂存区中新增/修改/复制的文件（不含删除 D，删除的文件无内容可检）。"""
    out = _git(
        ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        env,
    )
    if out.returncode != 0:
        print(f"[WARN] 取暂存列表失败：{out.stderr.strip()}")
        return []
    return [p for p in out.stdout.split("\0") if p]


def _warn_partial_staging(paths: list[str], env: dict[str, str], verbose: bool) -> None:
    """index 与工作区不一致的暂存文件：闸门看新版、提交的是旧版。"""
    ws = _git(["diff", "--name-only", "-z"], env)
    if ws.returncode != 0:
        return
    dirty = {p for p in ws.stdout.split("\0") if p}
    overlap = [p for p in paths if p in dirty]
    if not overlap:
        return
    print(
        f"[WARN] {len(overlap)} 个暂存文件在工作区又有未暂存改动，"
        "闸门检查的是工作区版本、提交的是 index 版本："
    )
    for p in overlap[:5]:
        print(f"        {p}")
    if not verbose:
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="提交阶段闸门（run --files，不 stash）")
    parser.add_argument("--verbose", action="store_true", help="打印额外诊断")
    args = parser.parse_args()

    env = _git_env()
    if not _resolve_git():
        print("[FAIL] 找不到 git")
        return 1

    paths = staged_files(env)
    if not paths:
        print("[SKIP] 暂存区无待检文件（-diff-filter=ACMR）")
        return 0

    _warn_partial_staging(paths, env, args.verbose)

    home = PROJECT_ROOT / ".git" / "pc-home"
    env["PRE_COMMIT_HOME"] = os.environ.get("PRE_COMMIT_HOME", str(home))
    env["PYTHONUTF8"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "pre_commit",
        "run",
        f"--config={LOCAL_CONFIG}",
        "--files",
        *paths,
    ]
    if args.verbose:
        print(f"[INFO] 检出 {len(paths)} 个暂存文件，PRE_COMMIT_HOME={env['PRE_COMMIT_HOME']}")

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
