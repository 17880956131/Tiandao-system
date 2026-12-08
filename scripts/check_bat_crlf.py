#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""[2026-11-12] 提交前校验：本项目自有 .bat/.cmd 在磁盘上必须是 CRLF 换行。

背景（实测）：scripts/start_tiandao_service.bat 曾以纯 LF 落盘（CR=0 / LF=31）。
Windows CMD 按 LF 解析行边界时会把每行的 rem 前缀吞到上一行，剩下的中文碎片
被当成命令执行，产生一屏 `'N_JOB_CLOSE）。' is not recognized` / `'删除' is not recognized`。

该缺陷在 git 侧完全不可见：core.autocrlf=true 把 LF 与 CRLF 归一化后视为等价，
git status 干净、git diff 为空，只有计划任务真跑时才暴露。

检查范围：全部 git 跟踪的 .bat/.cmd 的磁盘状态（排除 .gitattributes 中标为 -text
的路径，如 services/third_party/ 与 client/mobile/build/ 下的第三方快照与构建产物）。
不做「只查本次暂存文件」的收窄——实测那样会漏：暂存时 clean 过滤器把 CRLF 还原成
LF，blob 与 HEAD 完全相同，git diff --cached 为空，而磁盘已被某个工具写成 LF。

判定：磁盘内容中只要存在不带 CR 的 LF，即判为 LF 换行，阻断提交。
退出码：0 通过；1 有违规文件。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# [P606] git 不在 PATH 时（设备重连后实测 PATH 丢失 git）回退常见安装位置。
# 否则 subprocess 抛 FileNotFoundError，本 hook 直接崩溃、所有提交被阻断。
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


def git(*args: str) -> str:
    proc = subprocess.run(
        [_git_exe(), "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.stdout


def tracked_bat_cmd() -> list[str]:
    out = git("ls-files", "-z", "--", "*.bat", "*.cmd")
    return [p for p in out.split("\0") if p]


def text_attr_of(paths: list[str]) -> dict[str, str]:
    """一次 git check-attr 批量取 text 属性，返回 {path: set|unset|...}。"""
    if not paths:
        return {}
    out = git("check-attr", "text", "--", *paths)
    result: dict[str, str] = {}
    for line in out.splitlines():
        marker = ": text: "
        pos = line.rfind(marker)
        if pos == -1:
            continue
        result[line[:pos]] = line[pos + len(marker):]
    return result


def has_bare_lf(data: bytes) -> bool:
    """存在任何不带 CR 的 LF 即返回 True。"""
    idx = data.find(b"\n")
    while idx != -1:
        if idx == 0 or data[idx - 1] != 0x0D:
            return True
        idx = data.find(b"\n", idx + 1)
    return False


def main() -> int:
    files = tracked_bat_cmd()
    attrs = text_attr_of(files)

    bad: list[str] = []
    for rel in files:
        if attrs.get(rel) == "unset":
            continue
        fp = ROOT / rel
        if not fp.exists():
            continue
        if has_bare_lf(fp.read_bytes()):
            bad.append(rel)

    if not bad:
        return 0

    print(
        "[bat-crlf] 以下 .bat/.cmd 在磁盘上是 LF 换行，CMD 会吞掉 rem 前缀并误执行注释：",
        file=sys.stderr,
    )
    for rel in bad:
        print(f"  - {rel}", file=sys.stderr)
    print("", file=sys.stderr)
    print("修复（先转 CRLF 再重新提交）：", file=sys.stderr)
    for rel in bad:
        print(
            "  python -c \"from pathlib import Path; "
            f"p=Path(r'{rel}'); "
            "p.write_bytes(p.read_text(encoding='utf-8').replace('\\r\\n','\\n')"
            ".replace('\\n','\\r\\n').encode('utf-8'))\"",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
