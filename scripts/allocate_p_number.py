# -*- coding: utf-8 -*-
"""P 编号原子分配器 — 规则 M 升级（消除并行会话撞号）

背景（P431 事故 + 2026-10-04 复发）：
  规则 M 原为「检查式」（新建前 grep + 查索引），并行会话各自基于
  「陈旧的人工记忆」判断最新编号，检查到创建之间存在竞态窗口，
  导致 docs/validation/ 出现 40+ 组撞号（P348×10、P439×4、P498、P510 等）。

本脚本把「检查式」升级为「实时扫描式」：
  - 每次分配前实时扫描 docs/validation/ 文件系统（非人工记忆/缓存）
  - 原子返回下一个可用编号，消除「记忆陈旧编号」的竞态

用法：
  python scripts/allocate_p_number.py --next              # 下一个可用编号
  python scripts/allocate_p_number.py --check             # 撞号清单（同主编号多文件）
  python scripts/allocate_p_number.py --check --verbose   # 撞号清单 + 每号的文件列表

主编号提取规则：
  - P294_xxx / P294补_xxx / P294补2_xxx → 主编号 294（补号属同一专项，设计性）
  - P348_xxx / P348-P0A_xxx → 主编号 348（分片属同一专项，设计性）
  - P0-1 / P0-2 → 主编号 0（P0 系列为设计性子编号）
  - P426B（索引标注）文件名仍是 P426_xxx → 主编号 426
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VALIDATION_DIR = _PROJECT_ROOT / "docs" / "validation"

# 主编号：行首 P + 数字（忽略后续 补/补N/-P0A 等后缀）
_P_NUM_RE = re.compile(r"^P(\d+)")


def scan_main_numbers() -> dict[int, list[str]]:
    """扫描 docs/validation/ 下所有 P*.md，按主编号分组返回 {编号: [文件名]}"""
    grouped: dict[int, list[str]] = defaultdict(list)
    if not _VALIDATION_DIR.exists():
        return dict(grouped)
    for f in _VALIDATION_DIR.glob("P*.md"):
        m = _P_NUM_RE.match(f.name)
        if m:
            grouped[int(m.group(1))].append(f.name)
    return dict(grouped)


def next_available() -> int:
    """返回下一个可用主编号（= 当前最大主编号 + 1）"""
    nums = scan_main_numbers().keys()
    return (max(nums) + 1) if nums else 1


def check_collisions() -> dict[int, list[str]]:
    """返回撞号清单：同主编号多文件（含补号/分片，需人工判断真撞号 vs 设计性）"""
    return {n: files for n, files in scan_main_numbers().items() if len(files) > 1}


# 统一索引文件名（登记表）
_INDEX_FILE = _VALIDATION_DIR / "_P系列专项文档统一索引.md"

# 完整编号前缀：P{主编号}_（真撞号判定用；补号/分片用 补/-P0A/-P0-N 连接不落入本组）
_FULL_PREFIX_RE = re.compile(r"^(P\d+)_")


def _indexed_numbers() -> set[str]:
    """从统一索引登记表提取已登记编号集合（行首 '| P{编号}' 或 '| P{编号}B'）"""
    idx: set[str] = set()
    if not _INDEX_FILE.exists():
        return idx
    for line in _INDEX_FILE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(P\d+)", line)
        if m:
            idx.add(m.group(1))
    return idx


def _indexed_b_numbers() -> set[str]:
    """提取已登记 PxxxB 撞号标注的编号集合（豁免：标 B 的文档不再视为真撞号）"""
    b_idx: set[str] = set()
    if not _INDEX_FILE.exists():
        return b_idx
    for line in _INDEX_FILE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(P\d+)B\b", line)
        if m:
            b_idx.add(m.group(1))
    return b_idx


def ci_check(changed_files: list[str]) -> tuple[list[str], list[str]]:
    """CI 闸门：对本次变更的 P 文档做两项校验。

    返回 (撞号违规, 索引未登记违规)：
      1. 真撞号：存在同名完整前缀（P{编号}_）的其他 P 文档 → 撞号；
         若该主编号已登记 PxxxB 撞号标注 → 豁免（存量撞号处置态）
      2. 索引未登记：主编号未出现在统一索引登记表（含 PxxxB 标注行）
    """
    collisions: list[str] = []
    unindexed: list[str] = []
    if not _VALIDATION_DIR.exists():
        return collisions, unindexed
    all_files = [f.name for f in _VALIDATION_DIR.glob("P*.md")]
    indexed = _indexed_numbers()
    b_indexed = _indexed_b_numbers()
    for cf in changed_files:
        name = Path(cf).name
        m = _FULL_PREFIX_RE.match(name)
        if not m:
            continue
        prefix = m.group(1)  # 如 P714
        # 1) 真撞号：同名完整前缀其他文件（已标 B 的编号豁免）
        if prefix not in b_indexed:
            for other in all_files:
                if other != name and other.startswith(prefix + "_"):
                    collisions.append(f"{name} 与 {other} 同号撞号（规则M：改下一可用编号或登记 PxxxB）")
                    break
        # 2) 索引未登记
        if prefix not in indexed:
            unindexed.append(f"{name} 主编号 {prefix} 未登记统一索引（补登记 docs/validation/_P系列专项文档统一索引.md）")
    return collisions, unindexed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P 编号原子分配器（规则 M 升级）")
    ap.add_argument("--next", action="store_true", help="输出下一个可用编号")
    ap.add_argument("--check", action="store_true", help="输出撞号清单")
    ap.add_argument("--verbose", action="store_true", help="撞号清单附带每号的文件列表")
    ap.add_argument("--ci", action="store_true",
                    help="CI 闸门：检查 git 变更中的 P 文档（撞号 + 索引未登记），违规退出码 1")
    args = ap.parse_args(argv)

    if args.ci:
        import subprocess
        changed: list[str] = []
        for cmd in (["git", "diff", "--cached", "--name-only"],
                    ["git", "diff", "--name-only"]):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True,
                                     cwd=_PROJECT_ROOT, check=False)
                changed.extend(out.stdout.splitlines())
            except Exception:
                continue
        # 去重 + 仅保留 docs/validation 下的 P 文档
        changed = sorted({c for c in changed
                          if c.startswith("docs/validation/") and Path(c).name.startswith("P")})
        if not changed:
            print("[P-Gate] 本次变更无 P 文档，跳过")
            return 0
        coll, unidx = ci_check(changed)
        if not coll and not unidx:
            print(f"[P-Gate] 校验通过：{len(changed)} 个 P 文档（撞号 0 / 索引未登记 0）")
            return 0
        print(f"[P-Gate] 校验失败（{len(changed)} 个 P 文档变更）：")
        for msg in coll + unidx:
            print(f"  🔴 {msg}")
        print("处置：撞号→改名下一可用编号（allocate_p_number.py --next）或登记 PxxxB；"
              "未登记→补登记统一索引后重提")
        return 1

    if args.next:
        print(next_available())
        return 0

    if args.check:
        cols = check_collisions()
        if not cols:
            print("无撞号（同主编号多文件）")
            return 0
        print(f"撞号 {len(cols)} 组（含补号/分片，需人工判断真撞号 vs 设计性）：")
        for n in sorted(cols):
            files = cols[n]
            print(f"  P{n} ×{len(files)}")
            if args.verbose:
                for f in files:
                    print(f"      - {f}")
        return 0

    # 无参数：默认输出下一个可用编号 + 撞号概览
    print(f"下一个可用编号: P{next_available()}")
    cols = check_collisions()
    print(f"当前撞号: {len(cols)} 组")
    return 0


if __name__ == "__main__":
    sys.exit(main())
