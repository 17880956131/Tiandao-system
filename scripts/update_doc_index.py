# -*- coding: utf-8 -*-
"""
update_doc_index.py — 文档索引自动更新工具（幂等，多维版）

功能：
  1. P编号补全索引：扫描 docs/ 下 P 文档，与主索引对比，全量重生成补全索引
  2. 文档总索引（新增）：扫描全部 docs 目录（含非P文档），读取
     状态/侧别/类型 三个元数据字段，生成按状态、侧别、类型分组的多维索引

触发方式：
  - 手动：python scripts/update_doc_index.py
  - AI 操作规范：创建 P 文档并确认后，运行本脚本自动登记

元数据约定（文档头部 3 行，未写则按目录推断）：
  > **状态**：进行中 | 已完成 | 已归档
  > **侧别**：模型侧 | 系统侧 | 混合侧
  > **类型**：功能设计 | 问题发现 | 验证记录 | 任务记录 | 方案规划

P145 合规：只读 docs/ 并重写两个索引文件，不触碰核心代码。
"""
from __future__ import annotations

import glob
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_ROOT = os.path.join(PROJECT_ROOT, "docs")
MAIN_INDEX = os.path.join(PROJECT_ROOT, "docs", "design", "全文档联动索引.md")
P_INDEX = os.path.join(PROJECT_ROOT, "docs", "design", "P编号补全索引.md")
ALL_INDEX = os.path.join(PROJECT_ROOT, "docs", "design", "文档总索引.md")

P_RE = re.compile(r"P(\d+)_")
TITLE_RE = re.compile(r"^\s*#\s+(.+?)\s*$")

# 元数据字段读取（文档头部 20 行内，兼容 `> **状态**：xxx` 与 `> 状态：xxx`）
META_PATTERNS = {
    "status": re.compile(r"状态(?:\*\*)?[：:]\s*(进行中|已完成|已归档|设计中|未完成)"),
    "side": re.compile(r"侧别(?:\*\*)?[：:]\s*(模型侧|系统侧|混合侧)"),
    "type": re.compile(r"类型(?:\*\*)?[：:]\s*(功能设计|问题发现|验证记录|任务记录|方案规划|设计|验证|记录)"),
}

# 目录推断默认值（无元数据时）
DIR_DEFAULT = {
    "validation": {"status": "", "side": "", "type": "验证记录"},
    "design": {"status": "", "side": "", "type": "功能设计"},
    "completed": {"status": "已完成", "side": "", "type": ""},
    "archive": {"status": "已归档", "side": "", "type": ""},
    "deprecated": {"status": "已归档", "side": "", "type": ""},
    "invalid": {"status": "已归档", "side": "", "type": ""},
    "problems": {"status": "", "side": "", "type": "问题发现"},
    "reports": {"status": "", "side": "", "type": "任务记录"},
    "tasks": {"status": "", "side": "", "type": "任务记录"},
    "research": {"status": "", "side": "", "type": "方案规划"},
    "rules": {"status": "", "side": "", "type": "规则"},
    "optimization": {"status": "", "side": "", "type": "方案规划"},
    "audit": {"status": "", "side": "", "type": "验证记录"},
}


import logging
_logger = logging.getLogger(__name__)
def read_meta(filepath: str) -> dict[str, str]:
    """读取文档头部元数据（状态/侧别/类型）"""
    meta: dict[str, str] = {}
    try:
        with open(filepath, encoding="utf-8") as f:
            head = "\n".join(f.readlines()[:20])
    except Exception:
        return meta
    for key, pat in META_PATTERNS.items():
        m = pat.search(head)
        if m:
            meta[key] = m.group(1)
    return meta


def extract_title(filepath: str) -> str:
    try:
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("#"):
                    return line.lstrip("#").strip()
    except Exception as e:
        _logger.debug("extract_title 操作失败: %s", e)
    return ""


def scan_all_docs() -> list[dict]:
    """扫描 docs/ 下全部子目录的 md 文件"""
    docs: list[dict] = []
    for sub in sorted(os.listdir(DOCS_ROOT)):
        sub_path = os.path.join(DOCS_ROOT, sub)
        if not os.path.isdir(sub_path):
            continue
        for fp in glob.glob(os.path.join(sub_path, "*.md")):
            rel = os.path.relpath(fp, PROJECT_ROOT).replace("\\", "/")
            p = P_RE.search(os.path.basename(fp))
            meta = read_meta(fp)
            dft = DIR_DEFAULT.get(sub, {})
            docs.append({
                "p": int(p.group(1)) if p else None,
                "rel": rel,
                "dir": sub,
                "title": extract_title(fp),
                "status": meta.get("status") or dft.get("status", ""),
                "side": meta.get("side") or dft.get("side", ""),
                "type": meta.get("type") or dft.get("type", ""),
            })
    docs.sort(key=lambda d: (d["p"] if d["p"] is not None else 99999, d["rel"]))
    return docs


def read_registered_from_main_index() -> set[int]:
    registered: set[int] = set()
    try:
        with open(MAIN_INDEX, encoding="utf-8") as f:
            for p in P_RE.findall(f.read()):
                try:
                    registered.add(int(p))
                except ValueError as e:
                    _logger.debug("read_registered_from_main_index 操作失败: %s", e)
    except FileNotFoundError:
        print(f"[警告] 主索引不存在: {MAIN_INDEX}")
    return registered


def render_p_index(all_docs: list[dict], registered: set[int]) -> str:
    """生成 P编号补全索引（主索引未登记的 P 文档）"""
    missing = sorted((d for d in all_docs if d["p"] is not None and d["p"] not in registered),
                     key=lambda d: d["p"])
    lines = [
        "# P编号补全索引（未登记文档全量清单）",
        "",
        f"> 本文件由 `scripts/update_doc_index.py` 自动生成（{datetime.now().strftime('%Y-%m-%d')}）。",
        f"> 实际 P 文档总数：{sum(1 for d in all_docs if d['p'] is not None)}，主索引已登记：{len(registered)}，本索引补登：{len(missing)}。",
        "> 新增 P 文档后运行 `python scripts/update_doc_index.py` 自动登记，无需手动编辑。",
        "",
        "---",
        "",
    ]
    if not missing:
        lines.append("**当前无未登记文档，索引已全覆盖。**")
        return "\n".join(lines)

    by_dir: dict[str, list[dict]] = defaultdict(list)
    for d in missing:
        by_dir[d["dir"]].append(d)
    for sub in sorted(by_dir.keys()):
        lines.append(f"## docs/{sub}")
        lines.append("")
        lines.append("| P编号 | 文档 | 标题 |")
        lines.append("|---|---|---|")
        for d in by_dir[sub]:
            lines.append(f"| P{d['p']} | {d['rel']} | {d['title'][:60]} |")
        lines.append("")
    return "\n".join(lines)


def _fmt(v: str) -> str:
    return v if v else "—"


def render_all_index(all_docs: list[dict]) -> str:
    """生成文档总索引（全部文档 × 状态/侧别/类型 多维分组）"""
    p_docs = [d for d in all_docs if d["p"] is not None]
    np_docs = [d for d in all_docs if d["p"] is None]

    def count(docs, key, value):
        return sum(1 for d in docs if d[key] == value)

    lines = [
        "# 文档总索引（全量多维）",
        "",
        f"> 由 `scripts/update_doc_index.py` 自动生成（{datetime.now().strftime('%Y-%m-%d')}）。",
        f"> 文档总数：{len(all_docs)}（P文档 {len(p_docs)} / 非P {len(np_docs)}）。",
        f"> 状态分布：已完成 {count(all_docs,'status','已完成')} · 进行中 {count(all_docs,'status','进行中')} · 已归档 {count(all_docs,'status','已归档')} · 未标注 {count(all_docs,'status','')}",
        f"> 侧别分布：模型侧 {count(all_docs,'side','模型侧')} · 系统侧 {count(all_docs,'side','系统侧')} · 混合侧 {count(all_docs,'side','混合侧')} · 未标注 {count(all_docs,'side','')}",
        "> 文档头部元数据约定：`> **状态**：进行中|已完成|已归档` / `> **侧别**：模型侧|系统侧|混合侧` / `> **类型**：功能设计|问题发现|验证记录|任务记录|方案规划`",
        "",
        "---",
        "",
        "## 一、按状态分组",
        "",
    ]

    # 按状态分组
    status_order = ["已完成", "进行中", "设计中", "未完成", "已归档", ""]
    for st in status_order:
        group = [d for d in all_docs if d["status"] == st]
        if not group:
            continue
        label = st if st else "未标注状态"
        lines.append(f"### {label}（{len(group)}）")
        lines.append("")
        lines.append("| 编号 | 目录 | 文档 | 标题 | 侧别 | 类型 |")
        lines.append("|---|---|---|---|---|---|")
        for d in group:
            pid = f"P{d['p']}" if d["p"] else "—"
            lines.append(f"| {pid} | {d['dir']} | {d['rel']} | {d['title'][:40]} | {_fmt(d['side'])} | {_fmt(d['type'])} |")
        lines.append("")

    # 按侧别分组
    lines.append("## 二、按侧别分组")
    lines.append("")
    for sd in ["模型侧", "系统侧", "混合侧", ""]:
        group = [d for d in all_docs if d["side"] == sd]
        if not group:
            continue
        label = sd if sd else "未标注侧别"
        lines.append(f"### {label}（{len(group)}）")
        lines.append("")
        lines.append("| 编号 | 目录 | 文档 | 标题 | 状态 | 类型 |")
        lines.append("|---|---|---|---|---|---|")
        for d in group:
            pid = f"P{d['p']}" if d["p"] else "—"
            lines.append(f"| {pid} | {d['dir']} | {d['rel']} | {d['title'][:40]} | {_fmt(d['status'])} | {_fmt(d['type'])} |")
        lines.append("")

    # 按类型分组
    lines.append("## 三、按类型分组")
    lines.append("")
    type_order = ["功能设计", "方案规划", "问题发现", "验证记录", "任务记录", "规则", ""]
    for tp in type_order:
        group = [d for d in all_docs if d["type"] == tp]
        if not group:
            continue
        label = tp if tp else "未标注类型"
        lines.append(f"### {label}（{len(group)}）")
        lines.append("")
        lines.append("| 编号 | 目录 | 文档 | 标题 | 状态 | 侧别 |")
        lines.append("|---|---|---|---|---|---|")
        for d in group:
            pid = f"P{d['p']}" if d["p"] else "—"
            lines.append(f"| {pid} | {d['dir']} | {d['rel']} | {d['title'][:40]} | {_fmt(d['status'])} | {_fmt(d['side'])} |")
        lines.append("")

    # 非P文档目录清单
    lines.append("## 四、非P文档（按目录，不参与P编号体系）")
    lines.append("")
    by_dir: dict[str, list[dict]] = defaultdict(list)
    for d in np_docs:
        by_dir[d["dir"]].append(d)
    for sub in sorted(by_dir.keys()):
        lines.append(f"### docs/{sub}（{len(by_dir[sub])}）")
        lines.append("")
        lines.append("| 文档 | 标题 | 状态 | 侧别 | 类型 |")
        lines.append("|---|---|---|---|---|")
        for d in by_dir[sub]:
            lines.append(f"| {d['rel']} | {d['title'][:40]} | {_fmt(d['status'])} | {_fmt(d['side'])} | {_fmt(d['type'])} |")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    all_docs = scan_all_docs()
    registered = read_registered_from_main_index()

    p_index = render_p_index(all_docs, registered)
    all_index = render_all_index(all_docs)

    with open(P_INDEX, "w", encoding="utf-8") as f:
        f.write(p_index)
    with open(ALL_INDEX, "w", encoding="utf-8") as f:
        f.write(all_index)

    p_count = sum(1 for d in all_docs if d["p"] is not None)
    missing = sum(1 for d in all_docs if d["p"] is not None and d["p"] not in registered)
    print(f"文档总数: {len(all_docs)}（P文档 {p_count} / 非P {len(all_docs)-p_count}）")
    print(f"主索引已登记: {len(registered)} | 补全索引补登: {missing}")
    print(f"已生成: {os.path.relpath(P_INDEX, PROJECT_ROOT)}")
    print(f"已生成: {os.path.relpath(ALL_INDEX, PROJECT_ROOT)}")
    print("完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
