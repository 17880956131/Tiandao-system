# -*- coding: utf-8 -*-
"""
预引转正评审 — Phase 10-规则治理 P0-B（预引设期限，防"预引黑洞"）

规则体系缺陷（2026-08-05 审计）：大量"预引 Phase 11"（训练量/指称训练/
像素级字形/运行时探针/损失图扩展…）只登记不推进，也无转正评审——
"如实差距"从阶段性诚实声明变成永久免责条款。

本工具（静态）：
  - 扫描 docs/design/*.md 提取含预引标记的条目（正则）
  - 与文档状态对照：文档已完成（状态含 ✅）但仍含未转正预引 → "预引黑洞"
  - 报告 data/training_cache/prereg_review_report.json

用法：python src/common/L4_0_engines/cognitive/prereg_review.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List

import yaml
import logging
_logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs",
                                    "prereg_review.yaml")

# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("prereg_review", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _logger.debug("prereg_review 执行失败: %s", e)

# 预引条目：含预引标记的一句话（以。；；\n 或 ｜ 截断）
_ENTRY_RE = re.compile(r"[^。；;\n|]*预引[^。；;\n|]*")


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("prereg_review", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        print(f"配置加载失败（用缺省）: {e}")
    return {}


class PreregReview:
    """预引转正评审（静态工具）— 黑洞清单输出"""

    def __init__(self, project_root: str = PROJECT_ROOT) -> None:
        self.root = project_root
        cfg = _load_config()
        self.markers = cfg.get("prereg_markers", ["预引", "属 Phase"])
        self.dirs = cfg.get("scan_dirs", ["docs/design"])

    def scan(self) -> Dict[str, Any]:
        entries: List[Dict[str, Any]] = []
        blackhole: List[Dict[str, Any]] = []
        for d in self.dirs:
            base = os.path.join(self.root, d)
            if not os.path.isdir(base):
                continue
            for fn in sorted(os.listdir(base)):
                if not fn.endswith(".md"):
                    continue
                fp = os.path.join(base, fn)
                try:
                    with open(fp, "r", encoding="utf-8",
                              errors="ignore") as f:
                        content = f.read()
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("scan 执行失败: %s", e)
                    continue
                # 文档状态（头部 > **状态**：...）
                status_m = re.search(r"\*\*状态\*\*[:：]\s*([^\n]+)", content)
                status = status_m.group(1).strip() if status_m else "（未标注）"
                done = "✅" in status
                # 提取预引条目
                for m in _ENTRY_RE.findall(content):
                    text = m.strip()
                    if not text or len(text) < 6:
                        continue
                    entries.append({
                        "doc": fn, "status": status, "done": done,
                        "entry": text[:200]})
                    if done:
                        blackhole.append({
                            "doc": fn, "entry": text[:200]})
        return {
            "ok": True,
            "total_prereg_entries": len(entries),
            "blackhole_count": len(blackhole),
            "blackhole": blackhole,
            "entries": entries,
        }


def main() -> int:
    r = PreregReview().scan()
    print("=== 预引转正评审（P0-B）===")
    print(f"预引条目总数: {r['total_prereg_entries']} "
          f"黑洞（已完成文档中的未转正预引）: {r['blackhole_count']}")
    if r["blackhole"]:
        print("\n⚠ 预引黑洞清单（已完成文档仍含预引——需转正或显式关闭）:")
        for b in r["blackhole"][:20]:
            print(f"  [{b['doc']}] {b['entry']}")
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "cache"),
                exist_ok=True)
    path = os.path.join(PROJECT_ROOT, "data", "cache",
                        "prereg_review_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已落盘: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
