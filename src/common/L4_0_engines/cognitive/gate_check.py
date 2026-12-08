# -*- coding: utf-8 -*-
"""
立项闸门 — Phase 10-规则治理 P0-C（横向输入过主线评审）

规则体系缺陷（2026-08-05 审计）：大量横向专项由外部输入驱动（视频/文章
启发），绕过"先地基后核心"；缺"是否核心主线"的立项评审机制。

本工具（静态）：
  - 扫描 docs/design/*.md 检查是否含"立项声明"四要素：
      输入来源 / 主线相关度 / 横向纵向 / 转正路径
  - 缺失清单输出（历史文档不强制回溯，规则对新文档生效）
  - 报告 data/training_cache/gate_check_report.json

用法：python src/common/L4_0_engines/cognitive/gate_check.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List
import logging
_logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ["输入来源", "主线相关度", "横向", "纵向", "转正路径"]


class GateCheck:
    """立项闸门（静态工具）— 专项文档立项声明完整性检查"""

    def __init__(self, project_root: str) -> None:
        self.root = project_root

    def scan(self) -> Dict[str, Any]:
        base = os.path.join(self.root, "docs", "design")
        results: List[Dict[str, Any]] = []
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
            has_decl = "立项声明" in content
            missing = [f for f in REQUIRED_FIELDS if f not in content]
            results.append({
                "doc": fn,
                "has_declaration": has_decl,
                "missing_fields": missing,
                "pass_gate": has_decl and len(missing) == 0,
            })
        missing_docs = [r for r in results if not r["pass_gate"]]
        return {
            "ok": len(missing_docs) == 0,
            "total_docs": len(results),
            "passed": len(results) - len(missing_docs),
            "missing": missing_docs,
        }


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))
    r = GateCheck(root).scan()
    print("=== 立项闸门检查（P0-C）===")
    print(f"专项文档总数: {r['total_docs']} 通过闸门: {r['passed']} "
          f"缺失: {len(r['missing'])}")
    for m in r["missing"]:
        tag = "无立项声明" if not m["has_declaration"] else "缺字段"
        print(f"  ⚠ [{tag}] {m['doc']} 缺: {m['missing_fields']}")
    os.makedirs(os.path.join(root, "data", "cache"), exist_ok=True)
    path = os.path.join(root, "data", "cache",
                        "gate_check_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已落盘: {path}")
    print("（历史文档不强制回溯；新专项文档必须含立项声明四要素）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
