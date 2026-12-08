# -*- coding: utf-8 -*-
"""
规则熵减审计 — Phase 10-规则治理 P0-A（恢复"能者上庸者下"）

规则体系缺陷（2026-08-05 审计）：规则只增不减（44+ 硬约束/13+ 操作规则/
60+ 方法论/9+ 接线规则），无淘汰/合并机制，违背用户"能者上庸者下"原则。

本工具（静态，脚本可跑/CI 可挂）：
  - 读取 configs/common/registries/rules_registry.yaml（治理对象登记：status/ref_key）
  - 对每条规则在 src/ + docs/ + memory 统计 ref_key 引用次数
  - 输出治理建议：
      active  = 有引用（在用）
      dormant = 零引用（建议休眠——保留原文供历史参考）
      merged  = 已并入他条（registry 登记）
  - 报告 data/training_cache/rules_governance_report.json

用法：python src/common/L4_0_engines/cognitive/rules_refiner.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import yaml
import logging
_logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_MEMORY_DIR = None  # 记忆目录在 RulesRefiner 构造时按参数注入


def _load_yaml(path: str) -> Dict[str, Any]:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_load_yaml 执行失败: %s", e)
        return {}
    return {}


class RulesRefiner:
    """规则熵减审计（静态工具）— 引用统计 + 治理建议"""

    def __init__(self, project_root: str, memory_dir: str = "") -> None:
        self.root = project_root
        self.memory_dir = memory_dir

    # ── 方法论统计（user_profile 60 条，治理收尾） ──

    def methodology_scan(self, user_profile_path: str = "") -> Dict[str, Any]:
        """读 user_profile.md 方法论段 → 逐条 src/docs 引用统计 → 治理建议

        dormant 判据：src+docs 零引用（方法论文本在记忆自身必然出现，
        故排除 memory 域，只看工程引用）。
        """
        if not user_profile_path:
            user_profile_path = os.path.join(self.memory_dir,
                                             "user_profile.md") \
                if self.memory_dir else ""
        if not user_profile_path or not os.path.exists(user_profile_path):
            return {"ok": False, "error": "user_profile.md 不存在",
                    "total": 0, "active": 0, "dormant": 0}
        try:
            with open(user_profile_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": str(e)[:80], "total": 0,
                    "active": 0, "dormant": 0}
        # 方法论段提取（"Universal Work Methodology" 段 → 下一个 ## 段之前）
        seg = content
        marker = "Universal Work Methodology"
        if marker in content:
            seg = content.split(marker, 1)[1]
            seg = seg.split("\n## ", 1)[0]
        entries = []
        for line in seg.splitlines():
            line = line.strip()
            if not line.startswith("- "):
                continue
            text = line[2:].strip()
            if len(text) < 6:
                continue
            # 核心短语：取前 16 字符（去前缀编号）
            phrase = text[:16].strip("：:。 ")
            # 工程引用统计（src+docs，排除 memory）
            refs = 0
            for label, base in (("src", os.path.join(self.root, "src")),
                                ("docs", os.path.join(self.root, "docs"))):
                for dirpath, _, files in os.walk(base):
                    for fn in files:
                        if not fn.endswith((".py", ".md", ".yaml", ".yml")):
                            continue
                        try:
                            with open(os.path.join(dirpath, fn), "r",
                                      encoding="utf-8",
                                      errors="ignore") as f:
                                refs += f.read().count(phrase)
                        except Exception as e:  # noqa: BLE001 — L8
                            _logger.warning("methodology_scan 执行失败: %s", e)
                            continue
            entries.append({
                "text": text[:60], "phrase": phrase, "refs": refs,
                "state": "active" if refs > 0 else "dormant"})
        active = [e for e in entries if e["state"] == "active"]
        dormant = [e for e in entries if e["state"] == "dormant"]
        report = {
            "ok": True,
            "total_methods": len(entries),
            "active": len(active),
            "dormant_suggested": len(dormant),
            "dormant_list": [e["phrase"] for e in dormant],
            "entries": entries,
        }
        try:
            os.makedirs(os.path.join(self.root, "data", "cache"),
                        exist_ok=True)
            with open(os.path.join(self.root, "data", "cache",
                                  "methodology_refine_report.json"),
                      "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("methodology_scan 执行失败: %s", e)
        return report

    # ── 引用统计 ──

    def count_refs(self, ref_key: str) -> Dict[str, int]:
        """在 src/docs/memory 统计 ref_key 出现次数"""
        counts = {"src": 0, "docs": 0, "memory": 0}
        for label, base in (("src", os.path.join(self.root, "src")),
                            ("docs", os.path.join(self.root, "docs"))):
            for dirpath, _, files in os.walk(base):
                for fn in files:
                    if not fn.endswith((".py", ".md", ".yaml", ".yml")):
                        continue
                    fp = os.path.join(dirpath, fn)
                    try:
                        with open(fp, "r", encoding="utf-8",
                                  errors="ignore") as f:
                            counts[label] += f.read().count(ref_key)
                    except Exception as e:  # noqa: BLE001 — L8
                        _logger.warning("count_refs 执行失败: %s", e)
                        continue
        if self.memory_dir and os.path.isdir(self.memory_dir):
            for dirpath, _, files in os.walk(self.memory_dir):
                for fn in files:
                    if not fn.endswith(".md"):
                        continue
                    try:
                        with open(os.path.join(dirpath, fn), "r",
                                  encoding="utf-8", errors="ignore") as f:
                            counts["memory"] += f.read().count(ref_key)
                    except Exception as e:  # noqa: BLE001 — L8
                        _logger.warning("count_refs 执行失败: %s", e)
                        continue
        return counts

    # ── 治理分析 ──

    def run(self) -> Dict[str, Any]:
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）
        reg_path = ""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            reg_path = get_config_path("rules_registry", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("run 执行失败: %s", e)
            reg_path = ""
        if not reg_path:
            reg_path = os.path.join(self.root, "configs", "rules_registry.yaml")
        reg = _load_yaml(reg_path)
        reg = reg.get("rules_registry", reg) or {}
        entries: List[Dict[str, Any]] = []
        for cat in ("hard_constraints", "operational"):
            for item in reg.get(cat, []) or []:
                rid = str(item.get("id", ""))
                ref = str(item.get("ref_key", rid))
                counts = self.count_refs(ref)
                total = sum(counts.values())
                status = str(item.get("status", "active"))
                suggestion = status
                if status == "active" and total == 0:
                    suggestion = "dormant（零引用，建议休眠标注）"
                entries.append({
                    "id": rid, "category": cat,
                    "name": str(item.get("name", "")),
                    "status": status, "ref_key": ref,
                    "refs": counts, "total_refs": total,
                    "merged_into": item.get("merged_into", ""),
                    "suggestion": suggestion,
                    "note": str(item.get("note", "")),
                })
        dormant = [e for e in entries if e["suggestion"].startswith("dormant")]
        merged = [e for e in entries if e["status"] == "merged"]
        active = [e for e in entries if e["status"] == "active"
                  and e["total_refs"] > 0]
        report = {
            "ok": True,
            "total_rules": len(entries),
            "active": len(active),
            "merged": len(merged),
            "dormant_suggested": len(dormant),
            "dormant_list": [e["id"] for e in dormant],
            "merged_list": [f"{e['id']}→{e['merged_into']}" for e in merged],
            "entries": entries,
        }
        # 报告落盘（工具自含，run() 即可落盘）
        try:
            os.makedirs(os.path.join(self.root, "data", "cache"),
                        exist_ok=True)
            with open(os.path.join(self.root, "data", "cache",
                                  "rules_governance_report.json"),
                      "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("run 执行失败: %s", e)
        return report


def main() -> int:
    r = RulesRefiner(PROJECT_ROOT)
    rep = r.run()
    print("=== 规则熵减审计（P0-A）===")
    print(f"规则总数: {rep['total_rules']} 在用: {rep['active']} "
          f"已合并: {rep['merged']} 休眠建议: {rep['dormant_suggested']}")
    print(f"已合并: {rep['merged_list']}")
    print(f"休眠建议（零引用）: {rep['dormant_list']}")
    for e in rep["entries"]:
        mark = "✅" if e["status"] != "merged" else "♻️"
        print(f"  {mark} [{e['id']}] {e['name']} "
              f"refs={e['total_refs']}(src{e['refs']['src']}/"
              f"docs{e['refs']['docs']}/mem{e['refs']['memory']}) "
              f"→ {e['suggestion']}")
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "cache"),
                exist_ok=True)
    path = os.path.join(PROJECT_ROOT, "data", "cache",
                        "rules_governance_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已落盘: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
