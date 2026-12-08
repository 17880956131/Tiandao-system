# -*- coding: utf-8 -*-
"""
配置-代码双向校验 — Phase 10-规则修复 P0-C（修复缺失规则 R-缺2）

断点产生机制审计（2026-08-05）：
  配置声明驱动下，"声明"与"实现"靠人工同步——B1/B3 契约死（声明 20+
  invoke 阶段 vs 管道白名单 11 阶段）、B16 覆盖失真（声明 39 vs 优化器收 4）、
  B4 双配置冲突。声明↔实现失配无自动校验。

本工具（静态，脚本可跑、CI 可挂）：
  校验① invoke 阶段 ∈ 11 阶段白名单（失配输出清单，含已登记项如实标注）
  校验② brain_trainable 训练覆盖口径对账（main_train_coverage 如实标注存在）
  校验③ 注册组件生产消费点（静态引用扫描，游离组件进入告警面）

用法：python src/common/L4_0_engines/cognitive/config_contract_check.py
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import yaml
import logging
_logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

# 11 阶段白名单（cognitive_matrix_assembly 装配管道 serial_stages）
STAGE_WHITELIST = {
    "sensory_input", "amygdala", "encoding", "fusion", "matrix_core",
    "association", "decision", "cerebellum", "output", "feedback", "sleep",
}

# 已登记的非白名单阶段（B3 契约登记 + 2026-08-05 规则修复补齐：保留契约但标注
# "非 11 阶段白名单"，多为 trainable:false 系统组件——如实输出但不算新增失配）
REGISTERED_OFF_WHITELIST = {
    "validation", "execution", "motor_planning", "motor_execution",
    "motor_refinement", "reinforcement", "threat", "metacognition",
    "optimization", "loss_compute", "sensory_encoding",
    # [P0-C 规则修复登记] 实际存在的契约阶段（与 B3 同性质）：
    # 杏仁核威胁检测/响应、记忆编码/检索/巩固、元认知监控/演化、强化评估/实施
    "threat_detection", "threat_response",
    "memory_retrieval", "memory_encoding", "consolidation",
    "memory_consolidation",
    "metacognition_monitoring", "metacognition_evolution",
    "reinforcement_evaluation", "reinforcement_enforcement",
}


class ConfigContractCheck:
    """配置-代码双向校验（静态工具）"""

    def __init__(self, project_root: Optional[str] = None) -> None:
        self.root = project_root or PROJECT_ROOT
        self.results: List[Dict[str, Any]] = []

    def _config_path(self, config_name: str, fallback_rel: str) -> str:
        """P327: 优先走配置路由；路由不可用时降级为原相对路径（L8 不崩）"""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(config_name, required=False)
            if routed:
                return routed
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("_config_path 执行失败: %s", e)
        return os.path.join(self.root, *fallback_rel.split("/"))

    # ── 校验① invoke 阶段白名单 ──

    def check_invoke_stages(self) -> Dict[str, Any]:
        path = self._config_path("cognitive_matrix_assembly",
                                 "configs/model/cognitive/cognitive_matrix_assembly.yaml")
        mismatches: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            return {"check": "invoke_stage_whitelist", "ok": False,
                    "error": str(e)[:80], "mismatches": []}

        def walk(node: Any, ctx: str) -> None:
            if isinstance(node, dict):
                if "invoke" in node:
                    inv = node["invoke"]
                    if isinstance(inv, dict) and "stage" in inv:
                        stage = str(inv["stage"])
                        if stage and stage not in STAGE_WHITELIST:
                            mismatches.append({
                                "component": ctx, "stage": stage,
                                "registered": stage in REGISTERED_OFF_WHITELIST,
                            })
                for k, v in node.items():
                    if k != "invoke":
                        walk(v, f"{ctx}.{k}" if ctx else str(k))
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    walk(v, f"{ctx}[{i}]")

        walk(data, "")
        new_faults = [m for m in mismatches if not m["registered"]]
        return {
            "check": "invoke_stage_whitelist",
            "ok": len(new_faults) == 0,
            "stage_whitelist_count": len(STAGE_WHITELIST),
            "mismatches": mismatches,
            "new_faults": new_faults,
            "registered_off": len(mismatches) - len(new_faults),
        }

    # ── 校验② 训练覆盖口径对账 ──

    def check_train_coverage(self) -> Dict[str, Any]:
        path = self._config_path("brain_trainable_components",
                                 "configs/services/training/brain_trainable_components.yaml")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            return {"check": "train_coverage", "ok": False,
                    "error": str(e)[:80]}
        stats = data.get("stats", {}) or {}
        cov = stats.get("main_train_coverage") or {}
        declared = int(stats.get("trainable", 0) or 0)
        covered = cov.get("covered") or []
        ok = bool(covered) and bool(cov.get("note")) and declared > 0
        return {
            "check": "train_coverage",
            "ok": ok,
            "declared_trainable": declared,
            "main_train_covered": list(covered),
            "covered_params_m": cov.get("covered_params_m"),
            "note_present": bool(cov.get("note")),
            "honest_gap": declared - len(covered),
        }

    # ── 校验③ 注册组件生产消费点（静态引用扫描） ──

    def check_production_refs(self) -> Dict[str, Any]:
        cfg_path = self._config_path("consumption_audit",
                                     "configs/model/cognitive/consumption_audit.yaml")
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            return {"check": "production_refs", "ok": False,
                    "error": str(e)[:80], "items": []}
        comps = ((data.get("consumption_audit") or {})
                 .get("components", []) or [])
        items = []
        for item in comps:
            cid = str(item.get("id", ""))
            if not cid:
                continue
            # 生产引用 = src/ 下（排除模块自身文件）出现该 id 的文件数
            ref_files, self_file = self._scan_refs(cid)
            refs = len(ref_files) - (1 if self_file else 0)
            items.append({
                "component": cid,
                "production_refs": max(refs, 0),
                "ref_files": sorted(f for f in ref_files
                                    if f != self_file)[:5],
                "in_service": max(refs, 0) > 0,
            })
        ok = all(it["in_service"] for it in items)
        return {"check": "production_refs", "ok": ok,
                "items": items, "idle": [i["component"] for i in items
                                         if not i["in_service"]]}

    def _scan_refs(self, component_id: str) -> Tuple[List[str], Optional[str]]:
        """扫描 src/ 下引用 component_id 的 .py 文件（含自身定义文件识别）"""
        src = os.path.join(self.root, "src")
        refs: List[str] = []
        self_file: Optional[str] = None
        needle = component_id.replace("-", "_")
        for dirpath, _, files in os.walk(src):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    with open(fp, "r", encoding="utf-8",
                              errors="ignore") as f:
                        content = f.read()
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("_scan_refs 执行失败: %s", e)
                    continue
                if needle in content:
                    refs.append(fp)
                    if (fn == f"{needle}.py"
                            or f"/{needle}/" in fp.replace("\\", "/")):
                        self_file = fp
        return refs, self_file

    # ── 总入口 ──

    def run(self) -> Dict[str, Any]:
        c1 = self.check_invoke_stages()
        c2 = self.check_train_coverage()
        c3 = self.check_production_refs()
        self.results = [c1, c2, c3]
        ok = all(r.get("ok") for r in self.results)
        return {"ok": ok, "checks": self.results}


def main() -> int:
    ck = ConfigContractCheck()
    report = ck.run()
    print("=== 配置-代码双向校验（P0-C）===")
    for r in report["checks"]:
        mark = "✅" if r.get("ok") else "❌"
        print(f"\n{mark} {r['check']}: ok={r.get('ok')}")
        for k, v in r.items():
            if k in ("check", "ok", "mismatches"):
                continue
            if isinstance(v, list) and v:
                print(f"   {k}: {v}")
        if r.get("mismatches"):
            print("   失配清单（含已登记项）:")
            for m in r["mismatches"]:
                tag = "已登记" if m.get("registered") else "新失配!"
                print(f"     [{tag}] {m['component']} → stage={m['stage']}")
    print(f"\n总判定: {'✅ 全部通过' if report['ok'] else '❌ 存在失配'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
