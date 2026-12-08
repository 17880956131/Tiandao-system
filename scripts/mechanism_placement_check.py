# -*- coding: utf-8 -*-
"""机制归位矩阵权威消费工具: 读取三层 mechanism_placement.yaml (config_router),
校验 schema, 现算六层/三态统计, 输出待对接队列。

运行: PYTHONPATH=src python scripts/mechanism_placement_check.py
作用: 让"机制→区域→活性层→消费方"结论以配置为权威真源, 由本工具消费生效;
     新增机制 = 在对应层 yaml 的 mechanisms 加一条, 不动代码(P363)。
"""
import os, sys, collections

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from common.L3_0_base.config.config_router import load_yaml_config

ROUTES = {
    "configs/systems": "mechanism_placement_systems",
    "configs/services": "mechanism_placement_services",
    "configs/model": "mechanism_placement_model",
}
REQUIRED = ["id", "domain", "region", "activity_layer", "consumer_evidence",
            "breakpoint", "action", "status", "post_state", "evidence"]

def main():
    layer_cnt, state_cnt, status_ok, schema_issues = collections.Counter(), collections.Counter(), 0, []
    pending = []
    for layer, route in ROUTES.items():
        try:
            cfg = load_yaml_config(route)
        except Exception as e:
            print("[FAIL] %s 加载失败: %r" % (route, e))
            continue
        mechs = cfg.get("mechanisms", []) if isinstance(cfg, dict) else []
        layer_cnt[layer] = len(mechs)
        for m in mechs:
            missing = [k for k in REQUIRED if k not in m]
            if missing:
                schema_issues.append("%s/%s 缺字段 %s" % (layer, m.get("id"), missing))
            st = m.get("status", "other")
            state_cnt[st] += 1
            if st == "pending":
                pending.append((layer, m.get("id"), m.get("domain"), m.get("breakpoint")))
    print("=== 机制归位矩阵 (配置权威真源) ===")
    for layer, n in sorted(layer_cnt.items(), key=lambda x: -x[1]):
        print("  %-20s %d 机制" % (layer, n))
    print("--- 对接三态 ---")
    for st, n in sorted(state_cnt.items(), key=lambda x: -x[1]):
        print("  %-14s %d" % (st, n))
    if schema_issues:
        print("--- schema 问题 ---")
        for s in schema_issues[:20]:
            print("  " + s)
    print("--- 待对接队列 (TOP 20) ---")
    for layer, mid, dom, bp in pending[:20]:
        print("  [%s] %s | %s | %s" % (layer, mid, dom, (bp or "")[:60]))
    print("PASS" if not schema_issues else "SCHEMA_ISSUES=%d" % len(schema_issues))

if __name__ == "__main__":
    main()
