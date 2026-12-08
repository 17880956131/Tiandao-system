# -*- coding: utf-8 -*-
"""
scripts/check_layer_gate.py —— 分层装配闸门：重复装配静态硬拦（配置驱动）

【职责】
  扫描 launch_gate.yaml → gate.layer_gate.assembly_roots 下的装配配置，
  对同名组件（name）出现多份带 class_path 的实例化声明做一致性裁决：
    class_path_mismatch (error)   各声明 class_path 不同 → first-wins 会静默选定不同实现
    class_name_mismatch (warning) class_path 同但 class_name 不同
    exact_duplicate   (warning)  完全一致的冗余声明（运行时 first-wins 兜底，不产生双实例）
  block_on_error=true 且存在 error → verdict=fail，退出码 1。

【硬约束】
  只读 launch_gate.yaml 与 assembly 配置；只写 data/audit/layer_gate_report.csv。
  不修改任何配置/代码、零删文件、不实例化组件。
"""
import os, sys, glob, csv, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import yaml

GATE_CFG = "configs/common/runtime/launch_gate.yaml"
OUT_CSV = "data/audit/layer_gate_report.csv"


def load_layer_gate():
    d = yaml.safe_load(open(GATE_CFG, encoding="utf-8"))
    lg = (d or {}).get("gate", {}).get("layer_gate")
    if not lg or not lg.get("enabled", True):
        return None
    return lg


def collect_blocks(roots):
    """返回 name -> [(file, class_name, class_path)]，递归抓取组件块。"""
    files = []
    for r in roots:
        if os.path.isdir(r):
            files.extend(sorted(glob.glob(os.path.join(r, "*.yaml"))))
        elif os.path.exists(r):
            files.append(r)
    found = collections.defaultdict(list)

    def walk(node, rel):
        if isinstance(node, dict):
            if "name" in node and "class_path" in node:
                found[str(node["name"])].append(
                    (rel, node.get("class_name"), node.get("class_path")))
            for v in node.values():
                walk(v, rel)
        elif isinstance(node, list):
            for v in node:
                walk(v, rel)

    for f in files:
        try:
            data = yaml.safe_load(open(f, encoding="utf-8"))
        except Exception as exc:
            print(f"[layer-gate] 跳过无法解析的 {f}: {exc}")
            continue
        walk(data, os.path.relpath(f, ROOT).replace("\\", "/"))
    return found


def main():
    lg = load_layer_gate()
    if lg is None:
        print("[layer-gate] 未启用或无配置，跳过")
        return 0

    sev = lg.get("severity", {})
    blocks = collect_blocks(lg.get("assembly_roots", []))
    issues = []
    for name in sorted(blocks):
        decls = blocks[name]
        if len(decls) < 2:
            continue
        paths = {d[2] for d in decls}
        names = {d[1] for d in decls}
        if len(paths) > 1:
            kind, level = "class_path_mismatch", sev.get("class_path_mismatch", "error")
        elif len(names) > 1:
            kind, level = "class_name_mismatch", sev.get("class_name_mismatch", "warning")
        else:
            kind, level = "exact_duplicate", sev.get("exact_duplicate", "warning")
        issues.append({"name": name, "kind": kind, "level": level, "decls": decls})

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "kind", "level", "declarations"])
        for it in issues:
            decl = " | ".join(f"{fn}=>{cn}@{cp}" for fn, cn, cp in it["decls"])
            w.writerow([it["name"], it["kind"], it["level"], decl])

    n_err = sum(1 for i in issues if i["level"] == "error")
    n_warn = sum(1 for i in issues if i["level"] == "warning")
    for it in issues:
        print(f"  [{it['level'].upper():7s}] {it['name']:28s} {it['kind']}")
        for fn, cn, cp in it["decls"]:
            print(f"        {fn}: {cn} @ {cp}")

    verdict = "fail" if n_err and lg.get("block_on_error", True) else "pass"
    print(f"[layer-gate] verdict={verdict} error={n_err} warning={n_warn} "
          f"duplicate_names={len(issues)} report={OUT_CSV}")
    return 1 if verdict == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
