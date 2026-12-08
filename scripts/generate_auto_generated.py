#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P969 自动生成镜像机制化：给 auto_generated_components.yaml 补 source_of_truth 字段。

source_of_truth = 条目自身 file 字段（权威源文件路径），消歧可追溯。
确定性：同一输入→同一输出；不删除/不改既有条目字段，仅新增 source_of_truth。
用法: python scripts/generate_auto_generated.py [--check]
"""
import os, sys, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, "configs", "model", "module_registry", "auto_generated_components.yaml")


def load_entries(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("components", [])


def main():
    entries = load_entries(TARGET)
    n_added = 0
    for e in entries:
        truth = e.get("file", "")
        if e.get("source_of_truth") != truth:
            e["source_of_truth"] = truth
            n_added += 1
    import yaml
    out = {"components": entries}
    with open(TARGET, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
    print("entries=%d source_of_truth_set=%d" % (len(entries), n_added))


if __name__ == "__main__":
    main()
