#!/usr/bin/env python3
"""module_registry.yaml 切片脚本（Phase 10-补丁17）

将单文件 configs/module_registry.yaml（19056 行/1982 模块）切片为
configs/module_registry/ 目录多文件（每片 <=1000 行）。

幂等：重复运行覆盖生成切片目录。
切片键：python_path 前 3 段（不足 3 段取全；wiring.concept.* 归并到 wiring.concept）。
分页：键下模块数 >100 时按 python_path 排序分页（每页 <=100 模块）。
目录：configs/module_registry/<L0>/<NNN>_<键>[_p{n}].yaml
校验：总模块数 / module_id->python_path 映射 / 每片行数 <=1000。

用法: python scripts/shard_module_registry.py
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Set

import yaml

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
SRC = CONFIGS / "module_registry.yaml"
OUT = CONFIGS / "module_registry"
PAGE_SIZE = 100  # 每片最大模块数（≈1000 行，CONFIG.md ≤1000 行规则）


def normalize_key(python_path: str) -> str:
    """归一化切片键：前 3 段；不足 3 段取全；wiring.concept.* 归并。"""
    seg = (python_path or "").split(".")
    if seg[:2] == ["wiring", "concept"]:
        return "wiring.concept"
    if len(seg) >= 3:
        return ".".join(seg[:3])
    if python_path:
        return python_path
    return "misc"


def safe_name(key: str) -> str:
    return key.replace(".", "_").replace("/", "_") or "misc"


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"源文件不存在: {SRC}")
    data = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    mods: List[Dict] = data.get("modules", []) or []
    meta: Dict = data.get("_meta", {}) or {}
    print(f"读取 {SRC.name}: {len(mods)} 模块")

    # 1) 分组（保留组内原始顺序）
    groups: "OrderedDict[str, List[Dict]]" = OrderedDict()
    for m in mods:
        groups.setdefault(normalize_key(m.get("python_path", "")), []).append(m)

    # 2) 分页（>PAGE_SIZE 的键按 python_path 排序分页）
    pages: "OrderedDict[str, List[List[Dict]]]" = OrderedDict()
    for key, entries in groups.items():
        if len(entries) <= PAGE_SIZE:
            pages[key] = [entries]
        else:
            srt = sorted(entries, key=lambda m: (m.get("python_path", "") or ""))
            pages[key] = [srt[i:i + PAGE_SIZE] for i in range(0, len(srt), PAGE_SIZE)]

    # 3) 写切片（清空旧切片保证幂等；按 L0 二级目录组织）
    for old in OUT.rglob("[0-9]*.yaml"):
        old.unlink()
    shard_map: Dict[str, str] = {}
    total = 0
    for i, (key, key_pages) in enumerate(pages.items(), 1):
        l0 = key.split(".")[0] or "misc"
        sub_dir = OUT / l0
        sub_dir.mkdir(parents=True, exist_ok=True)
        for pi, entries in enumerate(key_pages, 1):
            suffix = "" if len(key_pages) == 1 else f"_p{pi}"
            fname = f"{i:03d}_{safe_name(key)}{suffix}.yaml"
            shard_map[key if len(key_pages) == 1 else f"{key}#{pi}"] = f"{l0}/{fname}"
            shard_data = {
                "_meta": {
                    "shard": f"{i:03d}{suffix}",
                    "key": key,
                    "page": pi if len(key_pages) > 1 else None,
                    "total": len(entries),
                    "source": "module_registry.yaml 切片（Phase 10-补丁17, 2026-08-04）",
                },
                "modules": entries,
            }
            (sub_dir / fname).write_text(
                yaml.dump(shard_data, allow_unicode=True, default_flow_style=False,
                          sort_keys=False, width=10000),
                encoding="utf-8",
            )
            total += len(entries)

    # 4) 写 _index.yaml（_ 前缀，递归 glob [0-9]*.yaml 不会加载它）
    index = {
        "_meta": {
            "version": meta.get("version", "2.1"),
            "description": "module_registry 切片索引：递归 glob [0-9]*.yaml 合并加载；本文件 _ 前缀不被加载",
            "total": total,
            "shards": sum(len(v) for v in pages.values()),
            "groups": len(pages),
            "auto_synced_at": meta.get("auto_synced_at"),
            "backfilled_at": meta.get("backfilled_at"),
            # 原单文件 _meta 关键字段（运行时依赖，切片后由 _index 承载）
            "arch_id_mapping": meta.get("arch_id_mapping", {}),
            "p0e_fixed_at": meta.get("p0e_fixed_at"),
            "p0e_fix_count": meta.get("p0e_fix_count"),
            "p0e_deprecated_count": meta.get("p0e_deprecated_count"),
        },
        "shard_map": {k: v for k, v in sorted(shard_map.items())},
    }
    OUT.joinpath("_index.yaml").write_text(
        yaml.dump(index, allow_unicode=True, default_flow_style=False,
                  sort_keys=False, width=10000),
        encoding="utf-8",
    )

    # 5) 校验
    assert total == len(mods), f"总数不一致: {total} vs {len(mods)}"
    old_map = {m.get("module_id"): m.get("python_path") for m in mods}
    new_map: Dict[str, str] = {}
    for f in sorted(OUT.rglob("[0-9]*.yaml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        for m in d.get("modules", []):
            new_map[m.get("module_id")] = m.get("python_path")
    diff = set(old_map.items()) ^ set(new_map.items())
    assert not diff, f"module_id->python_path 映射不一致 {len(diff)} 条"

    n_files = 0
    for f in sorted(OUT.rglob("[0-9]*.yaml")):
        n_lines = len(f.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 1000, f"{f} {n_lines} 行 > 1000"
        n_files += 1
    print(f"✅ 切片完成: {n_files} 片 / {len(pages)} 组 / {total} 模块 / 映射一致 / 行数全合规")
    # 每 L0 目录文件数统计
    for sub in sorted(p for p in OUT.iterdir() if p.is_dir()):
        cnt = len(list(sub.glob("[0-9]*.yaml")))
        print(f"    {sub.name}/: {cnt} 片")
    print(f"   输出目录: {OUT}")


if __name__ == "__main__":
    main()
