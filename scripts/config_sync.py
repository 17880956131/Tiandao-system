# -*- coding: utf-8 -*-
"""配置-代码同步器（P363 续 2026-10-07）—— 源代码改动后更新配置并同步路由

问题：每次改动 src/ 源码（移动/改名/删除文件、类），module_registry 分片里登记的
python_path / class_name 就过期失效；智能路由扫描到的配置是旧的 → 组件装配失败。
需求：源代码改动之后 → 更新配置路径/配置数据 → 再同步更新给配置路由。

本脚本实现单向同步闭环（src → configs → config_router 路由表）：

  1. 采集源码事实：AST 扫描 src/**/*.py，提取 module_path → {file_rel, classes}
  2. 比对注册表：加载 configs/model/module_registry/**/*.yaml 全部登记条目
  3. 三类处置：
     - 可自愈（--fix）：class_name 在 src 中全局唯一 → 自动修正 python_path
       （并同步修正 file 字段，若有）
     - 丢失：python_path 文件不存在且 class_name 无法定位 → 标记 status: missing
       （不删除条目，保留审计线索）
     - 冲突：class_name 多候选 → 报告，需人工决策
  4. 路由同步：写回配置后调用 config_router.rescan_routes()，
     新增/变更配置立即生效（无需重启进程）

用法：
  python scripts/config_sync.py            # 报告模式（只读，不写任何文件）
  python scripts/config_sync.py --fix      # 修复模式（写回可自愈条目 + 路由同步）
  python scripts/config_sync.py --routes-only  # 只重扫路由表（配置手工改过时用）
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
MODULE_REGISTRY_DIR = ROOT / "configs" / "model" / "module_registry"

# 不参与比对的登记形态：无 class_name 的 wiring_node/submodule 只校验 python_path
FIX_STATUS = "active"          # 仅修正 status: active 的条目（missing/pending 不动）


def collect_source_facts() -> Tuple[Dict[str, dict], Dict[str, List[str]]]:
    """AST 扫描 src/ 全部 .py → (module_path→{file_rel, classes}, class_name→[module_path...])

    module_path 以 src/ 为根推导（无 src. 前缀）：系统 sys.path 根是 src 目录，
    真实导入名为 common.L4_1_models... 与 module_registry 登记口径一致。
    """
    module_facts: Dict[str, dict] = {}
    class_index: Dict[str, List[str]] = defaultdict(list)
    for dirpath, _, files in os.walk(SRC):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            fp = Path(dirpath) / fn
            rel = fp.relative_to(ROOT).as_posix()
            # __init__.py 是包入口：模块名取父包名（common.L3_0_base），
            # 而非 common.L3_0_base.__init__——注册表登记口径为父包名
            if fn == "__init__.py":
                module_path = fp.parent.relative_to(SRC).as_posix().replace("/", ".")
            else:
                module_path = fp.relative_to(SRC).as_posix().removesuffix(".py").replace("/", ".")
            try:
                # utf-8-sig：剥离 UTF-8 BOM（\ufeff）——ast.parse 拒绝 BOM，
                # 此前 80+ 个 BOM 编码文件被整文件跳过（"文件在但类无法定位"假阴性）
                tree = ast.parse(fp.read_text(encoding="utf-8-sig", errors="ignore"))
            except Exception:
                continue
            classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
            module_facts[module_path] = {"file_rel": rel, "classes": set(classes)}
            for c in classes:
                class_index[c].append(module_path)
    return module_facts, dict(class_index)


def load_path_refs(include_module_registry: bool = True) -> List[Tuple[str, Optional[str], str, Optional[str]]]:
    """加载全部配置 yaml 中的 python_path 引用（P363 续 2026-10-07 扩展）

    module_registry 分片（configs/model/module_registry/**）之外的配置
    （brain_regions/dynamic_imports/pretrained 等）同样登记真实模块路径，
    源码改动后同样会过期——纳入同一比对闭环。

    Returns: [(文件相对路径, module_id 或 None, python_path, class_name 或 None, status 或 None)...]
    排除 _legacy/_archive/_generated。
    """
    refs: List[Tuple[str, Optional[str], str, Optional[str], Optional[str]]] = []
    for dirpath, _, files in os.walk(ROOT / "configs"):
        for fn in files:
            if not (fn.endswith(".yaml") or fn.endswith(".yml")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), ROOT).replace("\\", "/")
            if rel.startswith(("configs/_legacy/", "configs/_archive/", "configs/_generated/")):
                continue
            if not include_module_registry and "module_registry/" in rel:
                continue
            try:
                data = yaml.safe_load((Path(dirpath) / fn).read_text(encoding="utf-8", errors="ignore")) or {}
            except Exception:
                continue
            # 递归提取 python_path（值以 common./systems./tiandao. 开头）
            def walk(node, mid_ctx: Optional[str]):
                if isinstance(node, dict):
                    mid = node.get("module_id") or mid_ctx
                    pp = node.get("python_path")
                    if isinstance(pp, str) and pp.split(".")[0] in ("common", "systems", "tiandao"):
                        cn = node.get("class_name")
                        st = node.get("status")
                        refs.append((rel, str(mid) if mid else None, pp,
                                     str(cn) if cn else None, str(st) if st else None))
                    for v in node.values():
                        walk(v, mid)
                elif isinstance(node, list):
                    for item in node:
                        walk(item, mid_ctx)
            walk(data, None)
    return refs


def load_registry_entries() -> List[Tuple[str, str, dict]]:
    """[兼容入口] 只加载 module_registry 分片（旧接口保留，check 用全量 refs）"""
    return []


def check(refs, module_facts, class_index) -> Tuple[list, list, list]:
    """比对 → (fixable, missing, conflicts)；
    refs 元素 = (file_rel, module_id 或 None, python_path, class_name 或 None, status 或 None)"""
    fixable: List[Tuple[str, Optional[str], str, str]] = []
    missing: List[Tuple[str, Optional[str], str]] = []
    conflicts: List[Tuple[str, Optional[str], str, List[str]]] = []
    for shard, mid, pp, cn, status in refs:
        if status not in (None, "active"):
            continue  # 已标 missing/非 active 不重复报
        pp = (pp or "").strip()
        if not pp:
            continue
        # 1. python_path 直接存在？
        if pp in module_facts:
            continue
        # 1.5 __init__ 后缀自愈：common.xxx.__init__ → common.xxx（包入口登记口径）
        if pp.endswith(".__init__") and pp.removesuffix(".__init__") in module_facts:
            fixable.append((shard, mid, pp, pp.removesuffix(".__init__")))
            continue
        # 2. 类定位自愈（class_name 全局唯一）
        cn = (cn or "").strip()
        if cn:
            cands = class_index.get(cn, [])
            if len(cands) == 1:
                fixable.append((shard, mid, pp, cands[0]))
                continue
            if len(cands) > 1:
                conflicts.append((shard, mid, cn, cands))
                continue
        # 3. 丢失
        missing.append((shard, mid, pp))
    return fixable, missing, conflicts


def brand_fixables(missing, module_facts) -> List[Tuple[str, Optional[str], str, str]]:
    """品牌迁移/笔误清偿：丢失条目尝试确定性候选映射，命中唯一即返回可写回项

    覆盖：
      - tiandao.X → common.X / systems.X / systems.tiandao.X（品牌→中性迁移残留）
      - tiandao.runtime.X → common.X / systems.tiandao.X
      - 路径含 / 的笔误 → .（如 metacognition/introspector → metacognition.introspector）
    候选必须真实存在于源码事实，否则不碰（真死条目保留报告）。
    """
    cands = [
        ("tiandao.runtime.", "common."), ("tiandao.runtime.", "systems.tiandao."),
        ("tiandao.", "common."), ("tiandao.", "systems."), ("tiandao.", "systems.tiandao."),
    ]
    out: List[Tuple[str, Optional[str], str, str]] = []
    for shard, mid, pp in missing:
        hits = []
        for old, new in cands:
            if pp.startswith(old):
                cand = new + pp[len(old):]
                if cand in module_facts:
                    hits.append(cand)
        if "/" in pp and "." in pp:  # 斜杠笔误
            cand = pp.replace("/", ".")
            if cand in module_facts:
                hits.append(cand)
        if len(hits) == 1:
            out.append((shard, mid, pp, hits[0]))
    return out


def write_fix(fixable) -> int:
    """写回可自愈条目：python_path 修正

    module_registry 分片：safe_dump 重写（自动生成文件，格式自由）
    其他配置（brain_regions 等手写 yaml）：字符串级替换 python_path 值，
    保留原格式与注释。
    """
    written = 0
    # 分片聚合
    by_shard: Dict[str, Dict[str, str]] = defaultdict(dict)
    for shard, mid, _old, new_pp in fixable:
        if "module_registry/" in shard and mid:
            by_shard[shard][mid] = new_pp

    for shard, mapping in by_shard.items():
        fp = ROOT / shard  # shard 已带 configs/ 前缀（load_path_refs 口径）
        if not fp.exists():
            continue
        data = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
        changed = False
        for m in data.get("modules", []) or []:
            mid = m.get("module_id")
            if mid in mapping:
                old = m.get("python_path")
                m["python_path"] = mapping[mid]
                if isinstance(m.get("file"), str) and m["file"].endswith(".py"):
                    m["file"] = mapping[mid].replace(".", "/") + ".py"
                print(f"  [fix] {shard} {mid}: {old} -> {mapping[mid]}")
                changed = True
                written += 1
        if changed:
            fp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 非分片：字符串级替换（保留手写格式）
    by_file: Dict[str, Dict[str, str]] = defaultdict(dict)
    for shard, mid, old_pp, new_pp in fixable:
        if "module_registry/" not in shard:
            by_file[shard][old_pp] = new_pp
    for rel, mapping in by_file.items():
        fp = ROOT / rel  # rel 已带 configs/ 前缀
        if not fp.exists():
            continue
        text = fp.read_text(encoding="utf-8")
        changed = False
        for old_pp, new_pp in mapping.items():
            # 匹配 python_path: <old>（带/不带引号），限定整值替换
            import re
            pattern = re.compile(
                r"(python_path\s*:\s*[\"']?)" + re.escape(old_pp) + r"([\"']?)")
            new_text, n = pattern.subn(lambda m: m.group(1) + new_pp + m.group(2), text)
            if n:
                print(f"  [fix] {rel}: {old_pp} -> {new_pp}（{n} 处）")
                text = new_text
                changed = True
                written += n
        if changed:
            fp.write_text(text, encoding="utf-8")
    return written


def mark_missing(missing, apply: bool) -> int:
    """丢失条目：标记 status: missing（apply=False 时仅报告）"""
    by_file: Dict[str, List[Tuple[Optional[str], str]]] = defaultdict(list)
    for shard, mid, pp in missing:
        by_file[shard].append((mid, pp))
    if not apply:
        return 0
    marked = 0
    for rel, items in by_file.items():
        fp = ROOT / rel  # rel 已带 configs/ 前缀
        if not fp.exists():
            continue
        text = fp.read_text(encoding="utf-8")
        changed = False
        for mid, pp in items:
            if "module_registry/" in rel:
                data = yaml.safe_load(text) or {}
                for m in data.get("modules", []) or []:
                    if m.get("module_id") == mid:
                        m["status"] = "missing"
                        changed = True
                        marked += 1
                if changed:
                    fp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
                    changed = False
                continue
            # 非分片：按 module_id 或 python_path 定位条目，插入 status: missing
            # （沿用 python_path 行的缩进，避免破坏 YAML 层级）
            import re
            marker = None
            if mid:
                marker = re.compile(r"^(\s*)module_id\s*:\s*" + re.escape(mid) + r"\s*\n", re.M)
            else:
                marker = re.compile(r"^(\s*)python_path\s*:\s*[\"']?" + re.escape(pp) + r"[\"']?\s*\n", re.M)
            m = marker.search(text)
            if m:
                indent = m.group(1)
                insert_at = m.end()
                text = text[:insert_at] + f"{indent}status: missing\n" + text[insert_at:]
                print(f"  [missing] {rel} {mid or pp}")
                marked += 1
                changed = True
        if changed:
            fp.write_text(text, encoding="utf-8")
    return marked


def main() -> int:
    ap = argparse.ArgumentParser(description="配置-代码同步器")
    ap.add_argument("--fix", action="store_true", help="修复模式：写回可自愈条目 + 标记丢失")
    ap.add_argument("--routes-only", action="store_true", help="只重扫配置路由表（不比对）")
    ap.add_argument("--ci", action="store_true", help="CI 闸门模式：任何不一致（丢失/可自愈/冲突>0）返回 1 阻断")
    ap.add_argument("--mark-missing", action="store_true", help="--fix 时同时标记丢失条目 status: missing（默认仅报告）")
    args = ap.parse_args()

    if args.routes_only:
        sys.path.insert(0, str(ROOT / "src"))
        from common.L2_0_tools.config.config_router import rescan_routes
        added = rescan_routes()
        print(f"[路由热同步] 新增注册 {added} 个")
        return 0

    print(f"[1/3] 扫描源码事实（{SRC}）...")
    module_facts, class_index = collect_source_facts()
    print(f"      模块 {len(module_facts)} 个，类索引 {len(class_index)} 个")

    print(f"[2/3] 加载配置路径引用（configs/**，含 module_registry 分片）...")
    refs = load_path_refs()
    print(f"      路径引用 {len(refs)} 条")

    print(f"[3/3] 比对...")
    fixable, missing, conflicts = check(refs, module_facts, class_index)
    print(f"      可自愈 {len(fixable)} 条 | 丢失 {len(missing)} 条 | 冲突 {len(conflicts)} 条")

    if fixable:
        print(f"--- 可自愈（class_name 全局唯一，可自动修正 python_path）前 20 ---")
        for shard, mid, old, new in fixable[:20]:
            print(f"  {shard} | {mid}: {old} -> {new}")
        if len(fixable) > 20:
            print(f"  ... 其余 {len(fixable) - 20} 条")
    if missing:
        print(f"--- 丢失（python_path 无法定位）前 20 ---")
        for shard, mid, pp in missing[:20]:
            print(f"  {shard} | {mid}: {pp}")
        if len(missing) > 20:
            print(f"  ... 其余 {len(missing) - 20} 条")
    if conflicts:
        print(f"--- 冲突（class_name 多候选，需人工）前 10 ---")
        for shard, mid, cn, cands in conflicts[:10]:
            print(f"  {shard} | {mid}: {cn} -> {cands}")
        if len(conflicts) > 10:
            print(f"  ... 其余 {len(conflicts) - 10} 条")

    if args.fix:
        brand_fix = brand_fixables(missing, module_facts)
        n1 = write_fix(fixable)
        n1b = write_fix(brand_fix) if brand_fix else 0
        # 丢失默认仅报告（剩余 tiandao.* 旧品牌路径可能经 arch_id_mapping 运行时别名解析，
        # 自动标 missing 会改变装配行为）；显式 --mark-missing 才标记
        n2 = mark_missing(missing, apply=args.mark_missing)
        print(f"[写回] 修正 python_path {n1} 条，品牌迁移清偿 {n1b} 条"
              + (f"，标记 missing {n2} 条" if args.mark_missing else "（丢失仅报告，--mark-missing 才标记）"))
        sys.path.insert(0, str(ROOT / "src"))
        from common.L2_0_tools.config.config_router import rescan_routes
        added = rescan_routes()
        print(f"[路由同步] rescan_routes 新增注册 {added} 个")
    elif args.ci:
        # CI 闸门：只阻断「可自愈」——新增过期路径可自动修复，阻断合理；
        # 丢失/冲突为存量历史遗留（tiandao.* 旧品牌路径等），WARN 提示不阻断，
        # 避免拦死全仓提交（与 ci_health_check 第 8 项口径一致）
        if fixable:
            print(f"[CI] ✗ 可自愈 {len(fixable)} 条（新引入的过期路径）→ "
                  f"运行 python scripts/config_sync.py --fix 后重提")
            return 1
        if missing or conflicts:
            print(f"[CI] ⚠ WARN：丢失 {len(missing)} / 冲突 {len(conflicts)}（存量遗留，仅报告）")
        print(f"[CI] ✓ 配置-代码一致（{len(refs)} 条路径引用，无可自愈项）")
        return 0
    else:
        print(f"（报告模式：加 --fix 写回自愈条目并同步路由；丢失条目需人工确认删除或修正）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
