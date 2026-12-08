#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P327 配置路由治理工具 —「编写 / 注册 / 配置调用 / 验证」一条链自动化

背景（见 docs/validation/P327_配置路由层与配置文件治理专项文档.md）：
    P327 之前的迁移（P0-P32）是「一个配置一个配置地手工接、手工同步、手工验证」，
    既慢又容易漏掉引用面（path_registry / config_hierarchy_index / preflight ...）。
    本工具把这条链路收敛为可重复执行、可校验、可干跑（dry-run）的子命令，
    让「改代码 → 注册路由 → 移文件 → 验证」变成一条命令，而不是逐个人工核对。

子命令：
    scan                     扫描全仓硬编码配置路径字面量，分类「纯硬编码 / 疑似已降级」
    verify                   校验路由表：条目解析、文件存在、越界、磁盘反向未注册
    register <name> <rel>    注册/更新一条路由（写入 _CONFIG_ROUTES，幂等）
    codegen  <name> <rel>    生成「配置调用」代码片段（路由优先 + L8 降级）
    migrate  <name> <target> 单配置迁移驱动器（消费面体检 → 注册 → 移文件 → 验证）

设计红线（P327 §4.2 / §7.3 / §6.2）：
    先改代码，后移文件；移一个，验一个；不要一次性全改；保留降级逻辑（路由失败 → 用原路径）。
    因此 migrate 默认 dry-run，只有显式 --apply 才真正移动文件。

用法示例：
    python scripts/p327_config_route_tool.py scan
    python scripts/p327_config_route_tool.py verify
    python scripts/p327_config_route_tool.py register strategy_orchestration configs/services/training/strategy_orchestration.yaml
    python scripts/p327_config_route_tool.py codegen strategy_orchestration configs/services/training/strategy_orchestration.yaml
    python scripts/p327_config_route_tool.py migrate foo_config configs/foo/foo_config.yaml --apply
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
CONFIGS_DIR = PROJECT_ROOT / "configs"
ROUTER_FILE = SRC_DIR / "common" / "L2_0_tools" / "config" / "config_router.py"

# 权威路由表来源：P327 之后路由已从 Python 硬编码迁移到 configs/*/routes.yaml，
# 工具以 YAML 为唯一权威源读写（Python 端 _CONFIG_ROUTES 仅作运行时缓存，已置空）。
ROUTES_FILES = [
    CONFIGS_DIR / "common" / "routes.yaml",
    CONFIGS_DIR / "model" / "routes.yaml",
    CONFIGS_DIR / "systems" / "routes.yaml",
    CONFIGS_DIR / "services" / "routes.yaml",
    CONFIGS_DIR / "other" / "routes.yaml",
]
_ROUTE_SEGMENTS = ("common", "model", "systems", "services", "other")


def routes_file_for(rel_path: str) -> Path:
    """按目标路径首层目录选择 routes.yaml（configs/<seg>/... → <seg>/routes.yaml）。"""
    parts = rel_path.replace("\\", "/").split("/")
    seg = parts[1] if len(parts) >= 2 and parts[0] == "configs" else "other"
    if seg not in _ROUTE_SEGMENTS:
        seg = "other"
    return CONFIGS_DIR / seg / "routes.yaml"


def _parse_routes_block(text: str) -> List[Tuple[str, str]]:
    """从 routes.yaml 文本解析 (name, rel) 列表（保留顺序，便于重复检测）。"""
    out: List[Tuple[str, str]] = []
    in_routes = False
    for line in text.splitlines():
        if not in_routes:
            if line.strip() == "routes:":
                in_routes = True
            continue
        if line and not line.startswith(" "):
            break
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        name, _, rel = stripped.partition(":")
        name = name.strip().strip("\"'")
        rel = rel.strip().strip("\"'")
        if name and rel:
            out.append((name, rel))
    return out


CONFIG_LITERAL_RE = re.compile(
    r"""["'](configs/[A-Za-z0-9_\-./]+\.(?:ya?ml|json))["']"""
)
ROUTE_CALL_RE = re.compile(r"get_config_path|config_router|_resolve_config|resolve_config_path")
ROUTE_AWARE_MARKER_RE = re.compile(r"get_config_path|config_router|add_config_route")
FALLBACK_LINE_RE = re.compile(r"\bor\b\s*[\"']|\bor\b\s*_|get_config_path")

# 已知「不迁移 / 仅索引」白名单：反向未注册检查时跳过（P327 §9.2）
UNROUTED_WHITELIST = {
    "launcher_config.json",
    "tiandao_system.json",
}
INDEX_MARKERS = ("_index.yaml", "_index.yml")

# 目录枚举族：由目录扫描（rglob/index）整体装载，无需逐个注册路由。
# 反向未注册检查时单独统计，不视为问题。
ENUMERATED_FAMILIES = (
    "configs/model/module_registry/",
    "configs/model/wiring/",
    "configs/model/brain_regions/",
    "configs/model/layers/",
    "configs/_generated/",
    "configs/_archive/",
)

_DEFAULT_SCAN_CALL_RE = r"\brglob\b|\bglob\b|\biterdir\b|\blistdir\b|\bos\.walk\b|\bscandir\b"
SCAN_CALL_RE = re.compile(_DEFAULT_SCAN_CALL_RE)
_FILE_CACHE: Optional[Dict[str, List[str]]] = None


# ============================================================
# 路由表读写
# ============================================================
def load_router_module():
    """按文件路径加载 config_router（避免 import 包 __init__，无需 numpy/torch）。"""
    spec = importlib.util.spec_from_file_location("_p327_config_router", str(ROUTER_FILE))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {ROUTER_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_router_routes() -> Tuple[Dict[str, str], List[str]]:
    """从 configs/*/routes.yaml 读取权威路由表，返回 (routes, duplicates)。

    P327 之后路由表以 YAML 为唯一权威源（Python 端 _CONFIG_ROUTES 已置空，
    由路由层启动时从 YAML + 自动扫描装载）。用文本解析而非 safe_load，
    是为了顺带发现「同名重复定义」这种 safe_load 后会静默覆盖的问题。
    """
    routes: Dict[str, str] = {}
    duplicates: List[str] = []
    for rf in ROUTES_FILES:
        if not rf.is_file():
            continue
        for name, rel in _parse_routes_block(rf.read_text(encoding="utf-8")):
            if name in routes:
                duplicates.append(name)
            routes[name] = rel
    return routes, duplicates


def insert_route(name: str, rel_path: str) -> bool:
    """把一条路由写入对应的 configs/<seg>/routes.yaml（幂等）；返回是否发生了写入。"""
    rf = routes_file_for(rel_path)
    text = rf.read_text(encoding="utf-8") if rf.is_file() else ""
    if not text:
        rf.parent.mkdir(parents=True, exist_ok=True)
        rf.write_text(f"_meta:\n  total: 1\nroutes:\n  {name}: {rel_path}\n",
                      encoding="utf-8", newline="\n")
        return True

    entry_re = re.compile(rf"^\s*{re.escape(name)}\s*:.*$", re.M)
    if entry_re.search(text):
        text = entry_re.sub(f"  {name}: {rel_path}", text, count=1)
    else:
        marker = re.search(r"^routes:\s*$", text, re.M)
        if marker:
            at = marker.end() + 1
            text = text[:at] + f"  {name}: {rel_path}\n" + text[at:]
        else:
            text = text.rstrip("\n") + f"\nroutes:\n  {name}: {rel_path}\n"

    count = len(_parse_routes_block(text))
    text = re.sub(r"^(\s*total:\s*)\d+\s*$", rf"\g<1>{count}", text, count=1, flags=re.M)
    rf.write_text(text, encoding="utf-8", newline="\n")
    return True


def remove_route(name: str, rel_path: str) -> bool:
    """从 rel_path 所属的 routes.yaml 移除一条路由（幂等）；返回是否发生删除。"""
    rf = routes_file_for(rel_path)
    if not rf.is_file():
        return False
    text = rf.read_text(encoding="utf-8")
    entry_re = re.compile(rf"^\s*{re.escape(name)}\s*:.*\n?", re.M)
    if not entry_re.search(text):
        return False
    text = entry_re.sub("", text, count=1)
    count = len(_parse_routes_block(text))
    text = re.sub(r"^(\s*total:\s*)\d+\s*$", rf"\g<1>{count}", text, count=1, flags=re.M)
    rf.write_text(text, encoding="utf-8", newline="\n")
    return True


# ============================================================
# 仓库扫描
# ============================================================
def iter_py_files() -> List[Path]:
    files: List[Path] = []
    for base in (SRC_DIR, SCRIPTS_DIR):
        if not base.is_dir():
            continue
        for p in base.rglob("*.py"):
            if p.resolve() == ROUTER_FILE.resolve():
                continue
            if "__pycache__" in p.parts:
                continue
            files.append(p)
    return sorted(files)


def scan_hardcoded() -> List[dict]:
    """扫描硬编码配置路径字面量并分类。"""
    findings: List[dict] = []
    for path in iter_py_files():
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:  # noqa: BLE001
            continue
        file_text = "\n".join(lines)
        route_aware = bool(ROUTE_AWARE_MARKER_RE.search(file_text))
        rel_file = path.relative_to(PROJECT_ROOT).as_posix()
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for m in CONFIG_LITERAL_RE.finditer(line):
                literal = m.group(1)
                if ROUTE_CALL_RE.search(line) or FALLBACK_LINE_RE.search(line):
                    kind = "guarded"
                elif route_aware:
                    kind = "maybe"
                else:
                    kind = "pure"
                findings.append({
                    "file": rel_file,
                    "line": idx,
                    "literal": literal,
                    "kind": kind,
                    "text": stripped[:160],
                })
    return findings


def scan_literal_consumers(rel_path: str) -> List[dict]:
    """找出仍以字面量引用某配置路径的文件（migrate 前置红线检查用）。"""
    needle = rel_path.replace("\\", "/")
    base = os.path.basename(needle)
    hits: List[dict] = []
    for path in iter_py_files():
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:  # noqa: BLE001
            continue
        for idx, line in enumerate(lines, start=1):
            if needle in line.replace("\\", "/") or (base and f'"/{base}"' in line) or (base and f"'{base}'" in line):
                hits.append({
                    "file": path.relative_to(PROJECT_ROOT).as_posix(),
                    "line": idx,
                    "text": line.strip()[:160],
                })
    return hits


def _file_lines_cache() -> Dict[str, List[str]]:
    """一次性读入所有待查 py 文件行，供 cross 交叉核对复用（避免 59×N 次重复读盘）。"""
    global _FILE_CACHE
    if _FILE_CACHE is None:
        cache: Dict[str, List[str]] = {}
        for path in iter_py_files():
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            try:
                cache[rel] = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except Exception:  # noqa: BLE001
                cache[rel] = []
        _FILE_CACHE = cache
    return _FILE_CACHE


def collect_unrouted(routes: Dict[str, str]) -> Tuple[List[str], List[str]]:
    """返回 (目录枚举族, 单文件未注册)，路由反查磁盘 configs/ 得到。"""
    routed_rels = {v.replace("\\", "/") for v in routes.values()}
    enumerated: List[str] = []
    unrouted: List[str] = []
    if CONFIGS_DIR.is_dir():
        for p in sorted(CONFIGS_DIR.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".yaml", ".yml", ".json"):
                continue
            if p.name in UNROUTED_WHITELIST or p.name in INDEX_MARKERS:
                continue
            rel = p.relative_to(PROJECT_ROOT).as_posix()
            if rel in routed_rels:
                continue
            if any(rel.startswith(fam) for fam in ENUMERATED_FAMILIES):
                enumerated.append(rel)
            else:
                unrouted.append(rel)
    return enumerated, unrouted


def _literal_refs(rel: str) -> List[dict]:
    """找「以字面量直接引用该配置路径」的代码位置。"""
    needle = rel.replace("\\", "/")
    base = os.path.basename(needle)
    out: List[dict] = []
    for frel, lines in _file_lines_cache().items():
        for idx, line in enumerate(lines, start=1):
            norm = line.replace("\\", "/")
            if needle in norm or (base and (f'"/{base}"' in norm or f"'{base}'" in norm)):
                out.append({"file": frel, "line": idx, "text": line.strip()[:160]})
    return out


def _dir_refs(rel: str) -> List[dict]:
    """找「以目录扫描方式整体装载该配置所在目录」的代码位置（rglob/glob/iterdir...）。

    只认「具体父目录」token（如 configs/systems/tianbing、configs/train_tasks），
    绝不用裸 configs，避免把所有提到 configs 的文件都误判为目录枚举。
    """
    parts = rel.split("/")
    parent = "/".join(parts[:-1])
    tokens: List[str] = [parent] if parent.count("/") >= 1 else []
    grandparent = "/".join(parts[:-2])
    if grandparent and grandparent != "configs" and grandparent.count("/") >= 1:
        tokens.append(grandparent)
    if not tokens:
        return []
    out: List[dict] = []
    for frel, lines in _file_lines_cache().items():
        for idx, line in enumerate(lines):
            norm = line.replace("\\", "/")
            if not any(tok in norm for tok in tokens):
                continue
            window = "\n".join(lines[idx: idx + 6])
            if SCAN_CALL_RE.search(window):
                out.append({"file": frel, "line": idx + 1, "text": line.strip()[:160]})
    return out


# ============================================================
# 子命令
# ============================================================
def cmd_scan(args: argparse.Namespace) -> int:
    findings = scan_hardcoded()
    by_kind: Dict[str, int] = {"pure": 0, "maybe": 0, "guarded": 0}
    for f in findings:
        by_kind[f["kind"]] += 1

    if args.json:
        print(json.dumps({"summary": by_kind, "findings": findings},
                         ensure_ascii=False, indent=2))
        return 0

    print("=" * 78)
    print("P327 硬编码配置路径扫描（configs/**/*.yaml|json 字面量）")
    print("=" * 78)
    print(f"命中总数: {len(findings)}   "
          f"纯硬编码(pure): {by_kind['pure']}   "
          f"疑似已降级(maybe): {by_kind['maybe']}   "
          f"行内已路由(guarded): {by_kind['guarded']}\n")

    for kind, title in (("pure", "① 纯硬编码（无任何路由感知，最需处理）"),
                        ("maybe", "② 所在文件已路由感知，需人工确认是否为降级分支"),
                        ("guarded", "③ 行内已走路由（仅统计）")):
        rows = [f for f in findings if f["kind"] == kind]
        if not rows:
            continue
        print(f"--- {title}: {len(rows)} 处 ---")
        if kind == "guarded":
            continue
        agg: Dict[str, int] = {}
        for r in rows:
            agg[r["file"]] = agg.get(r["file"], 0) + 1
        for file, cnt in sorted(agg.items(), key=lambda kv: -kv[1]):
            print(f"  {cnt:>3}  {file}")
        print()
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    routes, duplicates = parse_router_routes()
    missing, out_of_scope = [], []
    for name, rel in routes.items():
        if not rel.replace("\\", "/").startswith("configs/"):
            out_of_scope.append((name, rel))
            continue
        if not (PROJECT_ROOT / rel).exists():
            missing.append((name, rel))

    enumerated, unrouted = collect_unrouted(routes)

    ok = not duplicates and not missing and not out_of_scope
    if args.json:
        print(json.dumps({
            "ok": ok,
            "total_routes": len(routes),
            "duplicates": duplicates,
            "missing_files": missing,
            "out_of_scope": out_of_scope,
            "unrouted_singletons_count": len(unrouted),
            "unrouted_singletons": unrouted,
            "enumerated_family_count": len(enumerated),
        }, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    print("=" * 78)
    print("P327 路由表校验")
    print("=" * 78)
    print(f"路由条目总数 : {len(routes)}")
    print(f"重复定义     : {len(duplicates)}  {duplicates if duplicates else ''}")
    print(f"文件缺失     : {len(missing)}")
    for name, rel in missing:
        print(f"   ❌ {name} -> {rel}")
    print(f"越界(非configs/): {len(out_of_scope)}")
    for name, rel in out_of_scope:
        print(f"   ❌ {name} -> {rel}")
    print(f"目录枚举族文件 : {len(enumerated)} (module_registry/wiring/brain_regions... 由目录整体装载，无需路由)")
    print(f"单文件未注册   : {len(unrouted)} (这些才是「代码可能仍在硬编码引用」的候选)")
    for rel in unrouted:
        print(f"   • {rel}")
    print()
    print("结论: " + ("✅ PASS" if ok else "❌ FAIL（存在重复/缺失/越界）"))
    return 0 if ok else 1


def cmd_register(args: argparse.Namespace) -> int:
    name = args.name
    rel = args.rel_path.replace("\\", "/")
    if not rel.startswith("configs/"):
        print(f"❌ 路径必须以 configs/ 开头: {rel}")
        return 2
    if not (PROJECT_ROOT / rel).exists():
        print(f"⚠️  目标文件当前不存在: {rel}（注册本身仍会写入，请确认路径无误）")

    routes, _ = parse_router_routes()
    if name in routes and routes[name] == rel:
        print(f"✓ 路由已存在且一致，无需改动: {name} -> {rel}")
        return 0
    if name in routes and routes[name] != rel:
        if not args.force:
            print(f"❌ 路由 {name} 已存在且指向 {routes[name]}，与目标不一致；加 --force 覆盖")
            return 2
        print(f"⚠️  覆盖: {name}: {routes[name]} -> {rel}")

    if args.dry_run:
        print(f"[dry-run] 将写入: {name}: {rel}")
        return 0

    insert_route(name, rel)
    print(f"✅ 已注册路由: {name} -> {rel}")
    return 0


def cmd_cross(args: argparse.Namespace) -> int:
    routes, _ = parse_router_routes()
    _, unrouted = collect_unrouted(routes)
    if args.prefix:
        prefixes = [p.replace("\\", "/") for p in args.prefix]
        unrouted = [r for r in unrouted if any(r.startswith(p) for p in prefixes)]

    rows = []
    for rel in unrouted:
        lits = _literal_refs(rel)
        dirs = _dir_refs(rel)
        verdict = "literal" if lits else ("dir_scan" if dirs else "orphan")
        rows.append({"rel": rel, "literal": lits, "dir_scan": dirs, "verdict": verdict})

    by_verdict: Dict[str, List[dict]] = {"literal": [], "dir_scan": [], "orphan": []}
    for r in rows:
        by_verdict[r["verdict"]].append(r)

    if args.json:
        print(json.dumps({"total": len(rows), "rows": rows}, ensure_ascii=False, indent=2))
        return 0

    print("=" * 78)
    print("P327 交叉核对：未注册单文件 ↔ 代码引用面")
    print("=" * 78)
    print(f"待核对未注册单文件: {len(rows)}\n")
    print(f"A 字面量直接引用（须注册 + 改消费方）        : {len(by_verdict['literal'])}")
    print(f"B 目录扫描整体装载（建议并入枚举族，无需单路由）: {len(by_verdict['dir_scan'])}")
    print(f"C 无引用（疑似孤儿/历史遗留，需人工确认）     : {len(by_verdict['orphan'])}\n")

    for verdict, title in (("literal", "① 字面量直接引用"),
                           ("dir_scan", "② 目录扫描整体装载"),
                           ("orphan", "③ 无引用")):
        group = by_verdict[verdict]
        if not group:
            continue
        print(f"--- {title}: {len(group)} ---")
        for r in group:
            print(f"  • {r['rel']}")
            for c in r["literal"]:
                print(f"      字面量   {c['file']}:{c['line']}  {c['text']}")
            for c in r["dir_scan"]:
                print(f"      目录扫描 {c['file']}:{c['line']}  {c['text']}")
        print()
    return 0


def cmd_codegen(args: argparse.Namespace) -> int:
    name = args.name
    rel = args.rel_path.replace("\\", "/")
    snippet = (
        "# [P327] 配置驱动：优先路由查询，失败降级原路径（L8）\n"
        "try:\n"
        "    from common.L2_0_tools.config.config_router import get_config_path as _get_config_path\n"
        f'    _cfg_path = _get_config_path("{name}", required=False)\n'
        "except Exception:  # noqa: BLE001\n"
        "    _cfg_path = None\n"
        f'_cfg_path = _cfg_path or "{rel}"\n'
    )
    print(snippet)
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    name = args.name
    target = args.target.replace("\\", "/")
    routes, _ = parse_router_routes()
    if name not in routes:
        print(f"❌ 配置 {name} 未注册，无法确定源路径。请先 register，或改用 register+verify 流程。")
        return 2
    source = routes[name].replace("\\", "/")
    if source == target:
        print(f"✓ 源与目标一致，无需迁移: {target}")
        return 0
    if not (PROJECT_ROOT / source).exists():
        print(f"❌ 源文件不存在: {source}")
        return 2
    if (PROJECT_ROOT / target).exists():
        print(f"❌ 目标已存在，拒绝覆盖: {target}")
        return 2

    print(f"迁移: {name}\n  源  : {source}\n  目标: {target}\n")
    consumers = scan_literal_consumers(source)
    pure = [c for c in consumers if not ROUTE_CALL_RE.search(c["text"])]
    print(f"消费面体检: 引用该路径的文件 {len(consumers)} 处，其中疑似纯硬编码 {len(pure)} 处")
    for c in consumers:
        print(f"   - {c['file']}:{c['line']}  {c['text']}")
    if pure:
        print("\n❌ 存在纯硬编码消费面：按 P327 §6.2 红线「没确认全走路由就移文件」禁止迁移。")
        print("   请先用 codegen 生成降级片段改造上述文件，再重跑 migrate。")
        if not args.force:
            return 1

    if not args.apply:
        print("\n[dry-run] 未加 --apply，不执行移动/写表。确认无误后追加 --apply。")
        return 0

    target_path = PROJECT_ROOT / target
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "mv", source, target], cwd=str(PROJECT_ROOT),
                       check=True, capture_output=True)
        print("✓ git mv 完成")
    except Exception:  # noqa: BLE001
        shutil.move(str(PROJECT_ROOT / source), str(target_path))
        print("✓ shutil.move 完成（git 不可用）")

    # 更新路由指向（权威源为 configs/*/routes.yaml）
    if routes_file_for(source) != routes_file_for(target):
        remove_route(name, source)
    insert_route(name, target)
    print(f"✅ 路由已更新: {name} -> {target}")
    print("→ 请运行 verify 校验，并同步 path_registry / config_hierarchy_index 引用面。")
    return 0


# ============================================================
# 入口
# ============================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P327 配置路由治理工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="扫描硬编码配置路径")
    p_scan.add_argument("--json", action="store_true")
    p_scan.set_defaults(func=cmd_scan)

    p_verify = sub.add_parser("verify", help="校验路由表完整性")
    p_verify.add_argument("--json", action="store_true")
    p_verify.set_defaults(func=cmd_verify)

    p_reg = sub.add_parser("register", help="注册/更新一条路由")
    p_reg.add_argument("name")
    p_reg.add_argument("rel_path")
    p_reg.add_argument("--force", action="store_true")
    p_reg.add_argument("--dry-run", action="store_true")
    p_reg.set_defaults(func=cmd_register)

    p_cross = sub.add_parser("cross", help="未注册单文件 ↔ 代码引用面交叉核对")
    p_cross.add_argument("--prefix", action="append", default=[],
                         help="只看某些目录前缀，可重复，如 --prefix configs/systems/")
    p_cross.add_argument("--json", action="store_true")
    p_cross.set_defaults(func=cmd_cross)

    p_gen = sub.add_parser("codegen", help="生成配置调用片段")
    p_gen.add_argument("name")
    p_gen.add_argument("rel_path")
    p_gen.set_defaults(func=cmd_codegen)

    p_mig = sub.add_parser("migrate", help="单配置迁移驱动器")
    p_mig.add_argument("name")
    p_mig.add_argument("target")
    p_mig.add_argument("--apply", action="store_true")
    p_mig.add_argument("--force", action="store_true")
    p_mig.set_defaults(func=cmd_migrate)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
