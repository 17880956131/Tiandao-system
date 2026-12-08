# -*- coding: utf-8 -*-
"""种子模型自动扫描注册 — 目录新增种子 → weight_registry.yaml 自动登记

补齐"发现→登记"断链（补丁19）：
- 现状：scan_pretrained_models 只发现不写回；weight_registry 是登记驱动（scan_order
  从已登记 sources 推导），新种子必须手工登记。
- 本模块：扫描 → diff（vs weight_registry.yaml seed_models sources）→ 行级写回
  （保留注释，不用 yaml.dump 全量重写，防注释丢失）→ 报告落盘。
- 硬约束：L8 降级（任一环节失败仅 warning 不崩溃）、L13 报告、配置驱动、
  幂等（已登记路径不重复追加）、本地优先。

用法：
    python -m common.L2_0_tools.seeds.seed_auto_register --dry-run   # 仅报告差异
    python -m common.L2_0_tools.seeds.seed_auto_register --write     # 发现新种子即写回
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_logger = logging.getLogger("SeedAutoRegister")

# 本文件位于 src/common/L2_0_tools/seeds/ = 项目根下 5 层
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# [P494 修复] 旧路径衍射：auto_scan.yaml 实际位于 configs/systems/architecture/auto_scan.yaml，
# 原 DEFAULT_CONFIG 指向 configs/auto_scan.yaml（不存在）→ SeedAutoRegister 每次启动降级关闭。
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "systems" / "architecture" / "auto_scan.yaml"


def _resolve_registry_path() -> Path:
    """P327: 优先走配置路由；路由不可用时降级为 configs/common/weights/weight_registry.yaml。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("weight_registry", required=False)
        if routed:
            return Path(routed)
    except Exception as e:
        _logger.debug("_resolve_registry_path 操作失败: %s", e)
    return PROJECT_ROOT / "configs" / "weight_registry.yaml"


DEFAULT_REGISTRY = _resolve_registry_path()
DEFAULT_REPORT = PROJECT_ROOT / "data" / "reports" / "seed_auto_register_report.json"


# ── 配置 ──────────────────────────────────────────────────

def _load_weights_cfg(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """读取 auto_scan.yaml 的 weights 段；缺失/失败返回默认（enabled=False）。"""
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
    try:
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("weights") or {"enabled": False}
    except Exception as e:
        _logger.warning("auto_scan.yaml 加载失败，自动注册降级关闭: %s", str(e)[:60])
        return {"enabled": False}


# ── 扫描 ──────────────────────────────────────────────────

def _scan_discovered(scan_dirs: List[Path]) -> List[Dict[str, Any]]:
    """复用 pretrained_scan.scan_pretrained_models 发现种子文件，并补充递归子目录。

    scan_pretrained_models 只扫目录顶层（glob *.gguf），不递归——embedding/ 等
    子目录种子会漏发现，故用 rglob 递归补漏并去重。
    max_models 显式传大数：默认 RAM 自适应可能截断 2GB 级大模型。
    """
    from common.L2_0_tools.seeds.pretrained_scan import scan_pretrained_models

    dirs = [d for d in scan_dirs if d.exists()]
    if not dirs:
        return []
    base = scan_pretrained_models([str(d) for d in dirs],
                                  model=None, sort_by_match=False, max_models=10000)
    seen = {Path(i["path"]).resolve() for i in base}
    extra: List[Dict[str, Any]] = []
    for d in dirs:
        for f in sorted(d.rglob("*.gguf")):
            if f.resolve() in seen:
                continue
            extra.append({
                "path": str(f),
                "name": f.stem,
                "format": "gguf",
                "quant_format": None,
                "size_mb": round(f.stat().st_size / 1024 / 1024, 1),
                "match_score": 0.0,
            })
    return base + extra


# ── diff ──────────────────────────────────────────────────

def _load_registry_sources(registry_path: Path) -> List[Dict[str, Any]]:
    """读取 weight_registry.yaml components.seed_models.sources。"""
    try:
        import yaml
        with open(registry_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        comp = (cfg.get("components") or {}).get("seed_models") or {}
        return list(comp.get("sources") or [])
    except Exception as e:
        _logger.warning("weight_registry.yaml 读取失败: %s", str(e)[:60])
        return []


def _diff(discovered: List[Dict[str, Any]],
          existing: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[str]]:
    """与已登记 sources 对比，返回 (新增条目, 已登记路径)。路径统一相对项目根。"""
    existing_paths = {s.get("path") for s in existing if s.get("path")}
    new, skipped = [], []
    for item in discovered:
        abs_p = Path(item["path"])
        rel = abs_p.resolve().relative_to(PROJECT_ROOT).as_posix()
        if rel in existing_paths:
            skipped.append(rel)
        else:
            new.append({"path": rel, "name": abs_p.stem})
    return new, skipped


# ── 行级写回 ──────────────────────────────────────────────

def _build_entry_lines(new_entries: List[Dict[str, Any]],
                       existing: List[Dict[str, Any]]) -> List[str]:
    """生成 4 空格缩进的 source 条目 YAML 行块，priority 接续现有最大值。"""
    max_prio = max([int(s.get("priority", 0)) for s in existing] + [0])
    lines: List[str] = []
    for i, e in enumerate(new_entries):
        prio = max_prio + i + 1
        lines.append(f"    - path: {e['path']}")
        lines.append(f"      priority: {prio}")
        lines.append("      format: gguf")
        lines.append("      status: external")
        lines.append(f"      note: 自动扫描注册（{e['name']}）")
    return lines


def _find_insert_line(text_lines: List[str]) -> Optional[int]:
    """定位 seed_models 段内最后一个 source 条目块结束后的行号（行级插入锚点）。

    规则：weight_registry.yaml 有两个 `  seed_models:` 顶层键（models 段在前、
    components 段在后），写回目标是 components 段（含 `- path:` 条目）——
    从后往前找最后一个 `  seed_models:`，记录每个 `    - path:` 条目块的结束
    位置（连续 6 空格子行 + 空白之后），遇到下一个 2 空格顶层键停止。
    """
    start = None
    for i in range(len(text_lines) - 1, -1, -1):
        stripped = text_lines[i].rstrip("\n")
        if not stripped:
            continue
        if (stripped.startswith("  ") and not stripped.startswith("    ")
                and not stripped.startswith("  - ") and "seed_models:" in stripped):
            start = i
            break
    if start is None:
        return None
    insert = None
    i = start + 1
    n = len(text_lines)
    while i < n:
        ln = text_lines[i].rstrip("\n")
        if not ln:
            i += 1
            continue
        if ln.startswith("    - path:"):
            j = i + 1
            while j < n:
                sub = text_lines[j].rstrip("\n")
                if sub.startswith("      ") or not sub:
                    j += 1
                else:
                    break
            insert = j  # 该条目块结束后
            i = j
            continue
        if ln.startswith("  ") and not ln.startswith("    "):
            break  # 下一个顶层段
        i += 1
    return insert


def _write_entries(registry_path: Path, entry_lines: List[str],
                   backup: bool = True) -> bool:
    """行级插入新条目到 weight_registry.yaml，保留全部注释。"""
    try:
        text = registry_path.read_text(encoding="utf-8")
        text_lines = text.splitlines(keepends=True)
        insert = _find_insert_line(text_lines)
        if insert is None:
            _logger.warning("未找到 seed_models 段插入锚点，跳过写回")
            return False
        if backup:
            bak = registry_path.with_suffix(".yaml.bak")
            shutil.copy2(registry_path, bak)
            _logger.info("写回前备份: %s", bak.name)
        block = [ln if ln.endswith("\n") else ln + "\n" for ln in entry_lines]
        # 锚点行前补空行分隔
        sep = ["\n"] if insert > 0 and text_lines[insert - 1].rstrip("\n") else []
        new_lines = text_lines[:insert] + sep + block + text_lines[insert:]
        registry_path.write_text("".join(new_lines), encoding="utf-8")
        # 写回后校验语法
        import yaml
        with open(registry_path, "r", encoding="utf-8") as f:
            yaml.safe_load(f)
        return True
    except Exception as e:
        _logger.error("行级写回失败: %s", e)
        return False


# ── 报告 ──────────────────────────────────────────────────

def _write_report(report_path: Path, report: Dict[str, Any]) -> None:
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        _logger.warning("报告落盘失败: %s", str(e)[:60])


# ── 主流程 ────────────────────────────────────────────────

def run(config_path: Optional[str] = None,
        write: Optional[bool] = None,
        dry_run: bool = False) -> Dict[str, Any]:
    """执行自动扫描注册。返回结果字典（含报告字段）。

    Args:
        config_path: auto_scan.yaml 路径（默认 configs/systems/architecture/auto_scan.yaml）
        write: 覆盖配置的 write_on_scan（None=用配置）
        dry_run: 仅报告差异，不写回
    """
    cfg = _load_weights_cfg(Path(config_path) if config_path else None)
    if not cfg.get("enabled", False):
        return {"enabled": False, "reason": "weights 段未启用"}

    scan_dirs = [PROJECT_ROOT / d for d in cfg.get("scan_dirs", ["data/seeds"])]
    target = cfg.get("target_registry")
    if target:
        registry_path = PROJECT_ROOT / target
    else:
        registry_path = _resolve_registry_path()
    write_on_scan = cfg.get("write_on_scan", True) if write is None else bool(write)
    backup = cfg.get("backup_before_write", True)
    report_path = PROJECT_ROOT / cfg.get(
        "report_path", "data/reports/seed_auto_register_report.json")

    # 1) 扫描（L8 降级）
    try:
        discovered = _scan_discovered(scan_dirs)
    except Exception as e:
        _logger.warning("种子扫描失败，自动注册跳过: %s", str(e)[:80])
        _write_report(report_path, {"enabled": True, "ok": False,
                                    "error": f"scan: {e}", "found": 0,
                                    "added": [], "skipped": []})
        return {"enabled": True, "ok": False, "error": str(e)}

    # 2) diff
    existing = _load_registry_sources(registry_path)
    new_entries, skipped = _diff(discovered, existing)

    # 3) 写回（幂等：无新增不写）
    added, written = [], False
    if new_entries and not dry_run and write_on_scan:
        entry_lines = _build_entry_lines(new_entries, existing)
        written = _write_entries(registry_path, entry_lines, backup=backup)
        if written:
            added = [e["path"] for e in new_entries]
        _logger.info("自动注册: 新增 %d 条, 写回%s", len(new_entries),
                     "成功" if written else "失败")
    elif new_entries:
        added = [e["path"] for e in new_entries]
        _logger.info("[dry-run] 发现 %d 个新种子待登记: %s",
                     len(new_entries), ", ".join(added))

    # 4) 报告
    report = {
        "enabled": True,
        "ok": True,
        "scanned_dirs": [str(d) for d in scan_dirs],
        "found": len(discovered),
        "registered_total": len(existing),
        "added": added,
        "skipped": skipped,
        "written": written,
        "dry_run": dry_run,
    }
    _write_report(report_path, report)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="种子模型自动扫描注册（发现→diff→行级写回→报告）")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅报告差异，不写回注册表")
    parser.add_argument("--write", action="store_true",
                        help="发现新种子即写回注册表（覆盖配置 write_on_scan）")
    parser.add_argument("--config", default=None, help="auto_scan.yaml 路径")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    report = run(config_path=args.config,
                 write=True if args.write else None,
                 dry_run=args.dry_run)
    if report.get("enabled"):
        print(f"扫描目录: {report['scanned_dirs']}")
        print(f"发现种子: {report['found']}  已登记: {report['registered_total']}")
        print(f"新增登记: {report['added']}")
        print(f"已跳过(幂等): {len(report['skipped'])}  写回: {report['written']}")
        print(f"报告落盘: {DEFAULT_REPORT}")
    else:
        print(f"自动注册未启用: {report.get('reason', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
