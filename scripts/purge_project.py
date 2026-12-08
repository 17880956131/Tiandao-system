#!/usr/bin/env python
"""
=== 天道系统项目提纯脚本 v1.1 ===

Phase 1: 日志提纯
Phase 2: 数据提纯（2i：超大单文件 checkpoint 归档，P290 存量清理）
Phase 3: 配置提纯

原则：所有删除 = mv 到 data/_purged/，不真删。30天后确认无问题再物理删除。

用法：
  python scripts/purge_project.py                 # 全量（历史行为）
  python scripts/purge_project.py --only oversize_ckpt          # 仅 P290 存量超大 checkpoint
  python scripts/purge_project.py --only oversize_ckpt --dry-run # 预演，不移动文件
"""

import os
import re
import sys
import shutil
import json
import argparse
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PURGED_DIR = PROJECT_ROOT / "data" / "_purged"

MANIFEST = {
    "timestamp": datetime.now().isoformat(),
    "phases": {},
}

import logging
_logger = logging.getLogger(__name__)
def log(msg):
    print(f"  {msg}")

def safe_move(src: Path, dst_dir: Path):
    """移动文件到目标目录，自动创建子目录结构"""
    relative = src.relative_to(PROJECT_ROOT)
    target = dst_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.move(str(src), str(target))
        return True
    return False


# ============================================================
# P290 存量超大 checkpoint 治理 —— 公共辅助
# ============================================================
SHARD_DIR_RE = re.compile(r"^step_\d+$")
DEFAULT_MAX_SHARD_MB = 500


def _rel_posix(p: Path) -> str:
    return p.relative_to(PROJECT_ROOT).as_posix()


def _is_shard_artifact(rel_posix: str) -> bool:
    """P290 新分片目录 step_<N>/ 下的文件属合规产物，任何清理都不得触碰"""
    return any(SHARD_DIR_RE.match(part) for part in rel_posix.split("/"))


def _load_unified_config() -> dict:
    cfg = PROJECT_ROOT / "configs" / "unified_training.yaml"
    try:
        import yaml
        with open(cfg, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _read_oversize_threshold_mb() -> int:
    """阈值 config 驱动：checkpoint_governance.max_shard_mb（缺省回退正则/常量）"""
    val = (_load_unified_config().get("checkpoint_governance") or {}).get("max_shard_mb")
    if val:
        try:
            return int(float(val))
        except (TypeError, ValueError) as e:
            _logger.debug("_read_oversize_threshold_mb 操作失败: %s", e)
    try:
        text = (PROJECT_ROOT / "configs" / "unified_training.yaml").read_text(
            encoding="utf-8", errors="ignore")
        m = re.search(r"^\s*max_shard_mb:\s*(\d+)", text, re.M)
        if m:
            return int(m.group(1))
    except Exception as e:
        _logger.debug("_read_oversize_threshold_mb 操作失败: %s", e)
    return DEFAULT_MAX_SHARD_MB


def _protected_ckpt_dirs() -> list:
    """整目录受保护：checkpoint_loader.training_outputs 登记的装配器/感知产物目录"""
    items = (_load_unified_config().get("checkpoint_loader") or {}).get("training_outputs") or []
    return [str(i).replace("\\", "/").rstrip("/") for i in items]


def _config_corpus() -> str:
    """汇总 configs/ 下全部配置文本，用于「精确路径引用」判定（保守：仅用于保留判断）"""
    chunks = []
    cfg_root = PROJECT_ROOT / "configs"
    for ext in ("*.yaml", "*.yml", "*.json"):
        for f in cfg_root.rglob(ext):
            try:
                chunks.append(f.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
    return "\n".join(chunks)


def _is_config_referenced(rel_posix: str, corpus: str, protected_dirs=None) -> bool:
    """受保护判定：① 文件相对路径在 configs/ 文本中精确出现；② 位于登记产物目录之下"""
    if rel_posix in corpus:
        return True
    for d in (protected_dirs or []):
        if rel_posix == d or rel_posix.startswith(d + "/"):
            return True
    return False


def _superseded_by_shard_dir(rel_posix: str) -> bool:
    """[P290 执行分片 2026-09-14] 同名 <stem>/ 合规分片目录存在 → 单文件已被取代。

    判据：<stem>/manifest.json 存在，format == "shard_dir" 且
    ok_size_under_shard_mb 为真（单文件硬线闸门通过）。命中即视为该单文件
    已被无损分片目录承接，即使其位于受保护产物目录（training_outputs）下，
    亦允许归档——消费端（checkpoint_loading_mixin）已支持分片目录回载。
    """
    if not rel_posix.endswith(".pt"):
        return False
    mpath = PROJECT_ROOT / rel_posix[:-3] / "manifest.json"
    if not mpath.is_file():
        return False
    try:
        import json
        man = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (man.get("format") == "shard_dir"
            and bool(man.get("ok_size_under_shard_mb")))

# ============================================================
# Phase 1: 日志提纯
# ============================================================
def phase1_purge_logs():
    log("=" * 50)
    log("Phase 1: 日志提纯")
    log("=" * 50)

    purged_logs = PURGED_DIR / "logs"
    purged_logs.mkdir(parents=True, exist_ok=True)
    cleaned = []

    # 1a. 根目录散落日志
    root_logs = [
        "test_v6_output.log", "test_v5_output.log", "test_v4_output.log",
        "test_result_v2.log", "latest_test_output.log",
        "analysis_v2_output.log", "comprehensive_analysis_output.log",
        "startup_output.log", "test_output.log"
    ]
    log("1a. 清理根目录散落日志...")
    for fname in root_logs:
        p = PROJECT_ROOT / fname
        if p.exists():
            safe_move(p, purged_logs / "root_scattered")
            cleaned.append(f"root/{fname}")
    log(f"   已移动 {len(cleaned)} 个根目录日志")

    # 1b. data/logs/ 重复日志（与 logs/ 重复）
    log("1b. 清理 data/logs/ 重复日志...")
    data_logs = PROJECT_ROOT / "data" / "logs"
    if data_logs.exists():
        count = 0
        for f in data_logs.rglob("*"):
            if f.is_file():
                safe_move(f, purged_logs / "data_logs_dup")
                count += 1
        log(f"   已移动 {count} 个文件")
        # 移除空目录
        if data_logs.exists():
            shutil.rmtree(data_logs)
    else:
        log("   data/logs/ 不存在，跳过")

    # 1c. 过期探索日志 (>30天)
    log("1c. 清理过期探索日志...")
    explore_dirs = [
        PROJECT_ROOT / "data" / "autonomous_explore",
        PROJECT_ROOT / "data" / "autonomous_output",
        PROJECT_ROOT / "data" / "auto_master",
    ]
    count = 0
    for ed in explore_dirs:
        if ed.exists():
            for f in ed.rglob("*.log"):
                safe_move(f, purged_logs / "autonomous_old")
                count += 1
    log(f"   已移动 {count} 个过期探索日志")

    MANIFEST["phases"]["phase1_logs"] = {
        "root_scattered": len(cleaned),
        "data_logs_dup": count,
        "total": len(cleaned) + count,
    }
    return True


# ============================================================
# Phase 2: 数据提纯
# ============================================================
def phase2_purge_data():
    log("=" * 50)
    log("Phase 2: 数据提纯")
    log("=" * 50)

    purged_data = PURGED_DIR / "data"
    purged_data.mkdir(parents=True, exist_ok=True)
    stats = {}

    # 2a. 垃圾 unknown npz
    log("2a. 清理 unknown npz 垃圾...")
    unknown_dir = PROJECT_ROOT / "data" / "weights" / "refined" / "library" / "unknown_npz"
    if unknown_dir.exists():
        count = sum(1 for f in unknown_dir.rglob("*.npz"))
        shutil.move(str(unknown_dir), str(purged_data / "unknown_npz"))
        stats["unknown_npz"] = count
        log(f"   已移动 {count} 个 unknown npz")
    else:
        stats["unknown_npz"] = 0
        log("   目录不存在，跳过")

    # 2b. memory_archive 损坏 .mem 文件
    log("2b. 清理 memory_archive 损坏 .mem 文件...")
    mem_archive = PROJECT_ROOT / "data" / "memory_archive"
    if mem_archive.exists():
        count = sum(1 for f in mem_archive.rglob("*.mem"))
        shutil.move(str(mem_archive), str(purged_data / "memory_archive_corrupt"))
        stats["memory_archive"] = count
        log(f"   已移动 {count} 个 .mem 文件（全部标记 corrupt）")
    else:
        stats["memory_archive"] = 0
        log("   目录不存在，跳过")

    # 2c. slices/ 旧 .npy（已迁移到 SQLite）
    log("2c. 清理 slices/ 旧 .npy...")
    slices_dir = PROJECT_ROOT / "data" / "slices"
    if slices_dir.exists():
        count = sum(1 for f in slices_dir.rglob("*.npy"))
        shutil.move(str(slices_dir), str(purged_data / "slices_old"))
        stats["slices"] = count
        log(f"   已移动 {count} 个 .npy 文件")
    else:
        stats["slices"] = 0
        log("   目录不存在，跳过")

    # 2d. system_state/ 旧 .npy
    log("2d. 清理 system_state/ 旧 .npy...")
    system_state_dir = PROJECT_ROOT / "data" / "system_state"
    if system_state_dir.exists():
        count = sum(1 for f in system_state_dir.rglob("*.npy"))
        shutil.move(str(system_state_dir), str(purged_data / "system_state_old"))
        stats["system_state"] = count
        log(f"   已移动 {count} 个 .npy 文件")
    else:
        stats["system_state"] = 0
        log("   目录不存在，跳过")

    # 2e. 旧 checkpoints — 仅保留最近 3 个（跳过 P290 分片目录与受配置引用者）
    log("2e. 清理旧 checkpoints（保留最近 3 个）...")
    ckpt_dirs = [
        PROJECT_ROOT / "data" / "checkpoints",
    ]
    corpus_e = _config_corpus()
    protected_e = _protected_ckpt_dirs()
    for ckpt_dir in ckpt_dirs:
        if not ckpt_dir.exists():
            continue
        # 收集所有 checkpoint 文件（排除 step_<N>/ 合规分片与受配置引用的文件）
        ckpt_files = []
        for f in ckpt_dir.rglob("*.pt"):
            rel = _rel_posix(f)
            if _is_shard_artifact(rel):
                continue
            if _is_config_referenced(rel, corpus_e, protected_e):
                continue
            ckpt_files.append((f.stat().st_mtime, f))
        ckpt_files.sort(reverse=True)  # 最新的在前
        keep = ckpt_files[:3]
        remove = ckpt_files[3:]
        for _, f in remove:
            safe_move(f, purged_data / "checkpoints_old")
        stats["checkpoints_kept"] = len(keep)
        stats["checkpoints_removed"] = len(remove)
        log(f"   保留 {len(keep)} 个, 移动 {len(remove)} 个")
        if keep:
            for _, f in keep[:3]:
                log(f"     ✓ {f.name}")

    # 2f. knowledge/ 未合并原始数据
    log("2f. 清理 knowledge/ 未合并原始数据...")
    knowledge_dir = PROJECT_ROOT / "data" / "knowledge"
    to_remove_knowledge = [
        "ownthink_kg.json",
        "ownthink_kg_large.json",
        "knowledge_graph.json.bak_before_ownthink",
    ]
    kcount = 0
    for fname in to_remove_knowledge:
        p = knowledge_dir / fname
        if p.exists():
            safe_move(p, purged_data / "knowledge_old")
            kcount += 1
    stats["knowledge_removed"] = kcount
    log(f"   已移动 {kcount} 个未合并原始文件")

    # 2g. data/backups/ 旧备份
    log("2g. 清理 data/backups/ 旧备份...")
    backups_dir = PROJECT_ROOT / "data" / "backups"
    if backups_dir.exists():
        count = sum(1 for _ in backups_dir.rglob("*") if _.is_file())
        shutil.move(str(backups_dir), str(purged_data / "backups_old"))
        stats["backups"] = count
        log(f"   已移动 {count} 个文件")
    else:
        stats["backups"] = 0

    # 2h. data/checkpoints 下重复变体
    log("2h. 清理 checkpoints 重复变体...")
    dup_dirs = [
        PROJECT_ROOT / "data" / "checkpoints" / "self.assembling.model",
        PROJECT_ROOT / "data" / "checkpoints" / "self_assembling_model",
    ]
    # 只保留一个变体，移动另一个
    dup_exists = [d for d in dup_dirs if d.exists()]
    if len(dup_exists) > 1:
        # 保留第一个，移动其余的
        for d in dup_exists[1:]:
            shutil.move(str(d), str(purged_data / "checkpoints_dup" / d.name))
        stats["checkpoints_dup"] = len(dup_exists) - 1
        log(f"   已去重 {len(dup_exists) - 1} 个变体目录")
    else:
        stats["checkpoints_dup"] = 0
        log("   无重复变体")

    # 2i. 超大单文件 checkpoint 归档（P290 存量清理）
    n_oversize, oversize_detail = phase2i_archive_oversize_checkpoints()
    stats["oversize_ckpt"] = n_oversize
    MANIFEST["phases"]["phase2i_oversize"] = oversize_detail

    MANIFEST["phases"]["phase2_data"] = stats

    total = sum(v for k, v in stats.items() if k != "checkpoints_kept")
    MANIFEST["phases"]["phase2_data"]["total_files_cleaned"] = total
    return True


def phase2i_archive_oversize_checkpoints(dry_run: bool = False):
    """归档存量超大单文件 checkpoint（P290 单文件硬线治理）

    规则：
    - 阈值 config 驱动（checkpoint_governance.max_shard_mb，默认 500 MB）；
    - 只处理 data/checkpoints 下的**单文件**（非 step_<N>/ 分片目录）；
    - 跳过 P290 新分片目录 step_<N>/（合规产物）；
    - 跳过被 configs/ 引用的文件或其祖先目录（避免破坏 --resume / 产物登记）；
    - [执行分片] 已被同名 <stem>/ 合规分片目录无损取代的单文件优先归档
      （覆盖引用/受保护目录判定，消费端已支持分片目录回载）；
    - 命中者 mv 到 data/_purged/data/checkpoints_oversize/（不真删，可回滚）。
    返回 (归档文件数, 明细字典)。
    """
    log("=" * 50)
    log("Phase 2i: 存量超大单文件 checkpoint 归档（P290）")
    log("=" * 50)

    threshold_mb = _read_oversize_threshold_mb()
    threshold_bytes = int(threshold_mb) * 1024 * 1024
    log(f"   阈值: > {threshold_mb} MB（config checkpoint_governance.max_shard_mb）")

    ckpt_root = PROJECT_ROOT / "data" / "checkpoints"
    detail = {
        "threshold_mb": int(threshold_mb),
        "dry_run": bool(dry_run),
        "archived": [],
        "kept_referenced": [],
        "kept_compliant": 0,
        "kept_below_threshold": 0,
        "archived_bytes": 0,
    }
    if not ckpt_root.exists():
        log("   data/checkpoints 不存在，跳过")
        return 0, detail

    purged_ckpt = PURGED_DIR / "data" / "checkpoints_oversize"
    if not dry_run:
        purged_ckpt.mkdir(parents=True, exist_ok=True)
    corpus = _config_corpus()
    protected = _protected_ckpt_dirs()

    for f in sorted(ckpt_root.rglob("*")):
        if not f.is_file():
            continue
        rel = _rel_posix(f)
        if _is_shard_artifact(rel):
            detail["kept_compliant"] += 1
            continue
        try:
            size = f.stat().st_size
        except OSError:
            continue
        if size <= threshold_bytes:
            detail["kept_below_threshold"] += 1
            continue
        # [P290 执行分片 2026-09-14] 已被同名合规分片目录无损取代的单文件：
        # 优先归档（覆盖配置引用/受保护目录判定，消费端已支持分片目录回载）。
        if _superseded_by_shard_dir(rel):
            entry = {"path": rel, "size_mb": round(size / 1024 / 1024, 2),
                     "moved": not dry_run, "reason": "superseded_by_shard_dir"}
            if not dry_run:
                safe_move(f, purged_ckpt)
            detail["archived"].append(entry)
            detail["archived_bytes"] += size
            log(f"   → {rel}  ({size/1024/1024:.1f} MB) [分片目录已取代]")
            continue
        if _is_config_referenced(rel, corpus, protected):
            detail["kept_referenced"].append({"path": rel, "size_mb": round(size / 1024 / 1024, 2)})
            log(f"   [保留·受配置引用] {rel}  ({size/1024/1024:.1f} MB)")
            continue
        if dry_run:
            entry = {"path": rel, "size_mb": round(size / 1024 / 1024, 2), "moved": False}
        else:
            safe_move(f, purged_ckpt)
            entry = {"path": rel, "size_mb": round(size / 1024 / 1024, 2), "moved": True}
        detail["archived"].append(entry)
        detail["archived_bytes"] += size
        log(f"   → {rel}  ({size/1024/1024:.1f} MB)")

    detail["archived_count"] = len(detail["archived"])
    detail["archived_mb"] = round(detail["archived_bytes"] / 1024 / 1024, 2)
    log(f"   归档 {detail['archived_count']} 个文件 / {detail['archived_mb']} MB"
        f"（受引用保留 {len(detail['kept_referenced'])} 个，合规分片 {detail['kept_compliant']} 个）")
    return detail["archived_count"], detail


# ============================================================
# Phase 3: 配置提纯
# ============================================================
def phase3_purge_configs():
    log("=" * 50)
    log("Phase 3: 配置提纯")
    log("=" * 50)

    purged_configs = PURGED_DIR / "configs"
    purged_configs.mkdir(parents=True, exist_ok=True)
    stats = {}

    # 3a. 删除 .bak 文件
    log("3a. 清理 .bak 配置文件...")
    bak_files = [
        PROJECT_ROOT / "configs" / "wiring" / "wiring_groups.yaml.bak",
        PROJECT_ROOT / "configs" / "cognitive_matrix_assembly.yaml.bak",
    ]
    bcount = 0
    for f in bak_files:
        if f.exists():
            safe_move(f, purged_configs / "bak_files")
            bcount += 1
    stats["bak_removed"] = bcount
    log(f"   已移动 {bcount} 个 .bak 文件")

    # 3b. 删除已废弃的 training_core.json
    log("3b. 清理废弃 training_core.json...")
    tc = PROJECT_ROOT / "configs" / "training_core.json"
    if tc.exists():
        safe_move(tc, purged_configs / "deprecated")
        stats["training_core_json"] = 1
        log("   已移动 training_core.json（已被 unified_training.yaml 替代）")
    else:
        stats["training_core_json"] = 0

    # 3c. 移动 archive/ 到 _legacy/
    log("3c. 归档 archive/ 到 _legacy/...")
    archive_dir = PROJECT_ROOT / "configs" / "archive"
    legacy_dir = PROJECT_ROOT / "configs" / "_legacy"
    if archive_dir.exists():
        legacy_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for item in archive_dir.iterdir():
            target = legacy_dir / item.name
            if target.exists():
                # 如果 _legacy 已有同名，加时间戳后缀
                target = legacy_dir / f"{item.name}_{datetime.now().strftime('%Y%m%d')}"
            shutil.move(str(item), str(target))
            count += 1
        # 删除空的 archive 目录
        if archive_dir.exists():
            shutil.rmtree(archive_dir)
        stats["archive_moved"] = count
        log(f"   已移动 {count} 个旧配置项到 _legacy/")
    else:
        stats["archive_moved"] = 0

    # 3d. 移动孤儿目录
    log("3d. 归档孤儿配置目录...")
    orphans = [
        PROJECT_ROOT / "configs" / "orphan_configs_20260713",
        PROJECT_ROOT / "configs" / "orphan_wiring_20260713",
    ]
    ocount = 0
    for d in orphans:
        if d.exists():
            target = legacy_dir / d.name
            if target.exists():
                target = legacy_dir / f"{d.name}_v2"
            shutil.move(str(d), str(target))
            ocount += 1
    stats["orphans_moved"] = ocount
    log(f"   已移动 {ocount} 个孤儿目录到 _legacy/")

    # 3e. 写入 PURGE_MANIFEST
    log("3e. 写入清理清单...")
    with open(PURGED_DIR / "PURGE_MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, ensure_ascii=False, indent=2, default=str)

    log(f"清单已保存: data/_purged/PURGE_MANIFEST.json")

    MANIFEST["phases"]["phase3_configs"] = stats
    return True


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="天道系统项目提纯")
    parser.add_argument("--only", choices=["all", "oversize_ckpt"], default="all",
                        help="只执行指定清理步骤（默认 all）")
    parser.add_argument("--dry-run", action="store_true",
                        help="预演，仅打印将归档的文件，不移动")
    args = parser.parse_args()

    print("=" * 55)
    print("  天道系统项目提纯 v1.1")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  原则: 所有删除 = mv 到 data/_purged/（可回滚）")
    print("=" * 55)

    try:
        if args.only == "oversize_ckpt":
            _, detail = phase2i_archive_oversize_checkpoints(dry_run=args.dry_run)
            MANIFEST["phases"]["phase2i_oversize"] = detail
            print()
            print("=" * 55)
            if args.dry_run:
                print(f"  🔍 预演完成（未移动任何文件）："
                      f"将归档 {detail['archived_count']} 个 / {detail['archived_mb']} MB")
            else:
                PURGED_DIR.mkdir(parents=True, exist_ok=True)
                with open(PURGED_DIR / "PURGE_MANIFEST.json", "w", encoding="utf-8") as f:
                    json.dump(MANIFEST, f, ensure_ascii=False, indent=2, default=str)
                print(f"  ✅ 存量超大 checkpoint 归档完成："
                      f"{detail['archived_count']} 个 / {detail['archived_mb']} MB")
                print(f"  详细清单: {PURGED_DIR / 'PURGE_MANIFEST.json'}")
            print("=" * 55)
            return 0

        phase1_purge_logs()
        print()
        phase2_purge_data()
        print()
        phase3_purge_configs()
        print()

        # 汇总
        total = 0
        for phase_name, phase_stats in MANIFEST["phases"].items():
            t = phase_stats.get("total", phase_stats.get("total_files_cleaned", 0))
            total += t
        print("=" * 55)
        print(f"  ✅ 提纯完成！共清理 {total} 个文件")
        print(f"  所有文件已安全移到: {PURGED_DIR}")
        print(f"  详细清单: {PURGED_DIR / 'PURGE_MANIFEST.json'}")
        print(f"  30天后确认无问题后，删除 data/_purged/ 目录即可")
        print("=" * 55)

    except Exception as e:
        print(f"  ❌ 提纯失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
