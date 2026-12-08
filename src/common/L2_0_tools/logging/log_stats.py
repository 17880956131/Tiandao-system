"""日志统计建模工具（P514 延伸）——从日志树推导系统活性四率与完成度指标

用法:
    python -m common.L2_0_tools.logging.log_stats        # 生成健康报告
    python -m common.L2_0_tools.logging.log_stats --clean # 生成报告后清理空文件

产出:
    logs/health_report.json         # 当前快照（结构化，统筹用）
    logs/health_history/<ts>.json   # 历史快照（回归率/进度趋势基线）

诚实声明:
    - 日志活性 = "装没装、跑没跑、跑多频" 的执行证据，不是功能正确性证明
    - registry_coverage 为近似口径（模块数 vs 组件数，映射不精确），仅供参考
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[4]  # src/common/L2_0_tools/logging -> 项目根
_LOG_DIR = _PROJECT / "logs"
_MODULE_DIR = _LOG_DIR / "modules"
_REGISTRY_DIR = _PROJECT / "configs" / "model" / "module_registry"
_HISTORY_DIR = _LOG_DIR / "health_history"

# 核心链路模块（完成度加权——装配/训练/感知/语言/认知）
CORE_MODULES = [
    "WholeBrainTrainingEngine", "system_orchestrator", "cognitive_matrix_registry",
    "common_L4_0_engines", "common_L3_0_base", "tiandao_perception",
    "UnifiedHardwarePool", "dynamic_brain_assembly", "language",
    "vision", "audio",
]


import logging
_logger = logging.getLogger(__name__)
def collect_module_stats(module_dir: Path) -> list:
    """扫描分日志——每模块活性数据（size/lines/mtime/empty）

    [P561-bugfix] 文件名格式为 <segment>_<pid>.log，strip 尾部 _<pid> 后聚合。
    P561 加 PID 后缀避免多进程写竞争，但 log_stats 按 f.stem 精确匹配 CORE_MODULES，
    导致 core_chain 永远为 0。此修复 strip PID 后缀并聚合同 segment 多进程文件。
    """
    stats = []
    if not module_dir.exists():
        return stats
    # 先按 strip 后的 segment 聚合
    aggregated: dict = {}
    for f in sorted(module_dir.glob("*.log")):
        try:
            size = f.stat().st_size
            lines = 0
            if size > 0:
                with open(f, encoding="utf-8", errors="ignore") as fh:
                    lines = sum(1 for _ in fh)
            # strip 尾部 _<pid>（P561 加的 PID 后缀）
            segment = re.sub(r'_\d+$', '', f.stem)
            if segment in aggregated:
                aggregated[segment]["size"] += size
                aggregated[segment]["lines"] += lines
                aggregated[segment]["empty"] = False
                aggregated[segment]["last_write"] = max(
                    aggregated[segment]["last_write"], f.stat().st_mtime)
            else:
                aggregated[segment] = {
                    "module": segment,
                    "size": size,
                    "lines": lines,
                    "last_write": f.stat().st_mtime,
                    "empty": size == 0,
                }
        except OSError:
            continue
    return list(aggregated.values())


def count_registry_components(registry_dir: Path) -> int:
    """统计 module_registry 组件条目数（近似装配基准，口径标注）"""
    count = 0
    if not registry_dir.exists():
        return 0
    for f in registry_dir.rglob("*.yaml"):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
            count += len(re.findall(r"^\s*(?:-\s+)?(?:module_id|id)\s*:", text, re.M))
        except OSError:
            continue
    return count


def compute_metrics(stats: list, registry_total: int) -> dict:
    """四率度量：装配率/激活率/调用率分布/空文件率"""
    total = len(stats)
    active = sum(1 for s in stats if not s["empty"])
    empty = total - active
    lines_total = sum(s["lines"] for s in stats)
    high_freq = [s["module"] for s in stats if s["lines"] > 1000]
    low_freq = [s["module"] for s in stats if 0 < s["lines"] <= 10]
    silent = [s["module"] for s in stats if s["empty"]]

    metrics = {
        "total_modules": total,
        "active_modules": active,
        "empty_modules": empty,
        "activation_rate": round(active / total, 4) if total else 0,
        "empty_rate": round(empty / total, 4) if total else 0,
        "total_lines": lines_total,
        "high_freq_modules": high_freq[:20],
        "high_freq_count": len(high_freq),
        "low_freq_count": len(low_freq),
        "silent_modules": silent[:20],
        "registry_total": registry_total,
        # 装配覆盖（近似口径：活跃模块段数 / registry 组件数）
        "registry_coverage": round(total / registry_total, 4) if registry_total else 0,
    }
    return metrics


def compute_completion(metrics: dict, stats_map: dict) -> dict:
    """完成度建模（启发式，诚实标注）：
    综合 = 0.4*激活率 + 0.3*装配覆盖 + 0.3*核心链路活性
    """
    activation = metrics["activation_rate"]
    coverage = metrics["registry_coverage"]
    # 大小写 + CamelCase→snake_case 归一化匹配（SystemOrchestrator ↔ system_orchestrator）
    stats_map_lower = {}
    for k, v in stats_map.items():
        stats_map_lower[k.lower()] = v
        _snake = re.sub(r'([A-Z])', r'_\1', k).lower().lstrip('_')
        if _snake not in stats_map_lower:
            stats_map_lower[_snake] = v
    core_hits = [m for m in CORE_MODULES
                 if m.lower() in stats_map_lower and not stats_map_lower[m.lower()]["empty"]]
    core_rate = len(core_hits) / len(CORE_MODULES)
    completion = 0.4 * activation + 0.3 * coverage + 0.3 * core_rate
    return {
        "completion_index": round(completion, 4),
        "core_chain_active": core_hits,
        "core_chain_total": len(CORE_MODULES),
        "core_chain_rate": round(core_rate, 4),
        # 口径说明：completion 为启发式（日志活性代理指标），非权威功能完成度
        "methodology": "heuristic from log activity (assembly/activation/core-chain)",
    }


def generate_report(clean_empty: bool = False) -> dict:
    """统筹建模：扫描 -> 四率 -> 完成度 -> 快照入库（+可选清理空文件）"""
    stats = collect_module_stats(_MODULE_DIR)
    registry_total = count_registry_components(_REGISTRY_DIR)
    metrics = compute_metrics(stats, registry_total)
    stats_map = {s["module"]: s for s in stats}
    # 大小写 + CamelCase→snake_case 归一化匹配（SystemOrchestrator ↔ system_orchestrator）
    stats_map_lower = {}
    for k, v in stats_map.items():
        stats_map_lower[k.lower()] = v
        _snake = re.sub(r'([A-Z])', r'_\1', k).lower().lstrip('_')
        if _snake not in stats_map_lower:
            stats_map_lower[_snake] = v
    completion = compute_completion(metrics, stats_map)

    report = {
        "timestamp": time.time(),
        "ts_human": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "completion": completion,
        "core_chain_detail": {m: stats_map_lower.get(m.lower(), {"lines": 0, "empty": True})
                              for m in CORE_MODULES},
    }

    _LOG_DIR.mkdir(exist_ok=True)
    _HISTORY_DIR.mkdir(exist_ok=True)
    report_path = _LOG_DIR / "health_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    hist_path = _HISTORY_DIR / f"{int(time.time())}.json"
    hist_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    if clean_empty:
        from common.L2_0_tools.logging.unified_logger import cleanup_empty_logs
        cleaned = cleanup_empty_logs()
        report["empty_cleaned"] = cleaned

    return report


def prepare_new_cycle(module_dir: Path = None, log_dir: Path = None, retain_gz: int = 5,
                      retain_archives: int = 8) -> dict:
    """新启动周期：生成上周期报告（语义压缩）→ 清理旧日志 → 新周期从零。

    解决存储压力：原始日志跨周期累积占空间；建模已把主要信息集中到
    health_report.json + health_history/（轻量、永远保留），原始日志即可清理。

    - 清理分日志（旧周期已建模——新周期 delay 重建）
    - **[P690-4] 归档总日志后截断**：清空前把 logs/tiandao.log 复制到
      logs/archive/tiandao_<mtime>.log（保留最近 retain_archives 份）。
      原实现直接 write_text("")，会把上周期最后几百行永久抹掉——而崩溃前
      最后几行往往就是堆损坏/异常退出前的唯一痕迹（三次 0xc0000374 全部
      "日志末段无 traceback"，实为本例造成，非崩溃本身无痕）。
    - 清理旧轮转 gz（保留最近 retain_gz 个）
    - 保留：health_report.json + health_history/（信息资产，永不清理）
    """
    md = module_dir or _MODULE_DIR
    ld = log_dir or _LOG_DIR

    # 1. 先建模（统计旧周期完整数据——语义压缩）
    report = generate_report(clean_empty=False)

    # 2. 清理旧日志（信息已提取）
    cleaned = {"modules": 0, "total": 0, "gz": 0}
    if md.exists():
        for f in md.glob("*.log"):
            try:
                f.unlink()
                cleaned["modules"] += 1
            except OSError:
                continue
    total_log = ld / "tiandao.log"
    # [P690-4 2026-11-08] 清空前归档（崩溃归因前提）
    archived = None
    if total_log.exists():
        try:
            if total_log.stat().st_size > 0:
                import shutil
                adir = ld / "archive"
                adir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(total_log.stat().st_mtime))
                dest = adir / ("tiandao_%s.log" % stamp)
                n = 1
                while dest.exists() and n <= 9:
                    dest = adir / ("tiandao_%s_%d.log" % (stamp, n))
                    n += 1
                shutil.copy2(str(total_log), str(dest))
                # copy2 会保留源 mtime，归档间 mtime 相同会让下面的 retain 排序失效，
                # 故复制后重置为当前时间（stamp 仍记录上周期结束时刻）。
                try:
                    os.utime(str(dest), None)
                except OSError as e:
                    _logger.debug("prepare_new_cycle 操作失败: %s", e)
                archived = dest.name
                olds = sorted(adir.glob("tiandao_*.log"),
                              key=lambda p: p.stat().st_mtime, reverse=True)
                for old in olds[retain_archives:]:
                    try:
                        old.unlink()
                    except OSError as e:
                        _logger.debug("prepare_new_cycle 操作失败: %s", e)
        except OSError:
            archived = None
    if total_log.exists():
        try:
            total_log.write_text("", encoding="utf-8")
            cleaned["total"] = 1
        except OSError as e:
            _logger.debug("prepare_new_cycle 操作失败: %s", e)
    cleaned["archived"] = archived
    # 旧轮转备份清理（保留最近 retain_gz 个 .gz）
    try:
        gz_files = sorted(ld.glob("tiandao.log.*.gz"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in gz_files[retain_gz:]:
            old.unlink()
            cleaned["gz"] += 1
    except OSError as e:
        _logger.debug("prepare_new_cycle 操作失败: %s", e)

    report["cycle_cleanup"] = cleaned
    report["cycle_cleanup_note"] = "原始日志已建模并清理；health_report.json + health_history/ 保留"
    return report


def _print_report(r: dict):
    m = r["metrics"]
    c = r["completion"]
    print("=" * 56)
    print("日志活性健康报告  %s" % r["ts_human"])
    print("=" * 56)
    print(f"分日志模块   : {m['total_modules']}  (registry 基准 {m['registry_total']})")
    print(f"活跃模块     : {m['active_modules']}  激活率 {m['activation_rate']*100:.1f}%")
    print(f"空文件模块   : {m['empty_modules']}  空率 {m['empty_rate']*100:.1f}%")
    print(f"总日志行数   : {m['total_lines']}")
    print(f"高频模块({m['high_freq_count']}): {', '.join(m['high_freq_modules'][:6])}")
    if m["silent_modules"]:
        print(f"静默模块前20 : {', '.join(m['silent_modules'][:6])}")
    print("-" * 56)
    print(f"完成度指数   : {c['completion_index']*100:.1f}%  "
          f"(激活{c['core_chain_rate']*100:.0f}%核心链路 "
          f"{len(c['core_chain_active'])}/{c['core_chain_total']})")
    print(f"核心链路活性 : {', '.join(c['core_chain_active'][:8])}")
    print(f"报告已写入   : logs/health_report.json (+history 快照)")
    print(f"[口径] {c['methodology']}")


def main():
    parser = argparse.ArgumentParser(description="日志统计建模（P514）")
    parser.add_argument("--clean", action="store_true",
                        help="建模后清理空日志文件")
    args = parser.parse_args()
    sys.path.insert(0, str(_PROJECT / "src"))
    report = generate_report(clean_empty=args.clean)
    _print_report(report)


if __name__ == "__main__":
    main()
