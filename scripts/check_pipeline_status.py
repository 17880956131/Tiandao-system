"""管道台账守卫：resolved_pipelines（名字清单）与 pipeline_implementation_status（实现状态）必须一一对应。

背景（P1035 对账结论，2026-11-13）：
    module_integration.yaml 的 resolved_pipelines 是 27 条**名字清单**，其中没有一条被
    IntegrationOrchestrator 读成可执行管道（编排器读的是不存在的 `pipelines` 键，恒为 0）。
    真正在跑的是 src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py:249-263
    的 4 个硬编码线程（其中 3 条能对上台账名字，1 条 self_correction 根本没有名字）。
    "把声明当实现"是本轮"启动了但没作用"的根源，本守卫把两者钉死在提交闸门上。

检查项：
    R1 resolved_pipelines 每一项都在 pipeline_implementation_status 有登记（无漏登）
    R2 pipeline_implementation_status 每一项都在 resolved_pipelines 存在（无幽灵登记）
    R3 status 取值只能是 running / not_running
    R4 status=running 的 evidence 不得为空（禁止无证据声称在跑）
    R5 pipeline_undeclared_running 每项必须有 name 与 evidence（反向漂移必须留痕）

退出码：0 通过，1 违规（阻断提交）。

用法：
    python scripts/check_pipeline_status.py
    python scripts/check_pipeline_status.py --check-logs         # 巡检：缺 stage → WARN + exit 0
    python scripts/check_pipeline_status.py --check-logs-strict  # 严格：缺 stage → FAIL + exit 1
    无日志/日志过期两种场景，两个开关均 SKIP + exit 0。
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "systems" / "integration" / "module_integration.yaml"
RUNTIME_LOG = ROOT / "logs" / "tiandao.log"

VALID_STATUS = {"running", "not_running"}

# 台账名 → 日志 stage 名映射（P1035 §13/14/15 迁移后命名不一致，硬编码 4 条）
# 残留风险：daemon.py 增删线程时若不同步更新此表，日志校验会静默错配——已登记，非"不会漂移"
PIPELINE_TO_LOG_STAGE = {
    "concept_growth_loop": "concept_growth",
    "awakening_loop": "awakening",
    "consciousness_integrated": "consciousness_pipeline",
    # self_correction 在 undeclared_running 里，stage 名同名
}

EXPECTED_STAGES = set(PIPELINE_TO_LOG_STAGE.values()) | {"self_correction"}


def check_logs(window_min: int = 5) -> tuple[list[str], bool]:
    """检查运行态日志中各周期阶段是否真的有执行记录。
    返回 (输出行列表, 是否有缺失 stage)。无日志/过期一律 SKIP + 无缺失（不阻断）。
    """
    if not RUNTIME_LOG.exists():
        return [f"[SKIP] 日志校验: 运行日志不存在 {RUNTIME_LOG}，跳过"], False

    try:
        text = RUNTIME_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ["[SKIP] 日志校验: 读取日志失败，跳过"], False

    lines = text.splitlines()
    now = datetime.now()
    cutoff = now - timedelta(minutes=window_min)
    ts_re = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)")

    # 期望集合全部初始化为 False，命中才置 True——否则 missing 恒空（第一版缺陷，P1035 §29.7 已留痕）
    stage_found: dict[str, bool] = {s: False for s in EXPECTED_STAGES}
    for line in lines:
        m = ts_re.match(line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f")
        if ts < cutoff:
            continue
        for stage_name in EXPECTED_STAGES:
            if f"[P1035] {stage_name} 周期阶段执行" in line:
                stage_found[stage_name] = True

    if not any(stage_found.values()):
        return [f"[SKIP] 日志校验: {window_min}min 窗口内无任何 P1035 周期阶段执行行（可能停机/轮转/未启用），跳过"], False

    stages_repr = ", ".join(
        f"{k}={'✓' if v else '✗'}" for k, v in sorted(stage_found.items())
    )
    out = [f"[日志校验] 窗口 {window_min}min: {stages_repr}"]
    missing = [s for s, v in stage_found.items() if not v]
    if missing:
        out.append(f"[日志校验-WARN] 以下 stage 在窗口内无执行记录: {missing}（可能刚重启/单线程崩溃）")
    else:
        out.append("[日志校验-OK] 全部周期阶段均有运行态日志证据")
    return out, bool(missing)


def main() -> int:
    try:
        import yaml
    except ImportError:
        print("[SKIP] 缺少 PyYAML，本项跳过")
        return 0

    if not CONFIG.exists():
        print(f"[FAIL] 配置文件不存在: {CONFIG}")
        return 1

    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    declared = cfg.get("resolved_pipelines") or []
    if not isinstance(declared, list):
        print("[FAIL] resolved_pipelines 不是列表")
        return 1
    # 允许条目写成 dict（{name: ...}）以兼容将来扩展
    names = []
    for item in declared:
        if isinstance(item, str):
            names.append(item.strip())
        elif isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]).strip())
        else:
            print(f"[FAIL] resolved_pipelines 存在无法识别的条目: {item!r}")
            return 1

    status_map = cfg.get("pipeline_implementation_status")
    if not isinstance(status_map, dict) or not status_map:
        print("[FAIL] 缺少 pipeline_implementation_status 段（P1035 要求 27 条逐条登记）")
        return 1

    errors: list[str] = []

    dup = {n for n in names if names.count(n) > 1}
    if dup:
        errors.append(f"[R1] resolved_pipelines 存在重复条目: {sorted(dup)}")

    # R1 无漏登
    missing = [n for n in names if n not in status_map]
    if missing:
        errors.append(
            f"[R1] {len(missing)} 条管道未在 pipeline_implementation_status 登记: {missing}\n"
            f"     处置: 在 module_integration.yaml 该段补 status(running|not_running) + evidence"
        )

    # R2 无幽灵
    ghost = [k for k in status_map if k not in names]
    if ghost:
        errors.append(
            f"[R2] {len(ghost)} 条状态登记在 resolved_pipelines 中不存在: {ghost}\n"
            f"     处置: 删除该登记，或把管道名补进 resolved_pipelines"
        )

    # R3/R4 值合法 + running 必须有证据
    for name, rec in status_map.items():
        if not isinstance(rec, dict):
            errors.append(f"[R3] {name} 的登记不是映射（需 status + evidence）")
            continue
        st = rec.get("status")
        if st not in VALID_STATUS:
            errors.append(f"[R3] {name} 的 status={st!r} 非法，只能是 {sorted(VALID_STATUS)}")
        if st == "running" and not str(rec.get("evidence") or "").strip():
            errors.append(
                f"[R4] {name} 标了 running 但 evidence 为空——禁止无证据声称在跑"
            )

    # R5 反向清单格式
    undeclared = cfg.get("pipeline_undeclared_running") or []
    if not isinstance(undeclared, list):
        errors.append("[R5] pipeline_undeclared_running 不是列表")
    else:
        for item in undeclared:
            if not isinstance(item, dict) or not item.get("name") or not str(item.get("evidence") or "").strip():
                errors.append(f"[R5] pipeline_undeclared_running 条目缺 name/evidence: {item!r}")

    running = [k for k, v in status_map.items() if isinstance(v, dict) and v.get("status") == "running"]

    argv = sys.argv[1:]
    do_log_check = "--check-logs" in argv or "--check-logs-strict" in argv
    strict = "--check-logs-strict" in argv

    if errors:
        print("\n".join(errors))
        print(
            f"[FAIL] 管道台账不一致 | 声明 {len(names)} / 登记 {len(status_map)} / "
            f"running {len(running)} / 反向未登记 {len(undeclared)}"
        )
        if do_log_check:
            log_lines, has_missing = check_logs()
            for line in log_lines:
                print(line)
            if strict and has_missing:
                print("[日志校验-FAIL] 严格模式：存在缺失 stage，阻断")
                return 1
        return 1

    print(
        f"[OK] 管道台账一致 | 声明 {len(names)} 条 = 登记 {len(status_map)} 条 | "
        f"running {len(running)} 条 {running} | "
        f"not_running {len(status_map) - len(running)} 条 | "
        f"反向未登记 {len(undeclared)} 条"
    )
    if do_log_check:
        log_lines, has_missing = check_logs()
        for line in log_lines:
            print(line)
        if strict and has_missing:
            print("[日志校验-FAIL] 严格模式：存在缺失 stage，阻断")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
