# -*- coding: utf-8 -*-
"""
[P184] 历史回填：解析 logs/tiandao.log 全部 [P361] 组件级训练行，
输出结构化 CSV + 每组件 loss 统计。

用法（项目根目录）：
    .venv\\Scripts\\python.exe scripts\\backfill_train_component_loss.py

输出：
    data/audit/train_component_loss_backfill_20261116.csv
    （stdout 打印每组件统计表）
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from datetime import datetime

# 项目根（本脚本在 scripts/ 下，上一级即根）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_LOG_PATH = os.path.join(_ROOT, "logs", "tiandao.log")
_OUT_DIR = os.path.join(_ROOT, "data", "audit")
_OUT_CSV = os.path.join(_OUT_DIR, "train_component_loss_backfill_20261116.csv")

# 行格式：
# 2026-11-16 12:36:29.370 [INFO] [PID:39896] ...: [P361] 组件 vision_encoder 训练成功, loss=0.0338 run_id=R0010
# 2026-11-16 12:36:29.370 [INFO] [PID:39896] ...: [P361] 组件 neuro_align 跳过训练(无配对数据), loss=0.0000 run_id=R0010
_RE_LINE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+\[\w+\].*?"
    r"\[P361\]\s+组件\s+(\S+?)\s+"
    r"(训练成功|跳过训练|训练失败)"
    r"(?:\(([^)]*)\))?"  # 跳过原因（可选）
    r".*?loss=([0-9eE+\-.]+)"
    r".*?run_id=(\S+?)"
    r"(?:\s|$)"
)


def parse_log() -> list[dict]:
    rows = []
    with open(_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            m = _RE_LINE.search(line)
            if not m:
                continue
            ts_str, comp, action, skip_reason, loss_str, run_id = m.groups()
            # 归一化 status
            if action == "训练成功":
                status = "success"
            elif action == "跳过训练":
                status = "skip"
            elif action == "训练失败":
                status = "fail"
            else:
                status = "unknown"
            try:
                loss = float(loss_str)
            except ValueError:
                loss = 0.0
            rows.append({
                "ts": ts_str.strip(),
                "component": comp,
                "status": status,
                "skip_reason": skip_reason or "",
                "loss": loss,
                "run_id": run_id,
            })
    return rows


def write_csv(rows: list[dict]) -> None:
    os.makedirs(_OUT_DIR, exist_ok=True)
    # UTF-8 无 BOM
    with open(_OUT_CSV, "w", encoding="utf-8", newline="") as f:
        f.write("ts,component,status,skip_reason,loss,run_id\n")
        for r in rows:
            f.write(f"{r['ts']},{r['component']},{r['status']},"
                    f"{r['skip_reason']},{r['loss']:.8f},{r['run_id']}\n")


def print_stats(rows: list[dict]) -> None:
    by_comp: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_comp[r["component"]].append(r)

    print(f"\n总行数: {len(rows)}")
    print(f"输出 CSV: {_OUT_CSV}")
    print()
    print(f"{'组件':<32} {'次数':>5} {'成功':>5} {'跳过':>5} {'非零loss':>8} "
          f"{'loss最小':>10} {'loss最大':>10} {'首次loss':>10} {'末次loss':>10}")
    print("-" * 120)

    # 按 run_id 分组走势
    run_trend: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for comp in sorted(by_comp.keys()):
        items = by_comp[comp]
        total = len(items)
        succ = sum(1 for x in items if x["status"] == "success")
        skip = sum(1 for x in items if x["status"] == "skip")
        nonzero = sum(1 for x in items if x["loss"] != 0.0)
        losses = [x["loss"] for x in items]
        loss_min = min(losses) if losses else 0.0
        loss_max = max(losses) if losses else 0.0
        first_loss = losses[0] if losses else 0.0
        last_loss = losses[-1] if losses else 0.0
        print(f"{comp:<32} {total:>5} {succ:>5} {skip:>5} {nonzero:>8} "
              f"{loss_min:>10.6f} {loss_max:>10.6f} {first_loss:>10.6f} {last_loss:>10.6f}")

        # 按 run_id 分组
        for x in items:
            run_trend[x["run_id"]][comp].append(x["loss"])

    print()
    print("=== 按 run_id 分组走势（每组件首值→末值）===")
    for rid in sorted(run_trend.keys()):
        print(f"\nrun_id={rid}:")
        for comp in sorted(run_trend[rid].keys()):
            vals = run_trend[rid][comp]
            print(f"  {comp:<32} n={len(vals):>3}  first={vals[0]:.6f}  last={vals[-1]:.6f}  "
                  f"min={min(vals):.6f}  max={max(vals):.6f}")


def main() -> int:
    if not os.path.exists(_LOG_PATH):
        print(f"ERROR: 日志不存在: {_LOG_PATH}", file=sys.stderr)
        return 1
    rows = parse_log()
    write_csv(rows)
    print_stats(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
