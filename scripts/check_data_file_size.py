# -*- coding: utf-8 -*-
"""data/ 数据文件大小门禁（防复发门禁 3）

落地"data/ 单文件 ≤ 500MB"硬约束（P290 既有规则，推广到 data/ 全部文件）。

扫描 data/ 目录，报告单文件 > 500MB 的违规文件：
  - 历史存量违规以"基线快照"冻结（仅告警不阻断）
  - 只有"新增"违规才阻断（exit 1）

执行：
    python scripts/check_data_file_size.py
    python scripts/check_data_file_size.py --ci
    python scripts/check_data_file_size.py --update-baseline   # 冻结当前存量
    python scripts/check_data_file_size.py --report-json data/tmp/data_file_size.json

参考：
    - .trae/rules/project_rules.md 规则 39
    - scripts/check_layer_taxonomy.py（门禁 1）/ check_trainable_contract.py（门禁 2）
    - src/common/L2_0_tools/modeling/checkpoint/file_chunker.py（通用分片工具）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOT = PROJECT_ROOT / "data"
BASELINE_FILE = PROJECT_ROOT / "scripts" / "data_file_size_baseline.json"

# 硬约束：单文件上限（MB）。与 P290 / WeightSharder 默认 max_chunk_mb 一致。
MAX_FILE_MB = 500.0
_BUDGET_BYTES = int(MAX_FILE_MB * 1024 * 1024)


def scan_oversized(root: Path) -> dict:
    """扫描目录下所有 > MAX_FILE_MB 的普通文件，返回 {相对路径: size_mb}。

    跳过 .chunks/ 分片目录内部块（分片本身已 ≤ 500MB）。
    """
    result: dict = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.endswith(".chunks")]
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(full)
            except OSError:
                continue
            if sz > _BUDGET_BYTES:
                rel = os.path.relpath(full, PROJECT_ROOT)
                result[rel] = round(sz / (1024.0 * 1024.0), 2)
    return dict(sorted(result.items(), key=lambda kv: -kv[1]))


def load_baseline() -> dict:
    if not BASELINE_FILE.exists():
        return {"version": 1, "frozen": []}
    try:
        return json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "frozen": []}


def save_baseline(frozen: list) -> None:
    BASELINE_FILE.write_text(
        json.dumps({"version": 1, "frozen": sorted(frozen)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="data/ 数据文件大小门禁（单文件 ≤ 500MB）")
    ap.add_argument("--ci", action="store_true", help="严格模式：基线存量违规也视为失败")
    ap.add_argument("--update-baseline", action="store_true",
                    help="存量治理：冻结当前全部违规进基线")
    ap.add_argument("--report-json", default=None, help="输出 JSON 报告路径")
    args = ap.parse_args(argv)

    current = scan_oversized(SCAN_ROOT)
    baseline = load_baseline()
    frozen = set(baseline.get("frozen", []))

    if args.update_baseline:
        save_baseline(list(current.keys()))
        print(f"[data-size] 基线已更新：冻结 {len(current)} 个存量违规文件")
        return 0

    new_violations = {k: v for k, v in current.items() if k not in frozen}
    existing_violations = {k: v for k, v in current.items() if k in frozen}

    lines = []
    lines.append(f"data/ 单文件 ≤ {MAX_FILE_MB:.0f}MB 门禁")
    lines.append(f"  当前超限文件: {len(current)} 个"
                 f"（新增 {len(new_violations)} / 存量 {len(existing_violations)}）")

    if existing_violations:
        lines.append("  ── 存量违规（基线冻结，仅告警）──")
        for rel, mb in existing_violations.items():
            lines.append(f"    [存量] {rel}  ({mb:.1f} MB)")

    if new_violations:
        lines.append("  ── 新增违规（阻断）──")
        for rel, mb in new_violations.items():
            lines.append(f"    [新增] {rel}  ({mb:.1f} MB)")

    report = "\n".join(lines)
    print(report)

    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "max_mb": MAX_FILE_MB,
            "total_violations": len(current),
            "new_violations": new_violations,
            "existing_violations": existing_violations,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告: {out}")

    # 阻断判定：新增违规必阻断；--ci 严格模式下存量也阻断
    if new_violations:
        return 1
    if args.ci and existing_violations:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
