# -*- coding: utf-8 -*-
"""表示几何体检：基线快照 + 重跑对比（P660 体检基线快照化 / P297 工具链复用）。

一条命令重跑体检并对比基线，量化"基因定型 → 表型"表示是否向结构化演化。

用法（项目根目录下）：
  # 1) 固化基线：把当前 tmp/geometry_report.csv 中 status=ok 的行写入基线文件
  $env:CUDA_VISIBLE_DEVICES=''; .\.venv\Scripts\python.exe scripts\geometry_compare.py --snapshot

  # 2) 重跑体检 + 对比基线（一条命令）
  $env:CUDA_VISIBLE_DEVICES=''; .\.venv\Scripts\python.exe scripts\geometry_compare.py

  # 3) 自测：当前报告对自身 diff，断言 ΔE=ΔC=0（幂等性自检，不重跑重型诊断）
  $env:CUDA_VISIBLE_DEVICES=''; .\.venv\Scripts\python.exe scripts\geometry_compare.py --self-test

机制（P145/P363/P382）：
  - 重跑 = subprocess 调 scripts/geometry_diagnose.py（P665 正式化 runner，固定种子 20261012），
    其覆盖写 tmp/geometry_report.csv；本脚本不另起训练器/优化器/backward。
  - 基线路径从 unified_training.yaml → geometry_baseline.baseline_path 读取，
    再过 path_canon.canonicalize()（P382 数据路径不硬编码）。
  - diff 以 component 名为键（ok 行内组件名唯一；four_head_language_model 仅专用路径那条 ok）。
  - 判读边界：曲率下降=路径更平滑（论文口径 flatter is better 方向）；熵为双刃剑不判优劣；
    "平滑即类脑"为假说应用，非 fMRI 实证。

产物：
  - 终端摘要 + tmp/geometry_compare_out.txt（对比报告落地）。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # 与 runner 一致，CPU 诊断无副作用

from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402

REPORT_CSV = ROOT / "tmp" / "geometry_report.csv"
COMPARE_OUT = ROOT / "tmp" / "geometry_compare_out.txt"
DIAG_RUNNER = ROOT / "scripts" / "geometry_diagnose.py"  # P665 正式化（原 tmp/representation_geometry_diag.py）

FIELDS = ["component", "region", "layer", "mode", "entropy", "entropy_std",
          "curvature", "curvature_std", "shape", "method", "status", "reason"]

JUDGEMENT_LINES = [
    "判读方向（边界声明）：",
    "  · 曲率 ΔC<0（下降）→ 表示路径更平滑，论文口径 flatter is better 方向；",
    "    注意：也可能是秩退化/塌缩，须与熵交叉看（熵同步过低才警惕塌缩）。",
    "  · 曲率 ΔC>0（上升）→ 路径更曲折/振荡，样本间跳变加剧。",
    "  · 熵 ΔE 为双刃剑，不简单判优劣：",
    "      ΔE>0 = 分布更均匀（信息承载更广），但过高也可能是未学到结构的随机噪声；",
    "      ΔE<0 = 更集中/更特化，但过低（<0.05）是秩退化塌缩。",
    "  · '平滑即类脑'为假说应用，非 fMRI 实证；本对比仅刻画模型内部表示几何，",
    "    用于观察训练前后表示是否向结构化演化，不构成优劣证明。",
    "  · 训练条件未成熟前重跑，随机初始化权重的抖动属正常；",
    "    本机制服务于'基因定型后 → 表型演化'的纵向量化。",
]


# ---------------------------------------------------------------------------
# 配置 / IO
# ---------------------------------------------------------------------------
def load_cfg() -> dict:
    """从 unified_training.yaml → geometry_baseline 段读配置，路径过 path_canon。"""
    uni = load_yaml_config("unified_training", required=False) or {}
    gb = uni.get("geometry_baseline", {}) or {}
    raw = gb.get("baseline_path", "data/state/geometry_baseline.csv")
    rel = path_canon.canonicalize(raw)
    return {
        "baseline_rel": rel,
        "baseline_path": ROOT / rel,
        "compare_enabled": bool(gb.get("compare_enabled", True)),
    }


def read_ok_rows(csv_path: Path) -> list:
    """读 CSV 中 status=ok 的行；文件不存在返回空列表。"""
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok":
                rows.append(r)
    return rows


def fnum(s):
    """CSV 字符串 → float；'' / 非法 → None；'nan' → float('nan')。"""
    if s is None:
        return None
    s = str(s).strip()
    if s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v  # 可能是 nan


def delta_of(base, new):
    """new - base；两侧任一 None → None；nan==nan → 0.0；单边 nan → None。"""
    if base is None or new is None:
        return None
    if math.isnan(base) and math.isnan(new):
        return 0.0
    if math.isnan(base) or math.isnan(new):
        return None
    return new - base


def pct_of(delta, base):
    if delta is None or base is None:
        return "n/a"
    if isinstance(base, float) and math.isnan(base):
        return "基=nan"
    if base == 0:
        return "基=0"
    return "%+.2f%%" % (delta / abs(base) * 100.0)


def fmt_num(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    return f"{v:.4f}"


# ---------------------------------------------------------------------------
# diff 纯逻辑
# ---------------------------------------------------------------------------
def diff_reports(base_rows: list, new_rows: list) -> dict:
    """以 component 名为键 diff。返回 common/added/removed。"""
    base = {r["component"]: r for r in base_rows}
    new = {r["component"]: r for r in new_rows}
    common = []
    removed = []
    for c, br in base.items():
        if c not in new:
            removed.append(br)
            continue
        nr = new[c]
        be, ne = fnum(br["entropy"]), fnum(nr["entropy"])
        bc, nc = fnum(br["curvature"]), fnum(nr["curvature"])
        common.append({
            "component": c,
            "mode": nr.get("mode") or br.get("mode"),
            "base_ent": be, "new_ent": ne, "dE": delta_of(be, ne),
            "base_curv": bc, "new_curv": nc, "dC": delta_of(bc, nc),
        })
    added = [new[c] for c in new if c not in base]
    common.sort(key=lambda x: x["component"])
    added.sort(key=lambda r: r["component"])
    removed.sort(key=lambda r: r["component"])
    return {"common": common, "added": added, "removed": removed}


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def cmd_snapshot(cfg: dict) -> int:
    """把当前 REPORT_CSV 的 ok 行固化为基线。"""
    rows = read_ok_rows(REPORT_CSV)
    if not rows:
        print(f"[ERROR] {REPORT_CSV} 无 status=ok 行，先跑诊断：")
        print(f"        $env:CUDA_VISIBLE_DEVICES=''; .\\.venv\\Scripts\\python.exe scripts\\geometry_diagnose.py")
        return 1
    bp = cfg["baseline_path"]
    bp.parent.mkdir(parents=True, exist_ok=True)
    with open(bp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"[snapshot] 已固化 {len(rows)} 个 ok 组件 → {bp}")
    print(f"           （配置路径：{cfg['baseline_rel']}；git 跟踪状态见交付说明——data/state/ 被 .gitignore 忽略，仅本地持久化）")
    return 0


def rerun_diag() -> int:
    """subprocess 重跑诊断 runner（继承终端输出，幂等种子）。返回退出码。"""
    print("[rerun] 重跑表示几何诊断（固定种子 20261012）...\n" + "-" * 70)
    proc = subprocess.run(
        [sys.executable, str(DIAG_RUNNER)],
        cwd=str(ROOT),
    )
    print("-" * 70)
    return proc.returncode


def render_compare(d: dict) -> list:
    """把 diff 渲染成文本行列表（终端与文件共用）。"""
    lines = []
    lines.append("=" * 78)
    lines.append("表示几何 基线对比报告")
    lines.append("=" * 78)
    lines.append(f"{'component':<32}{'mode':<12}{'ΔE':>10}{'ΔE%':>10}{'ΔC':>10}{'ΔC%':>10}")
    lines.append("-" * 78)
    for c in d["common"]:
        de = c["dE"]; dc = c["dC"]
        lines.append(
            f"{c['component']:<32}{c['mode']:<12}"
            f"{('%+.4f' % de) if de is not None else 'n/a':>10}"
            f"{pct_of(de, c['base_ent']):>10}"
            f"{('%+.4f' % dc) if dc is not None else 'n/a':>10}"
            f"{pct_of(dc, c['base_curv']):>10}"
        )
    lines.append("-" * 78)
    lines.append(f"共有可对比组件：{len(d['common'])}")
    if d["added"]:
        lines.append(f"\n[新出现组件]（{len(d['added'])}，基线中无）：")
        for r in d["added"]:
            lines.append(f"  + {r['component']:<30} ent={fmt_num(fnum(r['entropy'])):<8} curv={fmt_num(fnum(r['curvature'])):<8} {r.get('mode','')}")
    else:
        lines.append("\n[新出现组件] 无")
    if d["removed"]:
        lines.append(f"\n[消失组件]（{len(d['removed'])}，新报告中无）：")
        for r in d["removed"]:
            lines.append(f"  - {r['component']:<30} ent={fmt_num(fnum(r['entropy'])):<8} curv={fmt_num(fnum(r['curvature'])):<8} {r.get('mode','')}")
    else:
        lines.append("[消失组件] 无")
    lines.append("")
    lines.extend(JUDGEMENT_LINES)
    return lines


def cmd_compare(cfg: dict, do_rerun: bool) -> int:
    bp = cfg["baseline_path"]
    if not bp.exists():
        print(f"[ERROR] 基线不存在：{bp}")
        print("        先固化基线：python scripts/geometry_compare.py --snapshot")
        return 2
    if not cfg["compare_enabled"]:
        print("[skip] geometry_baseline.compare_enabled=false")
        return 0

    if do_rerun:
        rc = rerun_diag()
        if rc != 0:
            print(f"[ERROR] 诊断 runner 退出码={rc}，对比中止。")
            return rc
    new_rows = read_ok_rows(REPORT_CSV)
    base_rows = read_ok_rows(bp)
    if not new_rows:
        print(f"[ERROR] 新报告无 ok 行：{REPORT_CSV}")
        return 1
    d = diff_reports(base_rows, new_rows)
    lines = render_compare(d)
    text = "\n".join(lines)
    print("\n" + text)
    COMPARE_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(COMPARE_OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[out] 对比报告已写入 {COMPARE_OUT}")
    return 0


def cmd_self_test() -> int:
    """当前报告对自身 diff，断言 ΔE=ΔC=0、无新增/消失（幂等自检）。"""
    rows = read_ok_rows(REPORT_CSV)
    if not rows:
        print(f"[ERROR] {REPORT_CSV} 无 ok 行，无法自测。")
        return 1
    d = diff_reports(rows, rows)  # 基线=新报告本身
    assert not d["added"], f"自测出现新增组件：{[r['component'] for r in d['added']]}"
    assert not d["removed"], f"自测出现消失组件：{[r['component'] for r in d['removed']]}"
    n_bad = 0
    for c in d["common"]:
        if c["dE"] is None or abs(c["dE"]) > 1e-9:
            print(f"  [FAIL] {c['component']} ΔE={c['dE']}")
            n_bad += 1
        if c["dC"] is None or abs(c["dC"]) > 1e-9:
            print(f"  [FAIL] {c['component']} ΔC={c['dC']}")
            n_bad += 1
    if n_bad:
        print(f"[SELF-TEST FAIL] {len(d['common'])} 组件中 {n_bad} 项 Δ≠0")
        return 1
    print(f"[SELF-TEST PASS] {len(d['common'])} 个组件 ΔE=ΔC=0，无新增/消失，diff 逻辑幂等自洽。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="表示几何体检基线快照 + 重跑对比")
    ap.add_argument("--snapshot", action="store_true", help="把当前报告固化为基线")
    ap.add_argument("--self-test", action="store_true", help="报告对自身 diff，断言 Δ=0")
    ap.add_argument("--no-rerun", action="store_true", help="对比但不重跑诊断（用现有报告 CSV）")
    args = ap.parse_args()

    cfg = load_cfg()
    if args.snapshot:
        return cmd_snapshot(cfg)
    if args.self_test:
        return cmd_self_test()
    return cmd_compare(cfg, do_rerun=not args.no_rerun)


if __name__ == "__main__":
    sys.exit(main())
