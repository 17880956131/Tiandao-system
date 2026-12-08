# -*- coding: utf-8 -*-
"""
scripts/collect_effectiveness_evidence.py —— 活性链第七层「有效」运行时证据通道生成器

【为什么独立于 refresh_activity_layers.py】
  规则 v3.8 活性链为七层：注册→编排→接线→装配→消费→活着→**有效**。
  refresh_activity_layers.py 只做静态证据扫描，其 docstring 明确「有效」层无法静态扫描，
  必须由运行时目标指标前后对比真实改善给出证据。本脚本即该运行时证据通道：
  读取真实训练落盘的 loss 追踪，按 run 内部做前后对比、跨 run 做一致性裁决，
  **不修改静态六层生成器，不混入静态产物**。

【口径（fail-closed，禁止以有输出/有梯度/有日志冒充有效）】
  1. 按 (run_id, component) 分组，仅在同一 run 内按 step 排序，
     取首 20% 步均值 first 与末 20% 步均值 last，rel=(last-first)/|first|；
     first≈0（零基准）或单 run 步数<4 的样本跳过，不硬算。
  2. 单 run 判定：rel<-0.05 下降，rel>+0.05 上升，其余 flat。
  3. 跨 run 一致性（有效必须方向一致，而非平均下降）：
     ≥70% 个 run 下降 → effective；≥70% 上升 → regressing；否则 inconclusive。
  4. 置信度按 run 数：>=5 high，2–4 medium，1 low（n=1 一律 low，不据此下强结论）。
  5. 附 grad_ok=False 占比作为风险列；不替代有效性裁决。

【硬约束】
  只读 data/audit/train_component_loss_trace.csv（真实运行产物，缺失则报错退出，不造数据）。
  只写：
    - configs/model/effectiveness_evidence.yaml（第七层证据）
    - data/audit/effectiveness_evidence.csv（明细）
  零模拟、零删文件、不改其他配置/代码。
"""
import os, sys, csv, collections, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import yaml

SRC = "data/audit/train_component_loss_trace.csv"
WINDOW = 0.2          # 首/末窗比例
THRESH = 0.05         # 单 run 升降阈值
CONSIST = 0.70        # 跨 run 一致性阈值
EPS = 1e-12


def load_rows():
    if not os.path.exists(SRC):
        sys.exit(f"[effectiveness] 真实证据缺失：{SRC} 不存在，fail-closed 不产出推断。")
    out = []
    for r in csv.DictReader(open(SRC, encoding="utf-8")):
        try:
            out.append((r["run_id"], r["component"], int(r["step"]),
                        float(r["loss"]), r.get("grad_ok") == "True"))
        except (ValueError, KeyError):
            continue
    return out


def confidence(n_runs):
    return "high" if n_runs >= 5 else "medium" if n_runs >= 2 else "low"


def main():
    rows = load_rows()
    groups = collections.defaultdict(list)
    grad_fail = collections.defaultdict(lambda: [0, 0])
    for run, comp, step, loss, grad_ok in rows:
        groups[(run, comp)].append((step, loss))
        gf = grad_fail[comp]
        gf[1] += 1
        if not grad_ok:
            gf[0] += 1

    per_comp = collections.defaultdict(list)
    for (run, comp), seq in groups.items():
        seq.sort()
        losses = [x[1] for x in seq]
        if len(losses) < 4:
            continue
        k = max(1, int(len(losses) * WINDOW))
        first = statistics.mean(losses[:k])
        last = statistics.mean(losses[-k:])
        if abs(first) < EPS:
            continue
        per_comp[comp].append((last - first) / abs(first))

    results = []
    for comp in sorted(per_comp):
        dels = per_comp[comp]
        n = len(dels)
        down = sum(1 for d in dels if d < -THRESH)
        up = sum(1 for d in dels if d > THRESH)
        med = statistics.median(dels)
        if down / n >= CONSIST:
            verdict = "effective"
        elif up / n >= CONSIST:
            verdict = "regressing"
        else:
            verdict = "inconclusive"
        gfail = grad_fail[comp]
        results.append({
            "component": comp,
            "verdict": verdict,
            "confidence": confidence(n),
            "runs": n,
            "runs_down": down,
            "runs_up": up,
            "median_rel_delta": round(med, 4),
            "grad_fail_pct": round(gfail[0] / gfail[1] * 100, 2),
        })

    counts = collections.Counter(r["verdict"] for r in results)
    doc = {
        "_meta": {
            "title": "天道系统 活性链第七层「有效」运行时证据",
            "layer": "effective（运行时证据，非静态扫描）",
            "generated_by": "scripts/collect_effectiveness_evidence.py",
            "source": SRC,
            "method": "run 内首末20%窗对比，跨 run ≥70% 方向一致才裁决；零基准/样本不足 fail-closed",
            "verdict_enum": ["effective", "regressing", "inconclusive"],
            "confidence_enum": ["high", "medium", "low"],
            "note": "本证据仅来自真实运行落盘数据；inconclusive 表示方向不一致，禁止改写为有效。",
            "counts": dict(counts),
            "total_components": len(results),
        },
        "evidence": results,
    }

    yaml_path = "configs/model/effectiveness_evidence.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("# 活性链第七层「有效」运行时证据——由 collect_effectiveness_evidence.py 生成（只读真实数据）\n")
        f.write(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=140))

    csv_path = "data/audit/effectiveness_evidence.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["component", "verdict", "confidence", "runs", "runs_down",
                    "runs_up", "median_rel_delta", "grad_fail_pct"])
        for r in results:
            w.writerow([r["component"], r["verdict"], r["confidence"], r["runs"],
                        r["runs_down"], r["runs_up"], r["median_rel_delta"],
                        r["grad_fail_pct"]])

    print(f"[effectiveness] components={len(results)} counts={dict(counts)}")
    print(f"[effectiveness] wrote {yaml_path}")
    print(f"[effectiveness] wrote {csv_path}")
    for r in results:
        print(f"  {r['component']:32s} {r['verdict']:12s} {r['confidence']:6s} "
              f"runs={r['runs']:2d} med={r['median_rel_delta']:+.3f}")


if __name__ == "__main__":
    main()
