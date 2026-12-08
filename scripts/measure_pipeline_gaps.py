"""运行态管道间隔量测：按负载分档，只在同一档内比较（P1035 §26）。

为什么需要这个工具（P1035 §21 的教训，2026-11-14）：
    §21 用「优化前 avg 1328ms vs 优化后 1433ms」直接下结论「优化无收益」，但同一窗口里
    三条未改动的泵也一致慢了 8-10%——整机负载不同，两个数字根本不可比。
    单窗口数字不能当判据：**必须先证明两个测量窗口处于同一负载档，比较才成立**。

设计要点：
    1. 纯日志分析：不改服务、不重启、不占端口，零运行成本；
    2. 负载代理：同一时间桶内，非目标 stage 的 gap 中位数越大 = 该桶负载越重；
    3. **分档阈值必须由参与比较的全部窗口共同决定**（本工具第一版的缺陷就在此处：
       每个窗口各自算 p33/p66，两个窗口都退化到 MID，跨档差异被各自的归一化抹平，
       于是把"轻载 560ms vs 重载 700ms"错判成"同档 +20%"——正是 §21 那种误判的翻版）；
    4. 同档比较：目标 stage 的指标只在同档内与 baseline 对比；跨档一律不给结论。

用法：
    # 单进程概览（含三档拆分）
    python scripts/measure_pipeline_gaps.py --pid 55192

    # 跨进程对比（仅在负载同档处给结论）
    python scripts/measure_pipeline_gaps.py --pid 55192 --baseline 52480 \
        --stage consciousness_pipeline

    # 指定日志文件与时间桶
    python scripts/measure_pipeline_gaps.py --pid 55192 --bucket-s 60

退出码：0 正常输出；2 无可用样本；3 对比无同档可比（INCONCLUSIVE）。
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "logs" / "tiandao.log"

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})")
PID_RE = re.compile(r"\[PID:(\d+)\]")

LOAD_LEVELS = ("LIGHT", "MID", "HEAVY")
MIN_SAMPLES_PER_LEVEL = 10


def parse_ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")


def collect(path: Path, pid: Optional[str]) -> Tuple[Dict[str, List[datetime]], List[datetime]]:
    stages: Dict[str, List[datetime]] = defaultdict(list)
    all_ts: List[datetime] = []
    if not path.exists():
        return stages, all_ts
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "周期阶段执行" not in line:
                continue
            if pid:
                m = PID_RE.search(line)
                if not m or m.group(1) != str(pid):
                    continue
            seg = line.split("[P1035]", 1)
            if len(seg) < 2:
                continue
            name = seg[1].strip().split(" ", 1)[0]
            t = TS_RE.match(line)
            if not t:
                continue
            ts = parse_ts(t.group(1))
            stages[name].append(ts)
            all_ts.append(ts)
    for k in stages:
        stages[k].sort()
    all_ts.sort()
    return stages, all_ts


def gaps(ts_list: List[datetime]) -> List[float]:
    if len(ts_list) < 2:
        return []
    return [(ts_list[i] - ts_list[i - 1]).total_seconds() * 1000.0
            for i in range(1, len(ts_list))]


def pct(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(len(s) * q)))]


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    return {"n": len(values), "avg": sum(values) / len(values), "min": min(values),
            "p50": pct(values, 0.5), "p95": pct(values, 0.95), "max": max(values)}


def window_proxy(stages: Dict[str, List[datetime]], all_ts: List[datetime],
                 target: str, bucket_s: int) -> Tuple[datetime, Dict[int, float]]:
    """每桶负载代理 = 该桶内所有非目标 stage 的 gap 中位数（ms）。

    用中位数不用均值：单次异常长 gap（GC/换页）不该把一个桶判成重载。
    """
    t0 = all_ts[0]
    per_bucket: Dict[int, List[float]] = defaultdict(list)
    for name, ts_list in stages.items():
        if name == target:
            continue
        g = gaps(ts_list)
        for i, ts in enumerate(ts_list[1:], start=1):
            per_bucket[int((ts - t0).total_seconds() // bucket_s)].append(g[i - 1])
    return t0, {i: pct(v, 0.5) for i, v in per_bucket.items() if v}


def load_bands(values: List[float]) -> Tuple[float, float]:
    """把 proxy 值域三等分给出 LIGHT/HEAVY 边界。

    刻意不用「各自窗口的 p33/p66」：那样两个窗口会各自归一化，跨档差异被抹平
    （见模块 docstring 第 3 条）。这里用**合并后的值域**三等分：
        v < min + span/3          → LIGHT
        v > min + 2·span/3        → HEAVY
        其余                       → MID
    值域退化（span≈0）时边界重合，区分度为 0，调用方必须告警而不是下结论。
    """
    if not values:
        return float("nan"), float("nan")
    mn, mx = min(values), max(values)
    if mx <= mn:
        return mn, mn
    span = mx - mn
    return mn + span / 3.0, mn + 2.0 * span / 3.0


def discrimination(lo: float, hi: float) -> float:
    """区分度 = (HEAVY边界 − LIGHT边界) / 中点。低于 5% 视为无区分力。"""
    mid = (lo + hi) / 2.0
    if not (mid > 0):
        return 0.0
    return (hi - lo) / mid


def classify(proxy: float, lo: float, hi: float) -> str:
    if proxy < lo:
        return "LIGHT"
    if proxy > hi:
        return "HEAVY"
    return "MID"


def split_by_level(stages: Dict[str, List[datetime]], t0: datetime, proxy: Dict[int, float],
                   target: str, bucket_s: int, lo: float, hi: float) -> Dict[str, List[float]]:
    by_level: Dict[str, List[float]] = defaultdict(list)
    ts_list = stages.get(target, [])
    g = gaps(ts_list)
    for i, ts in enumerate(ts_list[1:], start=1):
        idx = int((ts - t0).total_seconds() // bucket_s)
        lvl = classify(proxy[idx], lo, hi) if idx in proxy else "UNKNOWN"
        by_level[lvl].append(g[i - 1])
    return dict(by_level)


def fmt_row(label: str, s: Dict[str, float]) -> str:
    if not s:
        return f"  {label:<12} (无样本)"
    return (f"  {label:<12} n={s['n']:>5} avg={s['avg']:>8.1f}ms min={s['min']:>7.1f} "
            f"p50={s['p50']:>7.1f} p95={s['p95']:>7.1f} max={s['max']:>8.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="按负载分档量测管道间隔（P1035 §26）")
    ap.add_argument("--log", default=str(DEFAULT_LOG), help="日志路径")
    ap.add_argument("--pid", required=True, help="目标进程 PID（日志行 [PID:n]）")
    ap.add_argument("--baseline", default=None, help="对比基线 PID")
    ap.add_argument("--stage", default="consciousness_pipeline", help="目标 stage")
    ap.add_argument("--bucket-s", type=int, default=60, help="负载分桶秒数（默认 60）")
    args = ap.parse_args()

    path = Path(args.log)
    cur_stages, cur_ts = collect(path, args.pid)
    if not cur_ts:
        print(f"[FAIL] 日志 {path} 中找不到 PID={args.pid} 的周期阶段执行行（不做假结论）")
        return 2
    cur_t0, cur_proxy = window_proxy(cur_stages, cur_ts, args.stage, args.bucket_s)

    all_proxy_values = list(cur_proxy.values())
    base_info = None
    if args.baseline:
        b_stages, b_ts = collect(path, args.baseline)
        if not b_ts:
            print(f"[FAIL] 日志中找不到基线 PID={args.baseline}（已轮转？用 --log 指定归档文件）")
            return 2
        b_t0, b_proxy = window_proxy(b_stages, b_ts, args.stage, args.bucket_s)
        all_proxy_values += list(b_proxy.values())
        base_info = (b_stages, b_ts, b_t0, b_proxy)

    lo, hi = load_bands(all_proxy_values)
    disc = discrimination(lo, hi)

    span_s = (cur_ts[-1] - cur_ts[0]).total_seconds()
    print(f"== PID {args.pid} | 窗口 {cur_ts[0]:%H:%M:%S} → {cur_ts[-1]:%H:%M:%S} "
          f"| 跨度 {span_s:.0f}s | 分桶 {args.bucket_s}s ==")
    print(f"  负载分档边界（{'合并两窗口' if base_info else '本窗口'}的值域三等分）："
          f"LIGHT<{lo:.0f}ms / HEAVY>{hi:.0f}ms  （区分度 {disc * 100:.1f}%）")
    for name, ts_list in cur_stages.items():
        mark = "  <<< 目标" if name == args.stage else ""
        print(fmt_row(name, summarize(gaps(ts_list))) + mark)

    cur_levels = split_by_level(cur_stages, cur_t0, cur_proxy, args.stage, args.bucket_s, lo, hi)
    print(f"\n== 目标 [{args.stage}] 按负载档拆分 ==")
    for lv in LOAD_LEVELS + ("UNKNOWN",):
        if lv in cur_levels:
            print(fmt_row(lv, summarize(cur_levels[lv])))

    if disc < 0.05:
        print("\n  [WARN] 负载分档无区分力：负载代理值挤在一起（旁路泵本身已稳定），")
        print("         三档切分等于切噪声。此处「三档数值接近」不能解释为「负载不敏感」，")
        print("         只能解释为「本窗口没有可分辨的负载差异」。")

    if not base_info:
        return 0

    b_stages, b_ts, b_t0, b_proxy = base_info
    base_levels = split_by_level(b_stages, b_t0, b_proxy, args.stage, args.bucket_s, lo, hi)
    print(f"\n== 同档对比：{args.pid} vs 基线 {args.baseline} ==")
    compared = 0
    for lv in LOAD_LEVELS:
        a, b = cur_levels.get(lv), base_levels.get(lv)
        n_a = a if a else []
        n_b = b if b else []
        if len(n_a) < MIN_SAMPLES_PER_LEVEL or len(n_b) < MIN_SAMPLES_PER_LEVEL:
            print(f"  {lv:<6} 样本不足（当前 n={len(n_a)} / 基线 n={len(n_b)}）→ 不给结论")
            continue
        sa, sb = summarize(n_a), summarize(n_b)
        delta = (sb["avg"] - sa["avg"]) / sb["avg"] * 100.0
        compared += 1
        print(f"  {lv:<6} 基线 avg={sb['avg']:.1f}ms → 当前 avg={sa['avg']:.1f}ms "
              f"（{delta:+.1f}%）n={sa['n']}/{sb['n']}")

    if compared == 0:
        print("  [INCONCLUSIVE] 没有任何一档两边样本都够——跨负载档的数字不可比，禁止下结论。")
        return 3

    print("\n  判据：仅同档数字可比；跨档差异归因于负载，不得当作代码收益/回归。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
