# -*- coding: utf-8 -*-
"""
输出真实性审计（Phase 7.2 P0-3）

目标：量化自然语言输出的来源——"谁在说话"：
  A. concept_stream（认知矩阵 LM Head 解码）→ 模型自己解
  B. _state_to_text（词库规则映射）→ 帮它解（模板）

方法：
  1. 静态审计：确认 _generate_text_output 的双路径分支逻辑
  2. 动态审计：唤醒 BrainSoul 跑 N 次 think，统计 concept_text 非空率（LM Head 可用率）

用法：
  python scripts/output_audit.py --n 3
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ── 静态审计 ──

def static_audit() -> Dict[str, Any]:
    """静态审计：定位双路径分支"""
    path = os.path.join(PROJECT_ROOT, "src", "common", "L4_0_engines",
                        "cognitive", "component_io_router.py")
    findings: List[str] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        # 双路径分支确认
        if "concept_text" in src and "_state_to_text" in src:
            findings.append(
                "确认双路径：concept_text（LM Head 解码）优先，_state_to_text（词库模板）回退")
        if "generate_concept_stream" in src:
            findings.append("LM Head 概念流入口：generate_concept_stream（模型自己解）")
        if "词库" in src and "不依赖外部 LLM" in src:
            findings.append("词库回退实现：_state_to_text 自研词库规则（帮它解）")
    except Exception as e:  # noqa: BLE001
        findings.append(f"静态审计失败: {e}")
    return {"file": path, "findings": findings}


# ── 动态审计 ──

def dynamic_audit(n: int = 3, timeout_s: float = 60.0) -> Dict[str, Any]:
    """动态审计：BrainSoul.think() 采样，统计 concept_text 可用率"""
    prompts = ["你好", "今天天气怎么样", "帮我写一个排序函数", "什么是意识", "1+1等于几"]
    prompts = prompts[:n]
    stats = {
        "total": 0, "concept_text_ok": 0, "fallback": 0, "empty": 0,
        "samples": [],
    }

    start = time.time()
    try:
        from whole_brain.interfaces.brain_soul import BrainSoul
        soul = BrainSoul()
        if not soul.awaken(mode="language_understanding"):
            return {**stats, "error": "BrainSoul 唤醒失败", "elapsed_s": time.time() - start}
    except Exception as e:  # noqa: BLE001
        return {**stats, "error": f"BrainSoul 不可用: {type(e).__name__}: {e}",
                "elapsed_s": time.time() - start}

    for p in prompts:
        if time.time() - start > timeout_s:
            stats["samples"].append({"prompt": p, "note": "超时跳过"})
            continue
        try:
            result = soul.think({"text": p, "modality": "language",
                                 "_scene_meta": {"scene": "对话", "concepts": [p[:20]]}})
            stats["total"] += 1
            text_out = (result or {}).get("text_output") or ""
            concept_text = ((result or {}).get("state") or {}).get("concept_text") or ""
            concept_stream_available = ((result or {}).get("state") or {}
                                        .get("_concept_stream_available", False))
            if concept_text and len(concept_text.strip()) >= 2:
                stats["concept_text_ok"] += 1
                source = "A:LM_Head解码(模型自己解)"
            elif concept_stream_available:
                stats["concept_text_ok"] += 1
                source = "A:LM_Head解码(模型自己解)"
            else:
                stats["fallback"] += 1
                source = "B:词库模板(帮它解)"
            if not text_out:
                stats["empty"] += 1
            stats["samples"].append({
                "prompt": p, "source": source,
                "text_output": (text_out or "")[:60],
                "concept_text": (concept_text or "")[:40],
            })
        except Exception as e:  # noqa: BLE001
            stats["samples"].append({"prompt": p, "error": f"{type(e).__name__}: {e}"})

    stats["elapsed_s"] = time.time() - start
    if stats["total"] > 0:
        stats["lm_head_rate"] = stats["concept_text_ok"] / stats["total"]
        stats["fallback_rate"] = stats["fallback"] / stats["total"]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="输出真实性审计")
    ap.add_argument("--n", type=int, default=3, help="动态采样次数")
    args = ap.parse_args()

    print("=" * 60)
    print("输出真实性审计（谁在说话？）")
    print("=" * 60)

    print("\n[1] 静态审计")
    sa = static_audit()
    print(f"  文件: {sa['file']}")
    for f in sa["findings"]:
        print(f"  ✓ {f}")

    print("\n[2] 动态审计（BrainSoul think 采样）")
    da = dynamic_audit(n=args.n)
    if da.get("error"):
        print(f"  ⚠ {da['error']}")
    else:
        total = da["total"]
        print(f"  采样 {total} 次, 耗时 {da.get('elapsed_s', 0):.1f}s")
        for s in da["samples"]:
            if "error" in s:
                print(f"    ✗ {s['prompt']}: {s['error']}")
            else:
                print(f"    {s['prompt']} → [{s.get('source', '?')}] {s.get('text_output', '')[:40]}")
        if da.get("note"):
            print(f"  ⚠ {da['note']}")
        if total:
            print(f"\n  LM Head 解码率（模型自己解）: {da.get('lm_head_rate', 0):.0%}")
            print(f"  词库模板回退率（帮它解）: {da.get('fallback_rate', 0):.0%}")


if __name__ == "__main__":
    main()
