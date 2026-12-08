# -*- coding: utf-8 -*-
"""验证 native 加速层与 UnifiedAccelCoordinator 的协同联动"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main():
    print("=== 1. UnifiedAccelCoordinator native 后端探测 ===")
    from common.L4_0_engines.hardware.unified import UnifiedAccelCoordinator
    uc = UnifiedAccelCoordinator.get_instance()
    probe = uc.probe()
    native_info = probe.get("native", {})
    print(f"  native available: {native_info.get('available')}")
    print(f"  native device: {native_info.get('device')}")
    print(f"  native DLLs: {native_info.get('devices')}")
    print(f"  native error: {native_info.get('error')}")

    print()
    print("=== 2. 协调层路由决策（各任务类型） ===")
    for task in ["vector_search", "frame_encode", "lif_step", "training", "inference"]:
        d = uc.resolve(task)
        print(f"  {task:16s} -> backend={d['backend']:12s} device={d['device']:12s} degraded={d['degraded']}")

    print()
    print("=== 3. native 模块协同联动（use_native=None 自动决策） ===")
    from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
    from common.L4_1_models.vision.video_encoder import ZeroCopyFrameQueue

    r = HybridRetriever(embedding_dim=8, use_fts5=False)
    s = r.get_stats()
    print(f"  HybridRetriever native_accelerated = {s['native_accelerated']}  (预期 True)")
    r.close()

    q = ZeroCopyFrameQueue(max_size=4, frame_shape=(8, 8, 3))
    s = q.get_stats()
    print(f"  ZeroCopyFrameQueue native_accelerated = {s['native_accelerated']}  (预期 False, frame_encode 路由到 cpu)")
    q.close()

    print()
    print("=== 4. 显式覆盖验证 ===")
    r2 = HybridRetriever(embedding_dim=8, use_fts5=False, use_native=True)
    print(f"  HybridRetriever(use_native=True)  = {r2.get_stats()['native_accelerated']}")
    r2.close()

    r3 = HybridRetriever(embedding_dim=8, use_fts5=False, use_native=False)
    print(f"  HybridRetriever(use_native=False) = {r3.get_stats()['native_accelerated']}")
    r3.close()

    print()
    print("=== 5. 激活报告（L13 可观测状态） ===")
    report = uc.get_activation_report()
    print(f"  enabled: {report['enabled']}")
    print(f"  backends: {list(report['backends'].keys())}")
    for bk, bi in report["backends"].items():
        print(f"    {bk:14s} available={bi.get('available')} device={bi.get('device')}")


if __name__ == "__main__":
    main()
