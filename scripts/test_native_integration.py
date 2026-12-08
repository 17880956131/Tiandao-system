# -*- coding: utf-8 -*-
"""Native 加速层集成验证脚本"""
import sys
from pathlib import Path

import numpy as np

# 动态计算项目根目录（脚本位于 scripts/ 下，src 在同级）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


def test_frame_queue_numpy():
    print("=== 1. ZeroCopyFrameQueue: numpy path (default) ===")
    from common.L4_1_models.vision.video_encoder import ZeroCopyFrameQueue

    q = ZeroCopyFrameQueue(max_size=4, frame_shape=(8, 8, 3))
    for i in range(3):
        frame = np.full((8, 8, 3), i, dtype=np.uint8)
        ok = q.push(frame)
        s = q.get_stats()
        print(f"  push {i}: ok={ok}, count={s['current_count']}")
    f = q.pop()
    s = q.get_stats()
    print(f"  pop shape={f.shape}, value={f[0,0,0]}, native={s['native_accelerated']}")
    q.close()
    print("  numpy path OK")


def test_frame_queue_native():
    print("\n=== 2. ZeroCopyFrameQueue: native path ===")
    from common.L4_1_models.vision.video_encoder import ZeroCopyFrameQueue

    q2 = ZeroCopyFrameQueue(max_size=4, frame_shape=(8, 8, 3), use_native=True)
    s = q2.get_stats()
    print(f"  native_accelerated={s['native_accelerated']}")
    for i in range(3):
        frame = np.full((8, 8, 3), i + 10, dtype=np.uint8)
        ok = q2.push(frame)
        s = q2.get_stats()
        print(f"  push {i}: ok={ok}, count={s['current_count']}")
    f = q2.pop()
    s = q2.get_stats()
    print(f"  pop shape={f.shape}, value={f[0,0,0]}, native={s['native_accelerated']}")
    q2.close()
    print("  native path OK")


def test_retriever_python():
    print("\n=== 3. HybridRetriever: python path (default) ===")
    from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever

    r = HybridRetriever(embedding_dim=8, use_fts5=False)
    for i in range(5):
        emb = np.random.randn(8).astype(np.float32)
        r.index_document(f"doc_{i}", emb, text=f"document {i}")
    q_emb = np.random.randn(8).astype(np.float32)
    res = r.retrieve(query_embedding=q_emb, top_k=3)
    s = r.get_stats()
    print(f"  results count={len(res)}, native={s['native_accelerated']}")
    print(f"  top result: {res[0] if res else None}")
    r.close()
    print("  python path OK")


def test_retriever_native():
    print("\n=== 4. HybridRetriever: native path ===")
    from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever

    r2 = HybridRetriever(embedding_dim=8, use_fts5=False, use_native=True)
    s = r2.get_stats()
    print(f"  native_accelerated={s['native_accelerated']}")
    for i in range(5):
        emb = np.random.randn(8).astype(np.float32)
        r2.index_document(f"doc_{i}", emb, text=f"document {i}")
    q_emb = np.random.randn(8).astype(np.float32)
    res = r2.retrieve(query_embedding=q_emb, top_k=3)
    print(f"  results count={len(res)}")
    print(f"  top result: {res[0] if res else None}")
    r2.close()
    print("  native path OK")


if __name__ == "__main__":
    test_frame_queue_numpy()
    test_frame_queue_native()
    test_retriever_python()
    test_retriever_native()
    print("\n=== ALL TESTS PASSED ===")
