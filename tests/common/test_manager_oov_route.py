# -*- coding: utf-8 -*-
"""[P439 O1 最后一公里] UnifiedVocabularyManager 词嵌入路径双路分流测试

验证：OOV 推断（_infer_embedding / dynamic_extend）接入液态生成兜底：
- 默认（liquid_oov=False）：原逻辑不变，生成器不初始化（零回归）
- 开启（liquid_oov=True）：OOV 向量走 LiquidOovGenerator（非零、可复现、维度）
- dynamic_extend 集成：新词注册向量来自双路解析
运行：pytest tests/common/test_manager_oov_route.py -v
"""
import numpy as np
import pytest

from common.L4_0_engines.infra.unified.vocabulary.manager import (
    UnifiedVocabularyManager)

DIM = 128


def _manager(**kw):
    return UnifiedVocabularyManager(max_vocab=200, embed_dim=DIM, **kw)


class TestDefaultOff:
    """默认关 = 零回归"""

    def test_infer_works_without_liquid(self):
        m = _manager()
        v = m._infer_embedding("完全生僻词zz")
        assert v.shape == (DIM,)
        assert m._liquid_oov_gen is None

    def test_infer_similar_neighbor_path(self):
        """相似词候选路径（非纯随机）不受开关影响"""
        m = _manager()
        m.merge_from_extracted(["目标词", "目标次"], [])
        v = m._infer_embedding("目标词变体")
        assert v.shape == (DIM,)


class TestLiquidOn:
    def test_oov_generation_nonzero_reproducible(self):
        m = _manager(liquid_oov=True)
        v1 = m._infer_embedding("完全生僻词zz")
        v2 = m._infer_embedding("完全生僻词zz")
        assert v1.shape == (DIM,)
        assert np.abs(v1).sum() > 0
        assert np.abs(v1 - v2).sum() == 0  # 同输入同输出

    def test_dynamic_extend_registers_generated_vector(self):
        m = _manager(liquid_oov=True)
        tid = m.dynamic_extend("超生僻词aa")
        emb = m.get_embedding(tid)
        assert emb is not None
        assert emb.shape == (DIM,)
        assert np.abs(emb).sum() > 0
        # 与默认 UNK 区分（生成向量非退化）
        unk = m.get_embedding(m.encode("<UNK>"))
        assert np.abs(emb - unk).sum() > 0

    def test_get_embedding_hit_still_exact(self):
        """热词直查不受影响（双路第一路保持精确）"""
        m = _manager(liquid_oov=True)
        m.dynamic_extend("热门词", np.ones(DIM, dtype=np.float32) * 0.5)
        emb = m.get_embedding("热门词")
        assert np.allclose(emb, np.ones(DIM) * 0.5)

    def test_neighbor_seed_semantics(self):
        """OOV 生成落在语义邻域（P435 邻域种子）：相似词均值作种子 → 高余弦；
        对照纯随机向量 → 低余弦。修复项：种子=邻域均值而非 UNK"""
        import torch
        m = _manager(liquid_oov=True)
        m.dynamic_extend("机器", np.full(DIM, 0.30, dtype=np.float32))
        m.dynamic_extend("学习", np.full(DIM, 0.60, dtype=np.float32))
        gen = torch.as_tensor(m._infer_embedding("机器学习"), dtype=torch.float32)
        neighbor = torch.full((DIM,), 0.45)
        cos_gen = torch.nn.functional.cosine_similarity(gen, neighbor, dim=0).item()
        cos_rand = torch.nn.functional.cosine_similarity(
            torch.randn(DIM), neighbor, dim=0).item()
        assert cos_gen > 0.9, "生成向量应落在语义邻域（余弦>0.9），实际 %.4f" % cos_gen
        assert cos_gen > cos_rand + 0.5, "生成应显著优于随机对照"
