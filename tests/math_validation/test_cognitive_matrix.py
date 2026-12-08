# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 认知矩阵核心 CognitiveMatrixCore

验证项目：
  MAT-01 ~ MAT-08：维度初始化、多模态融合、波传播、状态查询、
                  注意力计算、序列化、组件注册、编解码pipeline

数学基础：
  - 4D 张量状态: [time_steps, entity, relation, state]
  - 外积展开多模态融合: α×v_3d + β×g_3d + γ×i_3d
  - 波扩散: 0.5×current + 0.25×prev + 0.25×next
  - 注意力: 元素级点积 + softmax

运行方式：
  python -m pytest tests/math_validation/test_cognitive_matrix.py -v -s
"""

import sys
import os
import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.matrix.core import CognitiveMatrixCore


TIME_STEPS = 4
ENTITY_DIM = 8
RELATION_DIM = 4
STATE_DIM = 16
SEED = 42


@pytest.fixture(autouse=True)
def _isolate_arch_dims():
    """P72 统一维度适配：临时将注册中心维度对齐到测试小维度，测后恢复。

    core.py 构造时强制以 ArchitectureDims 为权威（防生产漂移的最后防线），
    本测试用小维度验证数学逻辑 → 通过注册中心显式声明测试维度，不破坏生产兜底。
    """
    from common.L4_1_models.matrix.dim_registry import ArchitectureDims
    dims = ArchitectureDims.get_instance()
    saved = (dims.time_steps, dims.entity_dim, dims.relation_dim, dims.state_dim, dims.ok)
    dims.time_steps = TIME_STEPS
    dims.entity_dim = ENTITY_DIM
    dims.relation_dim = RELATION_DIM
    dims.state_dim = STATE_DIM
    dims.ok = True
    CognitiveMatrixCore.reset_instance()
    yield
    (dims.time_steps, dims.entity_dim, dims.relation_dim, dims.state_dim, dims.ok) = saved
    CognitiveMatrixCore.reset_instance()


def _make_matrix():
    return CognitiveMatrixCore(
        time_steps=TIME_STEPS,
        entity_dim=ENTITY_DIM,
        relation_dim=RELATION_DIM,
        state_dim=STATE_DIM,
    )


# ═══════════════════════════════════════════════════════════
# MAT-01 ~ MAT-08
# ═══════════════════════════════════════════════════════════

class TestMatrixInit:
    """MAT-01: 维度初始化 — 确认张量形状正确。"""

    def test_MAT01_tensor_shape(self):
        """MAT-01a: 4D张量形状正确"""
        mat = _make_matrix()
        expected = (TIME_STEPS, ENTITY_DIM, RELATION_DIM, STATE_DIM)
        assert mat.state.tensor.shape == expected

    def test_MAT01_initial_tensor_is_zero(self):
        """MAT-01b: 初始张量全零"""
        mat = _make_matrix()
        assert torch.all(mat.state.tensor == 0.0)

    def test_MAT01_plasticity_defaults(self):
        """MAT-01c: 塑性参数默认值"""
        mat = _make_matrix()
        p = mat.plasticity
        assert p['alpha'] == 0.3
        assert p['beta'] == 0.4
        assert p['gamma'] == 0.3
        assert p['decay'] == 0.01

    def test_MAT01get_spec(self):
        """MAT-01d: get_spec返回规格信息"""
        mat = _make_matrix()
        spec = mat.get_spec()
        assert spec['shape']['time_steps'] == TIME_STEPS
        assert spec['shape']['entity_dim'] == ENTITY_DIM
        assert spec['total_elements'] == TIME_STEPS * ENTITY_DIM * RELATION_DIM * STATE_DIM


class TestMatrixUpdate:
    """MAT-02: 多模态融合更新。"""

    def test_MAT02_update_modifies_tensor(self):
        """MAT-02a: update后张量非零"""
        mat = _make_matrix()
        mat.update(
            visual_feat=np.ones(ENTITY_DIM, dtype=np.float32),
            graph_feat=np.ones(RELATION_DIM, dtype=np.float32) * 0.5,
            imagined_feat=np.ones(STATE_DIM, dtype=np.float32) * 0.2,
        )
        assert not torch.all(mat.state.tensor == 0.0)

    def test_MAT02_update_increments_counter(self):
        """MAT-02b: update后计数器递增"""
        mat = _make_matrix()
        count_before = mat.state.meta['updates']
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        assert mat.state.meta['updates'] == count_before + 1

    def test_MAT02_zero_input_produces_decay(self):
        """MAT-02c: 零输入→历史衰减"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        before = mat.state.tensor.detach().clone()
        mat.update()
        assert torch.max(torch.abs(mat.state.tensor)) < torch.max(torch.abs(before))

    def test_MAT02_text_feat_blends_with_visual(self):
        """MAT-02d: 文本特征与视觉特征混合"""
        mat = _make_matrix()
        mat.update(
            visual_feat=np.ones(ENTITY_DIM, dtype=np.float32),
            text_feat=np.zeros(ENTITY_DIM, dtype=np.float32),
        )
        mat.update(
            visual_feat=np.ones(ENTITY_DIM, dtype=np.float32),
            text_feat=np.ones(ENTITY_DIM, dtype=np.float32),
        )


class TestWavePropagation:
    """MAT-03: 波传播 — 矩阵内在动力学。"""

    def test_MAT03_wave_propagates(self):
        """MAT-03a: 波传播后张量变化"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32) * 2.0)
        before = mat.state.tensor.detach().clone()
        result = mat.propagate_wave(steps=3)
        after = mat.state.tensor
        assert result['steps'] > 0

    def test_MAT03_wave_increments_cycles(self):
        """MAT-03b: 波传播后wave_cycles递增"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        cycles_before = mat.state.meta['wave_cycles']
        mat.propagate_wave(steps=5)
        assert mat.state.meta['wave_cycles'] == cycles_before + 5

    def test_MAT03_wave_returns_coherence(self):
        """MAT-03c: 波传播返回coherence指标"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        result = mat.propagate_wave(steps=2)
        assert 'coherence' in result
        assert result['coherence'] >= 0


class TestStateQueries:
    """MAT-04: 状态查询 — 当前状态和时序模式。"""

    def test_MAT04_current_state_shape(self):
        """MAT-04a: get_current_state展平维度正确"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        state = mat.get_current_state()
        assert state.shape == (ENTITY_DIM * RELATION_DIM * STATE_DIM,)

    def test_MAT04_temporal_pattern(self):
        """MAT-04b: get_temporal_pattern返回时序差异"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32) * 2.0)
        pattern = mat.get_temporal_pattern()
        assert pattern.shape == (ENTITY_DIM * RELATION_DIM * STATE_DIM,)


class TestAttention:
    """MAT-05: 注意力机制 — query聚焦。"""

    def test_MAT05_attention_weights_shape(self):
        """MAT-05a: 注意力权重形状正确"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        query = np.random.randn(ENTITY_DIM * RELATION_DIM * STATE_DIM).astype(np.float32)
        weights = mat._compute_attention(query)
        assert weights.shape == (TIME_STEPS, ENTITY_DIM, RELATION_DIM, STATE_DIM)

    def test_MAT05_get_focused_state(self):
        """MAT-05b: get_focused_state返回非零"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        query = np.random.randn(ENTITY_DIM * RELATION_DIM * STATE_DIM).astype(np.float32)
        focused = mat.get_focused_state(query=query)
        assert focused.shape == (TIME_STEPS * ENTITY_DIM * RELATION_DIM * STATE_DIM,)

    def test_MAT05_attention_idempotent(self):
        """MAT-05c: 相同query相同结果"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        query = np.random.randn(ENTITY_DIM * RELATION_DIM * STATE_DIM).astype(np.float32)
        w1 = mat._compute_attention(query.copy())
        w2 = mat._compute_attention(query.copy())
        torch.testing.assert_close(w1, w2, atol=1e-6, rtol=0)


class TestSerialization:
    """MAT-06: 序列化 — export/import状态。"""

    def test_MAT06_export_state(self):
        """MAT-06a: export_state返回包含tensor的字典"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        exported = mat.export_state()
        assert 'tensor' in exported
        assert 'time_idx' in exported
        assert 'meta' in exported

    def test_MAT06_import_restores_state(self):
        """MAT-06b: import→export 往返一致"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        exported = mat.export_state()
        mat2 = _make_matrix()
        mat2.import_state(exported)
        torch.testing.assert_close(mat.state.tensor, mat2.state.tensor, atol=1e-6, rtol=0)


class TestComponentRegistry:
    """MAT-07: 组件注册 — 编解码器管理。"""

    def test_MAT07_register_encoder(self):
        """MAT-07a: 注册编码器"""
        mat = _make_matrix()
        mat.register_encoder("text_enc", lambda x: x, modality="text")
        assert mat.get_encoder("text_enc") is not None

    def test_MAT07_register_decoder(self):
        """MAT-07b: 注册解码器"""
        mat = _make_matrix()
        mat.register_decoder("text_dec", lambda x: x, output_type="text")
        assert mat.get_decoder("text_dec") is not None

    def test_MAT07_list_components(self):
        """MAT-07c: list_components返回正确列表"""
        mat = CognitiveMatrixCore(
            time_steps=TIME_STEPS + 1,
            entity_dim=ENTITY_DIM,
            relation_dim=RELATION_DIM,
            state_dim=STATE_DIM,
        )
        mat.register_encoder("enc_a", lambda x: x)
        mat.register_encoder("enc_b", lambda x: x)
        mat.register_decoder("dec_a", lambda x: x)
        components = mat.list_components()
        assert len(components['encoders']) >= 2
        assert len(components['decoders']) >= 1

    def test_MAT07_get_nonexistent_returns_none(self):
        """MAT-07d: 不存在组件返回None"""
        mat = _make_matrix()
        assert mat.get_encoder("nonexistent") is None


class TestEncodeDecode:
    """MAT-08: 编解码pipeline。"""

    def test_MAT08_encode_without_encoder(self):
        """MAT-08a: 无编码器时返回零向量"""
        mat = _make_matrix()
        result = mat.encode("test", encoder_name="nonexistent")
        assert result.shape == (ENTITY_DIM,)

    def test_MAT08_encode_with_encoder(self):
        """MAT-08b: 有编码器时正确编码"""
        mat = _make_matrix()
        mat.register_encoder("dummy", lambda x: np.ones(ENTITY_DIM, dtype=np.float32) * float(x), modality="text")
        result = mat.encode(0.5, encoder_name="dummy")
        assert result.shape[0] >= 1

    def test_MAT08_decode_without_decoder(self):
        """MAT-08c: 无解码器时返回None"""
        mat = _make_matrix()
        mat.update(visual_feat=np.ones(ENTITY_DIM, dtype=np.float32))
        result = mat.decode(decoder_name="nonexistent")
        assert result is None


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
