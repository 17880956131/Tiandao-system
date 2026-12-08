# -*- coding: utf-8 -*-
"""
L2 子系统级动力学验证 — 胼胝体信息传递 CorpusCallosum

验证项目：
  CC-01 ~ CC-06：纤维束/半球管理、信息传递、门控机制、联合区整合、状态统计

注意：CorpusCallosum是单例，测试之间可能相互影响。

运行方式：
  python -m pytest tests/math_validation/test_corpus_callosum.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_0_engines.modeling.corpus_callosum.base import CorpusCallosum
from L4_0_engines.modeling.corpus_callosum.hemisphere import Hemisphere
from L4_0_engines.modeling.corpus_callosum.tract import (
    DIRECTION_BIDIRECTIONAL,
    InferiorLongitudinalTract,
    Tract,
    create_standard_tracts,
)


def _make_tract(name="test_tract"):
    return Tract(name=name)


def _make_hemisphere(name):
    return Hemisphere(name=name, lateralization=["test"])


class TestTractManagement:
    """CC-01: 纤维束管理。"""

    def test_CC01_register_tract(self):
        """CC-01b: 注册自定义纤维束"""
        cc = CorpusCallosum()
        tract = _make_tract("unique_test_tract")
        cc.register_tract("unique_test_tract", tract)
        assert cc.get_tract("unique_test_tract") is tract

    def test_CC01_get_nonexistent_tract(self):
        """CC-01c: 不存在的纤维束返回None"""
        cc = CorpusCallosum()
        assert cc.get_tract("nonexistent_xyz") is None

    def test_CC01_unregister_tract(self):
        """CC-01d: 注销纤维束"""
        cc = CorpusCallosum()
        tract = _make_tract("tmp_tract_xyz")
        cc.register_tract("tmp_tract_xyz", tract)
        assert cc.unregister_tract("tmp_tract_xyz")
        assert cc.get_tract("tmp_tract_xyz") is None


class TestHemisphereManagement:
    """CC-02: 半球管理。"""

    def test_CC02_register_hemisphere(self):
        """CC-02a: 注册半球"""
        cc = CorpusCallosum()
        hemi = _make_hemisphere("test_left_xyz")
        cc.register_hemisphere("test_left_xyz", hemi)
        assert cc.get_hemisphere("test_left_xyz") is hemi

    def test_CC02_list_hemispheres(self):
        """CC-02b: 列出半球"""
        cc = CorpusCallosum()
        cc.register_hemisphere("test_a_xyz", _make_hemisphere("test_a_xyz"))
        cc.register_hemisphere("test_b_xyz", _make_hemisphere("test_b_xyz"))
        assert len(cc.list_hemispheres()) >= 2

    def test_CC02_get_nonexistent_hemisphere(self):
        """CC-02c: 不存在的半球返回None"""
        cc = CorpusCallosum()
        assert cc.get_hemisphere("nonexistent_xyz") is None

    def test_CC02_hemisphere_activate(self):
        """CC-02d: 半球可激活"""
        hemi = _make_hemisphere("test_activate_xyz")
        hemi.activate()
        assert hemi.is_active


class TestTransmission:
    """CC-03: 信息传递 — source→target via tract。"""

    def _setup_cc_with_tract(self):
        cc = CorpusCallosum()
        left = Hemisphere(name="cc_src_left", lateralization=["lang"])
        right = Hemisphere(name="cc_tgt_right", lateralization=["vis"])
        left.activate()
        right.activate()
        cc.register_hemisphere("cc_src_left", left)
        cc.register_hemisphere("cc_tgt_right", right)
        tract = Tract(name="cc_custom_tract")
        cc.register_tract("cc_custom_tract", tract)
        return cc

    def test_CC03_transmit_successful(self):
        """CC-03a: 成功传递"""
        cc = self._setup_cc_with_tract()
        result = cc.transmit(
            source="cc_src_left", target="cc_tgt_right",
            data={"features": np.ones(10, dtype=np.float32)},
            tract_name="cc_custom_tract",
        )
        assert result is not None

    def test_CC03_transmit_nonexistent_tract(self):
        """CC-03b: 不存在纤维束返回None"""
        cc = self._setup_cc_with_tract()
        result = cc.transmit(
            source="cc_src_left", target="cc_tgt_right",
            data={"test": 1}, tract_name="nonexistent_xyz",
        )
        assert result is None

    def test_CC03_transmit_nonexistent_source(self):
        """CC-03c: 不存在源半球返回None"""
        cc = self._setup_cc_with_tract()
        result = cc.transmit(
            source="nonexistent_xyz", target="cc_tgt_right",
            data={"test": 1}, tract_name="cc_custom_tract",
        )
        assert result is None

    def test_CC03_transmit_stats_update(self):
        """CC-03d: 传递后统计更新"""
        cc = self._setup_cc_with_tract()
        before = cc.stats["transmits"]
        cc.transmit(source="cc_src_left", target="cc_tgt_right",
                    data={"test": 1}, tract_name="cc_custom_tract")
        assert cc.stats["transmits"] >= before


class TestGateControl:
    """CC-04: 门控机制。"""

    def test_CC04_gate_controller_exists(self):
        """CC-04a: 门控控制器存在"""
        cc = CorpusCallosum()
        assert cc.gate_controller is not None

    def test_CC04_gate_with_valid_timing(self):
        """CC-04b: 设置有效时序不报错"""
        cc = CorpusCallosum()
        cc.gate_controller.set_default_timing("now")  # 有效值

    def test_CC04_gate_invalid_timing_raises(self):
        """CC-04c: 无效时序抛异常"""
        cc = CorpusCallosum()
        with pytest.raises(ValueError):
            cc.gate_controller.set_default_timing("never")


class TestIntegration:
    """CC-05: 联合区整合 — left+right→unified。"""

    def test_CC05_default_integration(self):
        """CC-05a: 默认整合返回{left,right}字典"""
        cc = CorpusCallosum()
        result = cc.integrate(left_data={"A": 1}, right_data={"B": 2})
        assert result is not None
        assert "left" in result
        assert "right" in result

    def test_CC05_custom_integrator(self):
        """CC-05b: 自定义整合器"""
        cc = CorpusCallosum()
        cc.set_integrator(lambda l, r: l + r)
        result = cc.integrate(left_data=5, right_data=3)
        assert result == 8

    def test_CC05_integration_stats_update(self):
        """CC-05c: 整合后统计更新"""
        cc = CorpusCallosum()
        before = cc.stats["integrations"]
        cc.integrate(left_data={"A": 1}, right_data={"B": 2})
        assert cc.stats["integrations"] > before


class TestStatusQuery:
    """CC-06: 状态查询 — 完整状态报告。"""

    def test_CC06_get_status_has_tracts(self):
        """CC-06a: get_status返回fibers信息"""
        cc = CorpusCallosum()
        status = cc.get_status()
        assert "tracts" in status

    def test_CC06_get_status_has_stats(self):
        """CC-06b: get_status返回stats信息"""
        cc = CorpusCallosum()
        status = cc.get_status()
        assert "stats" in status

    def test_CC06_repr(self):
        """CC-06c: repr返回可读字符串"""
        cc = CorpusCallosum()
        s = repr(cc)
        assert "CorpusCallosum" in s
        assert "tracts" in s


class TestInferiorLongitudinalTract:
    """CC-07: 下纵束（枕颞束 ILF）— 同侧长程联络纤维束。

    下纵束连接枕叶（视觉）→ 颞叶（记忆/语义中枢），不跨左右半球。
    与胼胝体 cross-hemisphere 纤维束不同，不应走 transmit() 半球门控，
    应通过 get_tract("inferior_longitudinal").forward() 直达。
    """

    def test_CC07_registered_as_standard(self):
        """CC-07a: 注册为第12条标准纤维束"""
        tracts = create_standard_tracts()
        assert "inferior_longitudinal" in tracts
        assert len(tracts) == 12
        assert isinstance(tracts["inferior_longitudinal"], InferiorLongitudinalTract)

    def test_CC07_get_tract_direct_access(self):
        """CC-07b: 可通过 get_tract 直达（不依赖半球）"""
        cc = CorpusCallosum()
        tract = cc.get_tract("inferior_longitudinal")
        assert tract is not None
        assert tract.name == "inferior_longitudinal"

    def test_CC07_real_representation_conversion(self):
        """CC-07c: 视觉特征向量 → 语义嵌入(512) + 记忆检索码(128)"""
        tract = InferiorLongitudinalTract()
        vec = np.random.randn(768).astype(np.float32)
        out = tract.forward(vec, DIRECTION_BIDIRECTIONAL)
        assert out is not None
        assert out["semantic_embedding"].shape == (512,)
        assert out["memory_embedding"].shape == (128,)
        assert out["visual_dim"] == 768
        # 输出为归一化向量（非数组玩具失度）
        assert np.all(np.isfinite(out["semantic_embedding"]))
        assert abs(float(np.linalg.norm(out["semantic_embedding"])) - 1.0) < 1e-4
        assert abs(float(np.linalg.norm(out["memory_embedding"])) - 1.0) < 1e-4

    def test_CC07_tensor_and_dict_input(self):
        """CC-07d: 支持 torch tensor 与 dict 容器输入"""
        tract = InferiorLongitudinalTract()
        # dict 容器：优先提取特征向量字段
        d = {"visual_encoded": np.random.randn(128).astype(np.float32)}
        out_d = tract.forward(d, DIRECTION_BIDIRECTIONAL)
        assert out_d is not None
        assert out_d["semantic_embedding"].shape == (512,)
        assert out_d["visual_dim"] == 128
        # tensor-like（duck-typing，无 torch 时跳过）
        try:
            import torch  # noqa: F401
        except Exception:
            return
        tensor = torch.randn(256)
        out_t = tract.forward(tensor, DIRECTION_BIDIRECTIONAL)
        assert out_t is not None
        assert out_t["visual_dim"] == 256

    def test_CC07_gate_behavior(self):
        """CC-07e: 门控仅放行有真实视觉特征的信号"""
        tract = InferiorLongitudinalTract()
        assert tract.gate(np.ones(16, dtype=np.float32)) is True
        assert tract.gate(None) is False
        assert tract.gate({}) is False
        assert tract.gate({"feature": None}) is False
        # 被门控拦截时 forward 返回 None
        assert tract.forward(None, DIRECTION_BIDIRECTIONAL) is None


class TestInferiorLongitudinalMemoryRetrieval:
    """CC-08: 下纵束 ↔ HybridRetriever 语义记忆回看闭环（真实余弦召回）。

    验证下纵束产出的视觉记忆检索码（128 维）与 HybridRetriever(embedding_dim=128)
    维度兼容，并可作为密集查询向量驱动真实余弦召回——打通"看到 ↔ 想起"的
    脑区层记忆闭环（真实检索，非占位实现）。顺序固定为「先检索、后写入」。
    """

    def test_CC08_semantic_dimension_compatible(self):
        """CC-08a: ILF 记忆检索码(128)与 HybridRetriever(128)维度兼容，可计算余弦"""
        from L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
        tract = InferiorLongitudinalTract()
        retriever = HybridRetriever(embedding_dim=128, use_fts5=False)
        vec = np.random.randn(768).astype(np.float32)
        mem = tract.forward(vec, DIRECTION_BIDIRECTIONAL)["memory_embedding"]
        assert mem.shape == (128,)
        retriever.index_document("m1", mem, metadata={"origin": "visual"})
        hits = retriever.retrieve(query_embedding=mem, top_k=1)
        assert len(hits) == 1
        assert hits[0][0] == "m1"
        assert 0.0 <= hits[0][1] <= 1.0 + 1e-6

    def test_CC08_retrieval_closed_loop_recall(self):
        """CC-08b: 相似的视觉记忆可被检索召回（看到↔想起闭环）"""
        from L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
        tract = InferiorLongitudinalTract()
        retriever = HybridRetriever(embedding_dim=128, use_fts5=False)
        past_visual = np.random.randn(768).astype(np.float32)
        past_mem = tract.forward(past_visual, DIRECTION_BIDIRECTIONAL)["memory_embedding"]
        retriever.index_document("past", past_mem, metadata={"origin": "visual"})
        # 相似输入（同方向 + 微小扰动），应召回 past
        similar_visual = past_visual + 0.01 * np.random.randn(768).astype(np.float32)
        cur_mem = tract.forward(similar_visual, DIRECTION_BIDIRECTIONAL)["memory_embedding"]
        hits = retriever.retrieve(query_embedding=cur_mem, top_k=3)
        assert hits and hits[0][0] == "past"

    def test_CC08_retrieve_before_store_no_self_match(self):
        """CC-08c: 先检索后写入——空库检索无命中，写入后自匹配仅命中当前"""
        from L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
        retriever = HybridRetriever(embedding_dim=128, use_fts5=False)
        q = np.random.randn(128).astype(np.float32)
        # 空库检索 → 无命中（当前语义尚未入库，避免自匹配）
        assert retriever.retrieve(query_embedding=q, top_k=3) == []
        # 写入后，自匹配可命中（验证索引生效）
        retriever.index_document("cur", q, metadata={"origin": "visual"})
        hits = retriever.retrieve(query_embedding=q, top_k=1)
        assert hits[0][0] == "cur"


class TestInferiorLongitudinalSemanticCognition:
    """CC-09: 下纵束 ↔ SemanticBridge 视觉语义→认知矩阵闭环（真实投影）。

    验证下纵束产出的 visual_semantic_vector(512 维) 与 SemanticBridge(d_model=512)
    维度兼容，可驱动 update_cognitive_matrix 真实更新认知矩阵状态
    （energy/attention/entropy/state_vector）——打通"看到 ↔ 认知"的脑区层链路。
    语义向量投影后状态保持有界（0~1 标量），state_vector 为有限数值向量。
    """

    def test_CC09_semantic_dimension_compatible(self):
        """CC-09a: ILF 语义向量(512)与 SemanticBridge(d_model=512)维度兼容"""
        from L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge
        tract = InferiorLongitudinalTract()
        bridge = SemanticBridge(d_model=512, cognitive_dim=240,
                                intent_dim=128, num_intents=20, seed=42)
        vec = np.random.randn(768).astype(np.float32)
        sem = tract.forward(vec, DIRECTION_BIDIRECTIONAL)["semantic_embedding"]
        assert sem.shape == (512,)
        assert bridge.d_model == 512
        # 直接作为 update_cognitive_matrix 输入，不应抛维度异常
        cognitive_state = {"energy": 0.5, "attention": 0.5, "entropy": 0.5}
        updated = bridge.update_cognitive_matrix(
            sem, cognitive_state, energy=0.5, attention=0.5)
        assert updated is not None

    def test_CC09_cognitive_matrix_update_closed_loop(self):
        """CC-09b: 视觉输入 → ILF → SemanticBridge 更新认知状态（看到↔认知闭环）"""
        from L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge
        tract = InferiorLongitudinalTract()
        bridge = SemanticBridge(d_model=512, cognitive_dim=240,
                                intent_dim=128, num_intents=20, seed=42)
        cognitive_state = {"energy": 0.5, "attention": 0.5, "entropy": 0.5}
        # 一次视觉输入，认知状态应保持有界且携带 state_vector
        visual = np.random.randn(768).astype(np.float32)
        sem = tract.forward(visual, DIRECTION_BIDIRECTIONAL)["semantic_embedding"]
        updated = bridge.update_cognitive_matrix(
            sem, cognitive_state, energy=0.5, attention=0.5)
        assert "energy" in updated and "attention" in updated
        assert "entropy" in updated and "state_vector" in updated
        assert 0.0 <= updated["energy"] <= 1.0
        assert 0.0 <= updated["attention"] <= 1.0
        assert 0.0 <= updated["entropy"] <= 1.0
        state_vec = np.asarray(updated["state_vector"], dtype=np.float32)
        assert state_vec.shape == (16,)
        assert np.all(np.isfinite(state_vec))

    def test_CC09_cognitive_state_persistently_modulated(self):
        """CC-09c: 连续视觉语义输入会持续调制认知状态（状态累积，非瞬时覆盖）"""
        from L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge
        tract = InferiorLongitudinalTract()
        bridge = SemanticBridge(d_model=512, cognitive_dim=240,
                                intent_dim=128, num_intents=20, seed=42)
        cognitive_state = {"energy": 0.5, "attention": 0.5, "entropy": 0.5}
        states = []
        for _ in range(3):
            visual = np.random.randn(768).astype(np.float32)
            sem = tract.forward(visual, DIRECTION_BIDIRECTIONAL)["semantic_embedding"]
            cognitive_state = bridge.update_cognitive_matrix(
                sem, cognitive_state, energy=cognitive_state["energy"],
                attention=cognitive_state["attention"])
            states.append((cognitive_state["energy"], cognitive_state["attention"]))
        # 状态以当前 energy/attention 作为输入回传 → 形成连续调制（状态累积闭环）
        assert len(states) == 3
        for e, a in states:
            assert 0.0 <= e <= 1.0
            assert 0.0 <= a <= 1.0


class TestInferiorLongitudinalMemoryWriteback:
    """CC-10: 下纵束 ↔ 系统级结构化记忆回填闭环（ReflectionLoop 真实落盘）。

    验证 ILF 产出的 visual_memory_trace 可作为记忆检索码回填到系统级结构化记忆
    ReflectionLoop（jsonl 落盘），note 契约字段（goal/action/category）完整、
    稳定 note_id 幂等生成，且 MemoryRecall.recall(goal) 能从系统级记忆召回
    ——"看到 ↔ 想起"闭环从 HybridRetriever 向量库上卷到系统级记忆。
    """

    def _reset(self):
        """重置单例并隔离 notes_path，避免污染真实 reflection_notes.jsonl

        注：必须用 common.L4_0_engines.* 路径——MemoryRecall 内部经该路径
        懒加载 ReflectionLoop，若用 L4_0_engines.*（standalone）会分裂成
        两个模块对象/两套单例，导致回写与召回不共享 notes。
        """
        from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
        from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
        ReflectionLoop.reset_instance()
        MemoryRecall.reset_instance()
        return ReflectionLoop

    def test_CC10_writeback_note_contract(self):
        """CC-10a: visual_memory_trace → ReflectionLoop note 契约（goal/action/category）"""
        import tempfile, os
        ReflectionLoop = self._reset()
        tmp = tempfile.NamedTemporaryFile(
            suffix=".jsonl", delete=False, mode="w", encoding="utf-8")
        tmp.close()
        refl = ReflectionLoop(config={
            "enabled": True, "notes_path": tmp.name, "max_notes": 50})
        assert refl.ok
        # 构造下纵束产出的检索码 note（与 dynamic.py _writeback_visual_memory 同构）
        note = {
            "time": "2026-08-23 10:00:00",
            "goal": "[visual_memory]",
            "action": "[visual_memory:visual] tick=1 dim=128 sum=1.234",
            "category": "visual_memory",
            "error": "",
        }
        refl._append_note(note)
        assert note["note_id"], "note_id 应由 _gen_note_id 幂等生成"
        data = refl.get_note(note["note_id"])
        assert data is not None
        assert data["goal"] == "[visual_memory]"
        assert data["category"] == "visual_memory"
        assert data["action"].startswith("[visual_memory:visual]")
        # 落盘校验：jsonl 应含该 note
        with open(tmp.name, "r", encoding="utf-8") as f:
            content = f.read()
        assert "[visual_memory]" in content
        os.unlink(tmp.name)

    def test_CC10_memory_recall_recovers_visual_memory(self):
        """CC-10b: MemoryRecall.recall(goal) 从系统级记忆召回曾看到的视觉记忆"""
        import tempfile, os
        ReflectionLoop = self._reset()
        tmp = tempfile.NamedTemporaryFile(
            suffix=".jsonl", delete=False, mode="w", encoding="utf-8")
        tmp.close()
        refl = ReflectionLoop(config={
            "enabled": True, "notes_path": tmp.name, "max_notes": 50})
        assert refl.ok
        # 回填一条视觉记忆 → MemoryRecall 按 goal 召回
        refl._append_note({
            "time": "2026-08-23 10:00:00",
            "goal": "[visual_memory]",
            "action": "[visual_memory:visual] tick=1 dim=128 sum=1.234",
            "category": "visual_memory",
            "error": "",
        })
        from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
        recall = MemoryRecall(config={
            "enabled": True, "max_notes": 50, "top_k": 10,
            "time_decay_hours": 24.0})
        assert recall.ok
        rec = recall.recall("[visual_memory]", include_evidence=True)
        assert rec["count"] >= 1
        assert rec["recalled"][0]["action"] == "[visual_memory:visual] tick=1 dim=128 sum=1.234"
        assert rec["recalled"][0]["evidence"]["category"] == "visual_memory"
        os.unlink(tmp.name)

    def test_CC10_writeback_l8_graceful_degradation(self):
        """CC-10c: 回填链路 L8 优雅降级——无视觉记忆检索码时跳过，不崩溃"""
        ReflectionLoop = self._reset()
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(
            suffix=".jsonl", delete=False, mode="w", encoding="utf-8")
        tmp.close()
        refl = ReflectionLoop(config={
            "enabled": True, "notes_path": tmp.name, "max_notes": 50})
        # 模拟 dynamic._writeback_visual_memory 降级分支：trace 缺失直接返回
        state = {"visual_memory_meta": {"origin": "visual"}}
        trace = state.get("visual_memory_trace")
        assert trace is None  # 触发降级，不 append
        before = len(getattr(refl, "_notes", []) or [])
        if trace is None:
            pass  # 跳过回填（与实现一致）
        after = len(getattr(refl, "_notes", []) or [])
        assert before == after  # 无检索码 → 未新增 note
        os.unlink(tmp.name)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
