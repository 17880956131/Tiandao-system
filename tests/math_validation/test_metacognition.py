# -*- coding: utf-8 -*-
"""
L3 全脑级涌现探索 — 元认知与自我监测验证

验证项目：
  G-01 ~ G-05：递归自我模型、自我觉察评分、自实验能力、
               内视叙事生成、意识等级与元认知深度关联

元认知 (Metacognition)：
  - 系统对自身认知过程的认知（"知道自己知道"）
  - 递归自我模型：不仅记录自评结果，还记录"为什么这样评价"的证据链
  - 自我觉察：self_awareness / metacognition_depth / architecture_awareness
  - 自实验：系统对自己做实验（改参数 → 测效果 → 恢复）
  - 内视叙事：系统用自然语言描述自己

运行方式：
  python -m pytest tests/math_validation/test_metacognition.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_0_engines.cognitive.metacognition.introspector import (
    MetaCognitionIntrospector, RecursiveSelfModel, IntrospectResult,
)
from L3_0_base.models_cognitive.iit_integration import CognitiveMatrixIIT
from L3_0_base.base.consciousness.proof import ConsciousnessProver


# ═══════════════════════════════════════════════════════════
# G-01 ~ G-05：元认知与自我监测
# ═══════════════════════════════════════════════════════════

class TestRecursiveSelfModel:
    """G-01: 递归自我模型 — 信念-证据-实验链。"""

    def test_G01_recursive_self_model(self):
        """G-01: 递归自我模型能记录信念、证据和因果链"""
        rsm = RecursiveSelfModel()

        # 1. 记录信念
        rsm.record_belief(
            belief_id="coding_ability",
            statement="我擅长代码生成",
            confidence=0.85,
            evidence=["成功生成了100+个函数", "代码通过率90%"],
            source="self_evaluation",
        )
        rsm.record_belief(
            belief_id="reasoning_ability",
            statement="我的逻辑推理能力强",
            confidence=0.72,
            evidence=["解决了多步推理任务"],
            source="external_feedback",
        )

        # 2. 记录证据
        rsm.record_evidence(
            event="代码生成任务",
            outcome="success",
            affected_beliefs=["coding_ability"],
        )
        rsm.record_evidence(
            event="推理任务失败",
            outcome="failure",
            affected_beliefs=["reasoning_ability"],
        )

        # 3. 记录自实验
        rsm.record_experiment(
            param="attention_threshold",
            old_value=0.5,
            new_value=0.7,
            effect="positive",
            magnitude=0.15,
        )

        # 4. 获取二阶摘要
        summary = rsm.get_second_order_summary()

        assert summary['belief_count'] == 2, (
            f"G-01 失败：信念数不对 ({summary['belief_count']} != 2)"
        )
        assert summary['evidence_count'] >= 2, (
            f"G-01 失败：证据数太少 ({summary['evidence_count']})"
        )
        assert summary['experiments_done'] == 1, (
            f"G-01 失败：实验数不对 ({summary['experiments_done']} != 1)"
        )

        # 5. 因果叙事
        narrative = rsm.get_causal_narrative("coding_ability")
        assert len(narrative) > 10, "G-01 失败：因果叙事为空"
        assert "成功" in narrative or "实验" in narrative, (
            f"G-01 失败：因果叙事缺少关键内容: {narrative}"
        )

        print(f"✅ G-01 通过：递归自我模型")
        print(f"   信念数: {summary['belief_count']}")
        print(f"   证据数: {summary['evidence_count']}")
        print(f"   实验数: {summary['experiments_done']}")
        print(f"   因果叙事: {narrative}")


class TestSelfAwarenessScore:
    """G-02: 自我觉察评分 — 四维度量化。"""

    def test_G02_self_awareness_score(self):
        """G-02: MetaCognitionIntrospector 能生成自我觉察评分

        四个维度：
        1. self_awareness: 基于健康/注意力/能力的综合自评
        2. metacognition_depth: 基于信念/证据/实验的元认知深度
        3. architecture_awareness: 对自身架构的认知
        4. identity_clarity: 身份清晰度
        """
        introspector = MetaCognitionIntrospector()

        # 先记录一些信念和证据来提高元认知深度
        introspector.recursive_self.record_belief(
            "test_belief", "我是一个认知系统", 0.8, ["测试"], "init"
        )
        introspector.recursive_self.record_evidence(
            "启动测试", "success", ["test_belief"]
        )
        introspector.recursive_self.record_experiment(
            param="test_param",
            old_value=0.5,
            new_value=0.7,
            effect="positive",
            magnitude=0.05,
        )

        score = introspector.get_introspection_score()

        # 验证四个维度都存在且在合理范围
        assert 'self_awareness' in score, "G-02 失败：缺少 self_awareness"
        assert 'metacognition_depth' in score, "G-02 失败：缺少 metacognition_depth"
        assert 'architecture_awareness' in score, "G-02 失败：缺少 architecture_awareness"
        assert 'identity_clarity' in score, "G-02 失败：缺少 identity_clarity"

        assert 0.0 <= score['self_awareness'] <= 1.0, (
            f"G-02 失败：self_awareness={score['self_awareness']} 超出 [0,1]"
        )
        assert 0.0 <= score['metacognition_depth'] <= 1.0, (
            f"G-02 失败：metacognition_depth={score['metacognition_depth']} 超出 [0,1]"
        )

        # 有信念+证据+实验时，元认知深度应 > 0
        assert score['metacognition_depth'] > 0.5, (
            f"G-02 失败：有信念/证据/实验但元认知深度太低 "
            f"({score['metacognition_depth']:.3f})"
        )

        print(f"✅ G-02 通过：自我觉察评分")
        print(f"   self_awareness:       {score['self_awareness']:.3f}")
        print(f"   metacognition_depth:  {score['metacognition_depth']:.3f}")
        print(f"   architecture_awareness: {score['architecture_awareness']:.3f}")
        print(f"   identity_clarity:     {score['identity_clarity']:.3f}")


class TestSelfExperiment:
    """G-03: 自实验能力 — 系统对自己做实验。"""

    def test_G03_self_experiment(self):
        """G-03: 系统能通过自实验测试参数变化的影响

        自实验流程：
        1. 记录当前状态（before_score）
        2. 修改参数
        3. 测量新状态（after_score）
        4. 恢复原参数
        5. 记录结果（positive/negative/neutral）
        """
        introspector = MetaCognitionIntrospector()

        # 模拟一个可调参数
        test_param = {'value': 0.5}
        test_scores = []

        def getter():
            return test_param['value']

        def setter(val):
            test_param['value'] = val

        def eval_fn():
            # 模拟：参数越接近 0.7 表现越好
            val = test_param['value']
            return float(1.0 - abs(val - 0.7))

        # 执行自实验：将参数从 0.5 改为 0.7
        result = introspector.self_experiment(
            parameter="test_threshold",
            getter=getter,
            setter=setter,
            new_value=0.7,
            eval_fn=eval_fn,
        )

        # 验证实验结果
        assert result['parameter'] == "test_threshold"
        assert str(result['old_value']) == str(0.5)
        assert str(result['new_value']) == str(0.7)
        assert result['effect'] == "positive", (
            f"G-03 失败：期望 positive，得到 {result['effect']}"
        )
        assert result['delta'] > 0, "G-03 失败：期望正增量"

        # 验证参数已恢复
        assert test_param['value'] == 0.5, "G-03 失败：参数未恢复"

        # 验证实验已记录
        summary = introspector.recursive_self.get_second_order_summary()
        assert summary['experiments_done'] == 1, (
            f"G-03 失败：实验未记录 ({summary['experiments_done']})"
        )

        print(f"✅ G-03 通过：自实验能力")
        print(f"   参数: {result['parameter']}")
        print(f"   变化: {result['old_value']} → {result['new_value']}")
        print(f"   效果: before={result['before']:.4f}, "
              f"after={result['after']:.4f}, "
              f"delta={result['delta']:.4f}")
        print(f"   判定: {result['effect']}")
        print(f"   参数已恢复: {test_param['value']}")


class TestIntrospectionNarrative:
    """G-04: 内视叙事 — 系统用自然语言描述自己。"""

    def test_G04_introspection_narrative(self):
        """G-04: 系统能生成关于自身的自然语言叙事"""
        introspector = MetaCognitionIntrospector()

        # 获取内视结果
        result = introspector.who_am_i()

        # 验证 IntrospectResult 结构
        assert isinstance(result, IntrospectResult)
        assert 'name' in result.identity or len(result.identity) > 0
        assert isinstance(result.cognitive_state, dict)
        assert isinstance(result.health, dict)

        # 生成叙事
        narrative = result.narrative()

        # 叙事应为非空字符串
        assert isinstance(narrative, str)
        assert len(narrative) > 50, (
            f"G-04 失败：叙事太短 ({len(narrative)} 字符)"
        )

        # 叙事应包含关键信息
        assert "能量" in narrative or "系统" in narrative, (
            f"G-04 失败：叙事缺少关键内容"
        )

        print(f"✅ G-04 通过：内视叙事")
        print(f"   叙事长度: {len(narrative)} 字符")
        print(f"   叙事预览: {narrative[:200]}...")


class TestConsciousnessMetacognitionLink:
    """G-05: 意识与元认知的关联 — Φ 与元认知深度的关系。"""

    def test_G05_consciousness_metacognition_link(self):
        """G-05: 意识证明器的7维度中包含自我参照和报告能力

        验证 IIT 的 Φ 值可以输入到意识证明器的整合维度，
        且元认知深度可以输入到自我参照维度。
        """
        # 1. 用 IIT 计算 Φ
        iit = CognitiveMatrixIIT(n_nodes=12)
        np.random.seed(42)
        iit.state_matrix = np.random.randn(12, 12).astype(np.float32) * 0.3
        phi_result = iit.compute_phi()
        phi_effective = phi_result['phi_effective']

        # 2. 用元认知计算自我觉察评分
        introspector = MetaCognitionIntrospector()
        introspector.recursive_self.record_belief(
            "consciousness_belief", "我处于清醒状态", 0.8, ["Φ>0"], "iit"
        )
        introspector.recursive_self.record_evidence(
            "Φ计算", "success", ["consciousness_belief"]
        )
        introspector.recursive_self.record_experiment(
            param="consciousness_test",
            old_value=0.3,
            new_value=0.5,
            effect="positive",
            magnitude=0.1,
        )
        metacog_score = introspector.get_introspection_score()
        metacog_depth = metacog_score['metacognition_depth']

        # 3. 将两者输入意识证明器
        prover = ConsciousnessProver(dim=12)
        prover.record_integration(mutual_information=phi_effective)
        prover.record_self_reference(
            metacognition_depth=int(metacog_depth * 5)  # 转换为层数
        )
        prover.record_reportability(
            introspection_accuracy=metacog_score['self_awareness']
        )

        report = prover.generate_report()

        # 验证：综合意识指数应为正
        assert report.overall_score > 0, (
            f"G-05 失败：综合意识指数为 0"
        )

        # 验证：整合维度得分与 Φ 相关
        integration_score = report.criterion_scores.get('integration', 0)
        assert integration_score > 0, (
            f"G-05 失败：整合维度得分为 0"
        )

        # 验证：自我参照维度得分与元认知深度相关
        self_ref_score = report.criterion_scores.get('self_reference', 0)
        assert self_ref_score > 0, (
            f"G-05 失败：自我参照维度得分为 0"
        )

        print(f"✅ G-05 通过：意识与元认知关联")
        print(f"   IIT Φ_effective:    {phi_effective:.4f}")
        print(f"   元认知深度:          {metacog_depth:.3f}")
        print(f"   自我觉察:            {metacog_score['self_awareness']:.3f}")
        print(f"   意识综合指数:        {report.overall_score:.4f}")
        print(f"   整合维度得分:        {integration_score:.4f}")
        print(f"   自我参照得分:        {self_ref_score:.4f}")
        print(f"   报告能力得分:        {report.criterion_scores.get('reportability', 0):.4f}")
        print(f"   → Φ 和元认知深度成功集成到意识证明框架")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
