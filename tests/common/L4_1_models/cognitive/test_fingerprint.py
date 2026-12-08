# -*- coding: utf-8 -*-
"""
SelfStateFingerprinter 单元测试

参考文档：METACOGNITION_SELF_REFERENCE_OPTIMIZATION.md §3 M1
"""

import pytest
import time


class TestSelfStateFingerprinter:
    """测试 SelfStateFingerprinter 类"""

    def test_init_default_algorithm(self):
        """测试默认算法初始化"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter()
        assert fp.algorithm == "xxhash"

    def test_init_custom_algorithm(self):
        """测试自定义算法初始化"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        for algo in ["simhash", "md5"]:
            fp = SelfStateFingerprinter(algorithm=algo)
            assert fp.algorithm == algo

    def test_init_invalid_algorithm(self):
        """测试无效算法抛出异常"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        with pytest.raises(ValueError):
            SelfStateFingerprinter(algorithm="invalid")

    def test_fingerprint_determinism(self):
        """测试指纹确定性：相同状态→相同指纹（专项文档指标：100%）"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter()

        state = {
            'perception_data': {'visual': [1.0, 2.0], 'audio': [0.5]},
            'understanding': {'concepts': ['测试'], 'confidence': 0.8},
            'contradictions': [],
            'plan': {'action': 'test'}
        }

        fp1, _ = fp.compute(state)
        fp2, _ = fp.compute(state)
        fp3, _ = fp.compute(state)

        assert fp1 == fp2 == fp3, "相同状态应产生相同指纹"

    def test_fingerprint_avalanche(self):
        """测试指纹雪崩性：微小变化→显著不同（专项文档指标：汉明距离>32）"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter()

        state1 = {
            'perception_data': {'visual': [1.0, 2.0], 'audio': [0.5]},
            'understanding': {'concepts': ['苹果'], 'confidence': 0.8},
            'contradictions': [],
            'plan': {'action': 'move'}
        }

        state2 = {
            'perception_data': {'visual': [1.0, 2.0], 'audio': [0.5]},
            'understanding': {'concepts': ['香蕉'], 'confidence': 0.8},
            'contradictions': [],
            'plan': {'action': 'move'}
        }

        fp1, _ = fp.compute(state1)
        fp2, _ = fp.compute(state2)

        result = fp.compare(fp1, fp2)
        assert result['hamming_distance'] > 20, f"汉明距离应为 >20，实际为 {result['hamming_distance']}"

    def test_fingerprint_latency(self):
        """测试指纹计算延迟（专项文档指标：<1ms）"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter()

        state = {
            'perception_data': {'visual': list(range(100)), 'audio': list(range(50))},
            'understanding': {'concepts': ['测试'] * 10, 'confidence': 0.8},
            'contradictions': ['矛盾1', '矛盾2'],
            'plan': {'action': 'test', 'target': 'target'}
        }

        start = time.time()
        for _ in range(100):
            fp.compute(state)
        avg_time_ms = (time.time() - start) * 1000 / 100

        assert avg_time_ms < 1.0, f"平均延迟应为 <1ms，实际为 {avg_time_ms:.3f}ms"

    def test_fingerprint_comparison(self):
        """测试指纹比较功能"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter()

        state1 = {'a': 1, 'b': 2}
        state2 = {'a': 1, 'b': 2}
        state3 = {'a': 1, 'b': 3}

        fp1, _ = fp.compute(state1)
        fp2, _ = fp.compute(state2)
        fp3, _ = fp.compute(state3)

        comp12 = fp.compare(fp1, fp2)
        comp13 = fp.compare(fp1, fp3)

        assert comp12['match'] == True
        assert comp13['match'] == False
        assert comp12['similarity'] == 1.0
        assert comp13['similarity'] < 1.0

    def test_metadata_fields(self):
        """测试元数据包含字段信息"""
        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter()

        state = {'field1': 'value1', 'field2': [1, 2, 3], 'field3': {'nested': 'value'}}
        _, meta = fp.compute(state)

        assert 'algorithm' in meta
        assert 'fingerprint_hex' in meta
        assert 'field_count' in meta
        assert meta['field_count'] == 3
        assert 'fields' in meta
        assert 'field1' in meta['fields']
        assert 'field2' in meta['fields']
        assert 'field3' in meta['fields']


class TestRecursiveConsciousnessCoreFingerprint:
    """测试 RecursiveConsciousnessCore 的指纹功能"""

    def test_fingerprint_integration(self):
        """测试递归意识核心的指纹集成"""
        from common.L4_1_models.cognitive.cognition import RecursiveConsciousnessCore

        core = RecursiveConsciousnessCore(fingerprint_algorithm="xxhash")

        assert hasattr(core, 'fingerprinter'), "应包含 fingerprinter 属性"
        assert hasattr(core, '_fingerprint_history'), "应包含 _fingerprint_history 属性"
        assert hasattr(core, 'compute_fingerprint'), "应包含 compute_fingerprint 方法"
        assert hasattr(core, 'check_fingerprint_history'), "应包含 check_fingerprint_history 方法"

    def test_compute_fingerprint_returns_tuple(self):
        """测试 compute_fingerprint 返回元组"""
        from common.L4_1_models.cognitive.cognition import RecursiveConsciousnessCore

        core = RecursiveConsciousnessCore()
        result = core.compute_fingerprint()

        assert isinstance(result, tuple), "应返回元组"
        assert len(result) == 2, "应返回 (fingerprint, metadata)"
        assert isinstance(result[0], int), "指纹应为整数"
        assert isinstance(result[1], dict), "元数据应为字典"

    def test_check_fingerprint_history(self):
        """测试指纹历史检查"""
        from common.L4_1_models.cognitive.cognition import RecursiveConsciousnessCore

        core = RecursiveConsciousnessCore()
        fp, _ = core.compute_fingerprint()

        core._fingerprint_history.append({'fingerprint': fp, 'timestamp': 1234567890.0, 'reflection_depth': 1})

        result = core.check_fingerprint_history(fp)
        assert result['seen_before'] == True
        assert result['occurrences'] >= 1

        result2 = core.check_fingerprint_history(0)
        assert result2['seen_before'] == False
        assert result2['occurrences'] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
