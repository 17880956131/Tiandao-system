# -*- coding: utf-8 -*-
"""
ReflectionSignature — 统一反思层状态签名协议

借鉴塔珀公式的"自指性 + 位运算"特性：为 L3 和 L4 两套 ReflectionEngine
引入统一的状态签名协议，使得跨层反思可以比对"同一个自我状态"。

参考文档：METACOGNITION_SELF_REFERENCE_OPTIMIZATION.md §3 M3
"""

from typing import Protocol, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class ReflectionSignature:
    """
    反思状态签名 — L3 和 L4 反思引擎的统一签名协议

    实现塔珀公式"公式画出自身"特性的工程映射：
    - 塔珀公式：公式画出自身
    - 本实现：L3 反思结果能被 L4 反思"看到"

    签名字段：
    - fingerprint: 来自 M1 的 SelfStateFingerprinter，唯一标识自我状态
    - layer: 来源层 ("L3" | "L4")
    - error_type: 错误类型分类
    - root_cause: 根因类型
    - timestamp: 时间戳
    - severity: 严重程度 (0.0~1.0)
    """

    fingerprint: int
    layer: str
    error_type: str
    root_cause: str
    timestamp: float
    severity: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)


class CrossLayerSignatureComparator:
    """
    跨层签名比对器 — 比对 L3 和 L4 的反思签名

    用途：当 L3 和 L4 都触发反思时，快速判断是否为"同一个问题的跨层表现"
    """

    def __init__(self, similarity_threshold: float = 0.8, 
                 dissimilarity_threshold: float = 0.3):
        self.similarity_threshold = similarity_threshold
        self.dissimilarity_threshold = dissimilarity_threshold

    def compare(self, signature1: ReflectionSignature,
                signature2: ReflectionSignature) -> Dict[str, Any]:
        """
        比对两个反思签名

        Args:
            signature1: 第一个签名（通常来自 L3）
            signature2: 第二个签名（通常来自 L4）

        Returns:
            {
                'same_self': bool,           # 是否为同一自我状态
                'same_root_cause': bool,      # 是否为同一根因
                'same_error_type': bool,      # 是否为同一错误类型
                'overall_similarity': float,  # 总体相似度 (0.0~1.0)
                'match': bool                 # 是否匹配（总体相似度 > threshold）
            }
        """
        same_self = signature1.fingerprint == signature2.fingerprint
        same_root_cause = signature1.root_cause == signature2.root_cause
        same_error_type = signature1.error_type == signature2.error_type

        weights = {
            'fingerprint': 0.5,
            'root_cause': 0.3,
            'error_type': 0.2
        }

        similarity = (
            weights['fingerprint'] * same_self +
            weights['root_cause'] * same_root_cause +
            weights['error_type'] * same_error_type
        )

        match = similarity >= self.similarity_threshold
        dissimilar = similarity < self.dissimilarity_threshold

        return {
            'same_self': same_self,
            'same_root_cause': same_root_cause,
            'same_error_type': same_error_type,
            'overall_similarity': similarity,
            'match': match,
            'dissimilar': dissimilar,
            'layer_pair': f"{signature1.layer}-{signature2.layer}"
        }

    def batch_compare(self, signatures_l3: list,
                      signatures_l4: list) -> list:
        """
        批量比对 L3 和 L4 的签名列表

        Returns:
            比对结果列表，按相似度降序排列
        """
        results = []
        for sig_l3 in signatures_l3:
            for sig_l4 in signatures_l4:
                result = self.compare(sig_l3, sig_l4)
                results.append(result)

        results.sort(key=lambda x: x['overall_similarity'], reverse=True)
        return results


__all__ = ['ReflectionSignature', 'CrossLayerSignatureComparator']


if __name__ == "__main__":
    print("=" * 70)
    print("🔗 ReflectionSignature — 统一反思层状态签名协议 Demo")
    print("=" * 70)

    sig_l3 = ReflectionSignature(
        fingerprint=1234567890,
        layer="L3",
        error_type="data_mismatch",
        root_cause="input_data",
        timestamp=1234567890.0,
        severity=0.8,
        metadata={"reflection_id": "reflection_001"}
    )

    sig_l4_same = ReflectionSignature(
        fingerprint=1234567890,
        layer="L4",
        error_type="data_mismatch",
        root_cause="input_data",
        timestamp=1234567891.0,
        severity=0.7,
        metadata={"reflection_id": "reflection_002"}
    )

    sig_l4_diff = ReflectionSignature(
        fingerprint=9876543210,
        layer="L4",
        error_type="logic_error",
        root_cause="process_logic",
        timestamp=1234567892.0,
        severity=0.9,
        metadata={"reflection_id": "reflection_003"}
    )

    print(f"\n📊 L3 签名:")
    print(f"   指纹: {hex(sig_l3.fingerprint)}")
    print(f"   层: {sig_l3.layer}")
    print(f"   错误类型: {sig_l3.error_type}")
    print(f"   根因: {sig_l3.root_cause}")

    print(f"\n📊 L4 签名（同根因）:")
    print(f"   指纹: {hex(sig_l4_same.fingerprint)}")
    print(f"   层: {sig_l4_same.layer}")
    print(f"   错误类型: {sig_l4_same.error_type}")
    print(f"   根因: {sig_l4_same.root_cause}")

    print(f"\n📊 L4 签名（异根因）:")
    print(f"   指纹: {hex(sig_l4_diff.fingerprint)}")
    print(f"   层: {sig_l4_diff.layer}")
    print(f"   错误类型: {sig_l4_diff.error_type}")
    print(f"   根因: {sig_l4_diff.root_cause}")

    comparator = CrossLayerSignatureComparator()

    result_same = comparator.compare(sig_l3, sig_l4_same)
    result_diff = comparator.compare(sig_l3, sig_l4_diff)

    print(f"\n🔍 L3 vs L4 (同根因):")
    print(f"   同一自我: {'✅' if result_same['same_self'] else '❌'}")
    print(f"   同一根因: {'✅' if result_same['same_root_cause'] else '❌'}")
    print(f"   同一错误类型: {'✅' if result_same['same_error_type'] else '❌'}")
    print(f"   总体相似度: {result_same['overall_similarity']:.4f}")
    print(f"   是否匹配: {'✅' if result_same['match'] else '❌'}")

    print(f"\n🔍 L3 vs L4 (异根因):")
    print(f"   同一自我: {'✅' if result_diff['same_self'] else '❌'}")
    print(f"   同一根因: {'✅' if result_diff['same_root_cause'] else '❌'}")
    print(f"   同一错误类型: {'✅' if result_diff['same_error_type'] else '❌'}")
    print(f"   总体相似度: {result_diff['overall_similarity']:.4f}")
    print(f"   是否匹配: {'✅' if result_diff['match'] else '❌'}")
    print(f"   是否不相似: {'✅' if result_diff['dissimilar'] else '❌'}")

    print("\n✅ ReflectionSignature Demo 完成")
