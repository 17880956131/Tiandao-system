# -*- coding: utf-8 -*-
"""
SelfStateFingerprinter — 自指状态指纹器

借鉴塔珀公式的 k 值编码思想：用一个紧凑标量唯一编码高维自我状态，
使得"当前自我"与"历史自我"可以 O(1) 比对。

参考文档：METACOGNITION_SELF_REFERENCE_OPTIMIZATION.md §3 M1
"""

import hashlib
import json
import xxhash
from typing import Dict, Any, Tuple, Optional
from collections import OrderedDict

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


class SelfStateFingerprinter(BaseModule):
    """
    自指状态指纹器 — 将高维自我状态编码为紧凑哈希指纹

    实现塔珀公式"通用编码"特性的工程映射：
    - 塔珀公式：106×17 位图 → 大整数 k
    - 本实现：self_mirror 状态字典 → 64bit 哈希指纹

    支持三种算法：
    - simhash：适用于文本/向量数据，抗噪声能力强
    - xxhash：速度最快，纯整数哈希
    - md5：兼容性好，128bit（截断为64bit）
    """

    def __init__(self, algorithm: str = "xxhash"):
        super().__init__(name='SelfStateFingerprinter')
        self.algorithm = algorithm.lower()
        self._validate_algorithm()

    def _validate_algorithm(self):
        valid = ["simhash", "xxhash", "md5"]
        if self.algorithm not in valid:
            raise ValueError(f"Invalid algorithm '{self.algorithm}'. Valid: {valid}")

    def compute(self, state_dict: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """
        计算状态字典的指纹

        Args:
            state_dict: 自我状态字典，含 perception_data/understanding/contradictions/plan 等

        Returns:
            (fingerprint: int, metadata: dict)
                - fingerprint: 64bit 整数指纹
                - metadata: 记录各字段的贡献度和处理信息
        """
        normalized = self._normalize(state_dict)
        serialized = self._serialize(normalized)
        fingerprint = self._hash(serialized)
        metadata = self._compute_metadata(state_dict, normalized, fingerprint)
        return fingerprint, metadata

    def _normalize(self, state_dict: Dict[str, Any]) -> OrderedDict:
        """标准化状态字典：排序键、处理嵌套结构、转换不可哈希类型"""
        def normalize_value(value):
            if isinstance(value, dict):
                return self._normalize(value)
            elif isinstance(value, (list, tuple)):
                return tuple(normalize_value(v) for v in value)
            elif isinstance(value, (int, float, str, bool, type(None))):
                return value
            else:
                try:
                    return str(value)
                except Exception as e:
                    _logger.warning("normalize_value 执行失败: %s", e)
                    return repr(value)

        return OrderedDict(sorted([
            (k, normalize_value(v))
            for k, v in state_dict.items()
        ]))

    def _serialize(self, normalized: OrderedDict) -> bytes:
        """序列化标准化后的字典为字节流"""
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode('utf-8')

    def _hash(self, data: bytes) -> int:
        """根据选择的算法计算哈希值"""
        if self.algorithm == "xxhash":
            return xxhash.xxh64(data).intdigest()
        elif self.algorithm == "md5":
            h = hashlib.md5(data).digest()
            return int.from_bytes(h[:8], 'big')
        elif self.algorithm == "simhash":
            return self._simhash(data)
        return 0

    def _simhash(self, data: bytes) -> int:
        """简化版 SimHash 实现（64bit）"""
        features = self._extract_features(data)
        weights = [0] * 64

        for feature, weight in features:
            h = xxhash.xxh64(feature).intdigest()
            for i in range(64):
                if h & (1 << i):
                    weights[i] += weight
                else:
                    weights[i] -= weight

        fingerprint = 0
        for i in range(64):
            if weights[i] > 0:
                fingerprint |= (1 << i)

        return fingerprint

    def _extract_features(self, data: bytes) -> list:
        """从字节数据中提取特征（用于 SimHash）"""
        text = data.decode('utf-8', errors='ignore')
        features = []
        words = text.split()
        for i, word in enumerate(words):
            if len(word) >= 2:
                features.append((word.encode('utf-8'), 1))
        for i in range(len(words) - 1):
            bigram = (words[i] + " " + words[i+1]).encode('utf-8')
            features.append((bigram, 0.5))
        return features

    def _compute_metadata(self, original: Dict[str, Any], 
                          normalized: OrderedDict, 
                          fingerprint: int) -> Dict[str, Any]:
        """计算元数据：字段贡献度、处理信息"""
        field_contributions = {}
        total_fields = len(normalized)
        if total_fields > 0:
            for key in normalized:
                field_contributions[key] = {
                    'present': key in original,
                    'type': type(original.get(key)).__name__ if key in original else 'missing',
                    'contribution_ratio': 1.0 / total_fields
                }

        return {
            'algorithm': self.algorithm,
            'fingerprint_hex': hex(fingerprint),
            'field_count': total_fields,
            'fields': field_contributions,
            'fingerprint_bits': bin(fingerprint).count('1')
        }

    def compare(self, fingerprint1: int, fingerprint2: int) -> Dict[str, float]:
        """
        比较两个指纹的相似度

        Returns:
            包含汉明距离和相似度分数的字典
        """
        xor = fingerprint1 ^ fingerprint2
        hamming_distance = bin(xor).count('1')
        max_bits = 64
        similarity = 1.0 - (hamming_distance / max_bits)

        return {
            'hamming_distance': hamming_distance,
            'similarity': similarity,
            'match': fingerprint1 == fingerprint2
        }

    def compute_fingerprint(self, state_dict: Dict[str, Any]) -> int:
        """便捷方法：只返回指纹"""
        return self.compute(state_dict)[0]


__all__ = ['SelfStateFingerprinter']


if __name__ == "__main__":
    print("=" * 70)
    print("🧠 SelfStateFingerprinter — 自指状态指纹器 Demo")
    print("=" * 70)

    fingerprinter = SelfStateFingerprinter(algorithm="xxhash")

    state1 = {
        'perception_data': {'visual': [1.0, 2.0, 3.0], 'audio': [0.5, 0.6]},
        'understanding': {'concepts': ['苹果', '红色', '水果'], 'confidence': 0.85},
        'contradictions': [],
        'plan': {'action': 'move', 'target': 'fruit_bowl'},
        'timestamp': 1234567890.123
    }

    state2 = {
        'perception_data': {'visual': [1.0, 2.0, 3.0], 'audio': [0.5, 0.6]},
        'understanding': {'concepts': ['苹果', '红色', '水果'], 'confidence': 0.85},
        'contradictions': [],
        'plan': {'action': 'move', 'target': 'fruit_bowl'},
        'timestamp': 1234567890.123
    }

    state3 = {
        'perception_data': {'visual': [1.0, 2.0, 3.0], 'audio': [0.5, 0.6]},
        'understanding': {'concepts': ['香蕉', '黄色', '水果'], 'confidence': 0.9},
        'contradictions': ['颜色矛盾'],
        'plan': {'action': 'eat', 'target': 'banana'},
        'timestamp': 1234567890.456
    }

    fp1, meta1 = fingerprinter.compute(state1)
    fp2, meta2 = fingerprinter.compute(state2)
    fp3, meta3 = fingerprinter.compute(state3)

    print(f"\n📊 状态1指纹: {hex(fp1)}")
    print(f"   元数据: 字段数={meta1['field_count']}, 算法={meta1['algorithm']}")

    print(f"\n📊 状态2指纹: {hex(fp2)}")
    print(f"   元数据: 字段数={meta2['field_count']}, 算法={meta2['algorithm']}")

    print(f"\n📊 状态3指纹: {hex(fp3)}")
    print(f"   元数据: 字段数={meta3['field_count']}, 算法={meta3['algorithm']}")

    comp12 = fingerprinter.compare(fp1, fp2)
    comp13 = fingerprinter.compare(fp1, fp3)

    print(f"\n🔍 状态1 vs 状态2 (相同状态):")
    print(f"   汉明距离: {comp12['hamming_distance']}")
    print(f"   相似度: {comp12['similarity']:.4f}")
    print(f"   是否匹配: {'✅' if comp12['match'] else '❌'}")

    print(f"\n🔍 状态1 vs 状态3 (不同状态):")
    print(f"   汉明距离: {comp13['hamming_distance']}")
    print(f"   相似度: {comp13['similarity']:.4f}")
    print(f"   是否匹配: {'✅' if comp13['match'] else '❌'}")

    print("\n✅ SelfStateFingerprinter Demo 完成")
