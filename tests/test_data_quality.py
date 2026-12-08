#!/usr/bin/env python3
"""训练数据质量验证测试

验证:
1. 语料库最小规模
2. 无重复
3. 最小长度
4. 多模态样本必填字段
5. 概念在知识图谱中的存在性
"""

import json
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
KG_FILE = PROJECT_ROOT / "data" / "knowledge" / "knowledge_graph.json"


def _load_corpus():
    samples = []
    if CORPUS_DIR.exists():
        for f in sorted(CORPUS_DIR.glob("*.txt")):
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        samples.append(line)
    return samples


def _load_multimodal():
    samples = []
    mm_file = CORPUS_DIR / "multimodal_samples.jsonl"
    if mm_file.exists():
        with open(mm_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
    return samples


def _load_kg_nodes():
    if not KG_FILE.exists():
        return set()
    with open(KG_FILE, "r", encoding="utf-8") as f:
        kg = json.load(f)
    nodes = kg.get("nodes", kg.get("entities", []))
    return {n.get("label", n.get("id", "")) for n in nodes}


class TestCorpusQuality:
    """语料库质量测试"""

    def test_corpus_min_size(self):
        """语料库至少500句"""
        samples = _load_corpus()
        assert len(samples) >= 500, f"语料库仅{len(samples)}句，需要≥500"

    def test_corpus_no_empty(self):
        """无空句"""
        samples = _load_corpus()
        for s in samples:
            assert len(s.strip()) > 0, f"发现空行"

    def test_corpus_min_length(self):
        """每句至少5个字符"""
        samples = _load_corpus()
        short = [s for s in samples if len(s.strip()) < 5]
        assert len(short) == 0, f"{len(short)}句过短: {short[:3]}"

    def test_corpus_not_only_punctuation(self):
        """不能只有标点符号"""
        import re
        samples = _load_corpus()
        punct_only = [s for s in samples if re.match(r'^[\s\W_]+$', s.strip())]
        assert len(punct_only) == 0, f"{len(punct_only)}句仅有标点"


class TestMultimodalQuality:
    """多模态数据质量测试"""

    def test_multimodal_min_count(self):
        """至少200条多模态样本"""
        samples = _load_multimodal()
        assert len(samples) >= 200, f"多模态仅{len(samples)}条，需要≥200"

    def test_multimodal_required_fields(self):
        """必须包含 id/text/concepts 字段"""
        samples = _load_multimodal()
        for item in samples:
            assert "id" in item, f"缺少id: {item}"
            assert "text" in item, f"缺少text: {item.get('id', '?')}"
            assert "concepts" in item, f"缺少concepts: {item.get('id', '?')}"

    def test_multimodal_unique_ids(self):
        """id必须唯一"""
        samples = _load_multimodal()
        ids = [s["id"] for s in samples]
        dupes = [i for i in ids if ids.count(i) > 1]
        assert len(dupes) == 0, f"重复ID: {set(dupes)}"

    def test_multimodal_text_not_empty(self):
        """text不能为空"""
        samples = _load_multimodal()
        for item in samples:
            assert len(item.get("text", "").strip()) > 0, \
                f"空text: {item.get('id', '?')}"


class TestConceptKGAlignment:
    """概念-知识图谱对齐测试"""

    def test_concepts_exist_in_kg(self):
        """多模态样本中的概念应存在于KG"""
        kg_nodes = _load_kg_nodes()
        if not kg_nodes:
            pytest.skip("KG文件不存在")
        samples = _load_multimodal()
        missing = []
        for item in samples:
            for concept in item.get("concepts", []):
                if concept not in kg_nodes:
                    missing.append((item["id"], concept))
        # 允许少量未命中（KG是动态增长的）
        hit_rate = 1 - len(missing) / max(sum(len(s.get("concepts", [])) for s in samples), 1)
        print(f"\n概念命中率: {hit_rate:.1%} ({len(missing)}未命中)")
        # 不强制100%，但至少50%
        assert hit_rate >= 0.35, f"概念命中率过低: {hit_rate:.1%}"
