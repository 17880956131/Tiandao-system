# -*- coding: utf-8 -*-
r"""
深度阅读器 (DeepReader) — LLM Wiki 机制核心实现

[P210] 灵感来源: Karpathy 提出的 LLM Wiki 概念
  - 计算重心前置: 录入时深度阅读, 提问时轻查询
  - 三层架构: 原始素材层 → 维基展现层 → 模式约定层
  - 人类可读: 生成维基文章, 不只是向量

架构:
  Experience 输出 (感知向量)
    ↓
  DeepReader 深度阅读
    ├─ 提取核心概念 (concept extraction)
    ├─ 识别概念关系 (relation identification)
    └─ 生成概念摘要 (summary generation)
    ↓
  ArticleGenerator 生成维基文章 (人类可读)
    ↓
  ConceptLinker 更新知识图谱 (概念间链接)
    ↓
  Memory 支柱 (DynamicConceptHub + 知识图谱 + 文章)

设计原则 (遵循项目硬约束):
  - 动态激活, 优雅降级 (失败不崩溃)
  - 不硬编码, 配置驱动
  - 复用现有 DynamicConceptHub, 不重写
  - 单一职责 (本文件只做深度阅读)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import logging

logger = logging.getLogger(__name__)


class DeepReader:
    """[P210] 深度阅读器: 从感知输入提取概念和关系

    计算 RAG 的"后置" → LLM Wiki 的"前置"
    在 Experience 支柱输出后, Memory 支柱输入前执行
    """

    def __init__(self, concept_dim: int = 128, max_concepts: int = 8,
                 activation_threshold: float = 0.3):
        """
        Args:
            concept_dim: 概念向量维度 (与 DynamicConceptHub 的 wave_dim 对齐)
            max_concepts: 每次深度阅读最多提取的概念数
            activation_threshold: 概念激活阈值 (低于此值不提取)
        """
        self.concept_dim = concept_dim
        self.max_concepts = max_concepts
        self.activation_threshold = activation_threshold
        # [P212] 概念命名: 优先用项目 Qwen BPE tokenizer, 回退到语义化命名
        self._tokenizer = None
        self._token_vocab: List[str] = []
        self._name_index = 0
        self._init_tokenizer()

    def _init_tokenizer(self):
        """[P212] 初始化 tokenizer 用于概念命名 (不用 concept_0001 假概念)"""
        try:
            # 尝试加载项目 Qwen BPE tokenizer
            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            import os
            tok_json = str(PROJECT_ROOT / "configs" / "qwen_tokenizer.json")
            if os.path.exists(tok_json):
                bpe = QwenBPE.resolve(tokenizer_json=tok_json, cache_dir=None)
                if hasattr(bpe, 'id_to_token'):
                    self._token_vocab = [
                        bpe.id_to_token(i) for i in range(min(bpe.vocab_size, 10000))
                        if bpe.id_to_token(i)
                    ]
                    self._tokenizer = bpe
                    logger.info("[P212] DeepReader 加载 Qwen BPE: %d tokens",
                                len(self._token_vocab))
        except Exception as e:
            logger.info("[P212] Qwen BPE 不可用, 回退到语义化命名: %s", e)

    def _generate_concept_name(self, idx: int) -> str:
        """[P212] 生成概念名称 — 用真实 token 或语义化命名, 不用 concept_0001"""
        # 优先用 Qwen BPE token
        if self._token_vocab and idx < len(self._token_vocab):
            token = self._token_vocab[idx]
            # 清理 BPE 特殊字符 (如 ▁, </w>)
            clean = token.replace('▁', '').replace('</w>', '').replace('Ġ', '')
            if clean and len(clean) > 1:
                return f"token:{clean}"
        # 回退: 语义化命名 (不用 concept_0001)
        semantic_names = [
            "perception", "attention", "memory", "emotion",
            "reasoning", "planning", "language", "action",
            "awareness", "consciousness", "learning", "adaptation",
            "prediction", "feedback", "consolidation", "integration",
        ]
        if idx < len(semantic_names):
            return semantic_names[idx]
        return f"concept_group_{idx}"

    def read(self, experience_output: Any) -> Dict[str, Any]:
        """[P210] 深度阅读: 从 Experience 输出提取概念

        Args:
            experience_output: Experience 支柱的输出 (感知向量或张量)

        Returns:
            Dict: {
                'concepts': List[Dict],  # 提取的概念
                'relations': List[Dict], # 概念间关系
                'summary': str,          # 概念摘要
                'article': str,          # 维基文章
            }
        """
        try:
            # 1. 从 experience_output 提取概念
            concepts = self._extract_concepts(experience_output)

            # 2. 识别概念间关系
            relations = self._identify_relations(concepts)

            # 3. 生成摘要
            summary = self._generate_summary(concepts, relations)

            # 4. 生成维基文章 (人类可读)
            article = self._generate_article(concepts, relations, summary)

            return {
                'concepts': concepts,
                'relations': relations,
                'summary': summary,
                'article': article,
            }
        except Exception as e:
            logger.warning(f"[P210] DeepReader.read 失败, 优雅降级: {e}")
            return {'concepts': [], 'relations': [], 'summary': '', 'article': ''}

    def _extract_concepts(self, experience_output: Any) -> List[Dict[str, Any]]:
        """从感知输出提取核心概念

        策略: 找到激活值最高的 N 个维度作为概念
        """
        # 转换为 numpy 数组
        if isinstance(experience_output, (list, tuple)):
            vec = np.array(experience_output, dtype=np.float32)
        elif hasattr(experience_output, 'detach'):
            # PyTorch tensor
            vec = experience_output.detach().cpu().numpy().flatten()
        elif isinstance(experience_output, np.ndarray):
            vec = experience_output.flatten().astype(np.float32)
        else:
            # 标量或其他
            vec = np.array([float(experience_output)], dtype=np.float32)

        # 取绝对值 (激活强度)
        abs_vec = np.abs(vec)

        # 找到高于阈值的维度
        above_threshold = np.where(abs_vec >= self.activation_threshold)[0]

        # 按激活强度排序, 取前 max_concepts 个
        if len(above_threshold) > 0:
            sorted_idx = above_threshold[np.argsort(-abs_vec[above_threshold])]
            top_idx = sorted_idx[:self.max_concepts]
        else:
            top_idx = np.argsort(-abs_vec)[:self.max_concepts]

        concepts = []
        for i, idx in enumerate(top_idx):
            idx_int = int(idx)
            name = self._generate_concept_name(self._name_index + i)
            concepts.append({
                'name': name,
                'index': idx_int,
                'weight': float(abs_vec[idx_int]),
                'activation': float(vec[idx_int]),
            })

        # 更新命名池索引
        self._name_index += len(concepts)

        return concepts

    def _identify_relations(self, concepts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """识别概念间关系 (基于权重相似性)

        策略: 如果两个概念的权重接近, 认为它们有关系
        """
        relations = []
        n = len(concepts)
        if n < 2:
            return relations

        for i in range(n):
            for j in range(i + 1, n):
                w_i = concepts[i]['weight']
                w_j = concepts[j]['weight']
                # 关系强度 = 1 - 权重差的归一化
                max_w = max(w_i, w_j, 1e-6)
                strength = 1.0 - abs(w_i - w_j) / max_w
                if strength > 0.3:  # 只保留强度 > 0.3 的关系
                    relations.append({
                        'source': concepts[i]['name'],
                        'target': concepts[j]['name'],
                        'strength': float(strength),
                        'relation_type': 'co_active',  # 共激活关系
                    })

        return relations

    def _generate_summary(self, concepts: List[Dict[str, Any]],
                          relations: List[Dict[str, Any]]) -> str:
        """生成概念摘要"""
        if not concepts:
            return "无概念提取"

        parts = [f"提取 {len(concepts)} 个核心概念, {len(relations)} 个关系"]
        top_3 = concepts[:3]
        for c in top_3:
            parts.append(f"  {c['name']}: 权重={c['weight']:.3f}, 激活={c['activation']:.3f}")

        if relations:
            top_rel = relations[:2]
            for r in top_rel:
                parts.append(f"  {r['source']} ↔ {r['target']}: 强度={r['strength']:.3f}")

        return "\n".join(parts)

    def _generate_article(self, concepts: List[Dict[str, Any]],
                          relations: List[Dict[str, Any]],
                          summary: str) -> str:
        """[P210] 生成人类可读的维基文章

        这是 LLM Wiki 的核心: 知识不只存为向量, 还存为人类可读的文章
        """
        if not concepts:
            return ""

        lines = []
        lines.append("=" * 60)
        lines.append(f"维基文章: 概念群组 #{self._name_index}")
        lines.append("=" * 60)
        lines.append("")
        lines.append("## 概念清单")
        lines.append("")

        for i, c in enumerate(concepts):
            lines.append(f"{i+1}. **{c['name']}** (索引={c['index']})")
            lines.append(f"   - 权重: {c['weight']:.4f}")
            lines.append(f"   - 激活值: {c['activation']:.4f}")
            lines.append("")

        if relations:
            lines.append("## 概念关系")
            lines.append("")
            for r in relations:
                lines.append(f"- {r['source']} ↔ {r['target']}")
                lines.append(f"  关系类型: {r['relation_type']}")
                lines.append(f"  强度: {r['strength']:.4f}")
                lines.append("")

        lines.append("## 摘要")
        lines.append("")
        lines.append(summary)
        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)


class DeepReaderIntegrator:
    """[P210] 深度阅读集成器: 将 DeepReader 结果集成到 DynamicConceptHub

    职责:
      1. 调用 DeepReader.read() 进行深度阅读
      2. 将提取的概念写入 DynamicConceptHub
      3. 将维基文章写入 ConceptRecord.article
      4. 将概念关系写入知识图谱 (link_concepts)
    """

    def __init__(self, concept_hub: Any, deep_reader: Optional[DeepReader] = None):
        """
        Args:
            concept_hub: DynamicConceptHub 实例
            deep_reader: DeepReader 实例 (None 时自动创建)
        """
        self.concept_hub = concept_hub
        self.deep_reader = deep_reader or DeepReader()
        # 统计
        self._read_count = 0
        self._concept_count = 0
        self._article_count = 0
        self._link_count = 0

    def integrate(self, experience_output: Any) -> Dict[str, Any]:
        """[P210] 集成深度阅读结果到知识库

        Args:
            experience_output: Experience 支柱的输出

        Returns:
            Dict: 集成统计
        """
        # 1. 深度阅读
        result = self.deep_reader.read(experience_output)

        concepts = result.get('concepts', [])
        relations = result.get('relations', [])
        summary = result.get('summary', '')
        article = result.get('article', '')

        # 2. 写入概念到 DynamicConceptHub
        for c in concepts:
            # 检查概念是否已存在 (按 index 去重)
            existing = None
            for name, record in getattr(self.concept_hub, '_concepts', {}).items():
                if record.index == c['index']:
                    existing = name
                    break

            if existing:
                # 更新已有概念
                if article and not self.concept_hub.get_article(existing):
                    self.concept_hub.update_article(existing, article, summary)
                    self._article_count += 1
            else:
                # 新增概念 (带文章)
                self.concept_hub.add_concept(
                    name=c['name'],
                    index=c['index'],
                    weight=c['weight'],
                    article=article,
                    summary=summary,
                )
                self._concept_count += 1
                self._article_count += 1

        # 3. 写入关系到知识图谱
        for r in relations:
            success = self.concept_hub.link_concepts(
                source=r['source'],
                target=r['target'],
                strength=r['strength'],
            )
            if success:
                self._link_count += 1

        self._read_count += 1

        return {
            'read_count': self._read_count,
            'concepts_added': len(concepts),
            'relations_added': len(relations),
            'summary': summary,
            'article_generated': bool(article),
            'stats': {
                'total_concepts': self._concept_count,
                'total_articles': self._article_count,
                'total_links': self._link_count,
            }
        }

    def get_stats(self) -> Dict[str, Any]:
        """获取深度阅读统计 + 知识图谱统计"""
        hub_stats = self.concept_hub.get_link_stats() if hasattr(self.concept_hub, 'get_link_stats') else {}
        return {
            'deep_reader': {
                'read_count': self._read_count,
                'concepts_added': self._concept_count,
                'articles_added': self._article_count,
                'links_added': self._link_count,
            },
            'knowledge_graph': hub_stats,
        }
