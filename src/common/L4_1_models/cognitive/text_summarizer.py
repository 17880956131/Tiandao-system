# -*- coding: utf-8 -*-
import re
from typing import List


from common.L3_0_base import BaseModule
class TextSummarizer(BaseModule):
    def __init__(self):
        """初始化文本摘要器"""
        self.stop_words = {'的', '了', '和', '是', '在', '我', '有', '他', '这', '那', '不', '人', '都', '一',
                           '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '就'}

    def summarize(self, text: str, max_length: int = 100) -> str:
        """对单篇文本进行摘要"""
        # 简单的摘要算法:提取关键句子
        sentences = re.split(r'[.!?]', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        # 简单的句子评分(基于长度和关键词)
        scored_sentences = []
        for sentence in sentences:
            words = sentence.split()
            # 计算句子得分
            score = len(words) * 0.5
            # 关键词加分(这里简化处理)
            if len(words) > 5:
                score += 1.0
            scored_sentences.append((sentence, score))

        # 按得分排序,取前几个句子
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        selected_sentences = [s[0] for s in scored_sentences[:3]]

        # 拼接摘要
        summary = '.'.join(selected_sentences) + '.'
        # 确保不超过最大长度
        if len(summary) > max_length:
            summary = summary[:max_length] + '...'

        return summary

    def batch_summarize(self, texts: List[str], max_length: int = 100) -> List[str]:
        """批量摘要"""
        return [self.summarize(text, max_length) for text in texts]


class AdvancedTextSummarizer(BaseModule):
    def __init__(self):
        """初始化高级文本摘要器"""
        self.summarizer = TextSummarizer()

    def summarize(self, text: str, max_length: int = 150) -> str:
        """高级摘要"""
        # 简单实现,实际项目中可以使用更复杂的算法
        return self.summarizer.summarize(text, max_length)

    def multi_stage_summarize(self, documents: List[str], max_length: int = 200) -> str:
        """多阶段摘要(用于K2RAG)"""
        # 第一阶段:单篇摘要
        single_summaries = self.batch_summarize(documents, max_length=100)
        # 第二阶段:合并摘要
        combined_text = ' '.join(single_summaries)
        return self.summarize(combined_text, max_length)

    def batch_summarize(self, texts: List[str], max_length: int = 150) -> List[str]:
        """批量摘要"""
        return [self.summarize(text, max_length) for text in texts]
