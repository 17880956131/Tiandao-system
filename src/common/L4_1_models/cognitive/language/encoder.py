# -*- coding: utf-8 -*-
"""
语言编码器 - LanguageEncoder
处理自然语言指令,提供语义编码和理解能力
"""

import numpy as np
from typing import Dict, Any, List
import re
import time


from common.L3_0_base import BaseModule
from ._types import LanguageEncoding, SemanticAnalysis


class Tokenizer(BaseModule):
    """简单的分词器"""

    def __init__(self):
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'should', 'could', 'may', 'might', 'must', 'this', 'that', 'these',
            'those', 'it', 'he', 'she', 'they', 'we', 'you', 'me', 'him', 'her',
            'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        }

    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\u4e00-\u9fff\w\s]', '', text)

        has_cjk = bool(re.search(r'[\u4e00-\u9fff]', text))
        if has_cjk:
            cjk_chars = [ch for ch in text if re.match(r'[\u4e00-\u9fff]', ch)]
            non_cjk = re.sub(r'[\u4e00-\u9fff\s]+', ' ', text).strip().split()
            tokens = cjk_chars
            if len(cjk_chars) >= 2:
                tokens += [''.join(cjk_chars[i:i+2]) for i in range(len(cjk_chars)-1)]
            if len(cjk_chars) >= 3:
                tokens += [''.join(cjk_chars[i:i+3]) for i in range(len(cjk_chars)-2)]
            tokens += non_cjk
        else:
            tokens = text.split()

        tokens = [token for token in tokens if token not in self.stop_words]
        return tokens

    def extract_keywords(self, text: str, top_n: int = 5) -> List[str]:
        """提取关键词"""
        tokens = self.tokenize(text)

        # 计算词频
        word_freq = {}
        for token in tokens:
            word_freq[token] = word_freq.get(token, 0) + 1

        # 按词频排序
        sorted_words = sorted(
            word_freq.items(), key=lambda x: x[1], reverse=True)

        # 返回前n个关键词
        return [word for word, _ in sorted_words[:top_n]]


class SemanticAnalyzer(BaseModule):
    """语义分析器"""

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.intent_patterns = {
            'device_control': [r'音量', r'调高', r'调低', r'亮度', r'温度', r'静音', r'打开', r'关闭', r'启动', r'停止'],
            'query': [r'天气', r'时间', r'日期', r'新闻', r'股票', r'状态', r'搜索', r'查询', r'多少', r'几'],
            'question': [r'\?', r'什么', r'怎么', r'如何', r'为什么', r'何时', r'哪里', r'谁',
                        r'what', r'how', r'why', r'when', r'where', r'who'],
            'command': [r'请', r'帮我', r'给我', r'please', r'could you', r'can you', r'would you',
                       r'show me', r'tell me'],
            'statement': [r'[。！]', r'\\.', r'!'],
        }

        self.sentiment_words = {
            'positive': ['good', 'great', 'excellent', 'perfect', 'amazing', 'wonderful', 'happy', 'nice', 'beautiful', 'love',
                        '好', '棒', '优秀', '完美', '开心', '喜欢', '成功', '厉害', '太好了'],
            'negative': ['bad', 'terrible', 'awful', 'horrible', 'sad', 'angry', 'disappointed', 'hate', 'ugly', 'poor',
                        '差', '糟糕', '坏', '失败', '错误', '不好', '讨厌', '遗憾']
        }

    def analyze(self, text: str) -> SemanticAnalysis:
        """分析语义"""
        tokens = self.tokenizer.tokenize(text)

        # 分析意图
        intent = self._analyze_intent(text)

        # 提取实体(简单实现:名词和专有名词)
        entities = self._extract_entities(tokens)

        # 提取关键词
        keywords = self.tokenizer.extract_keywords(text)

        # 分析情感
        sentiment = self._analyze_sentiment(tokens)

        # 计算复杂度
        complexity = self._calculate_complexity(text, tokens)

        # 计算置信度
        confidence = self._calculate_confidence(intent, entities, sentiment)

        return SemanticAnalysis(
            intent=intent,
            entities=entities,
            keywords=keywords,
            sentiment=sentiment,
            complexity=complexity,
            confidence=confidence
        )

    def _analyze_intent(self, text: str) -> str:
        text_lower = text.lower()

        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return intent

        return 'statement'

    def _extract_entities(self, tokens: List[str]) -> List[str]:
        """提取实体"""
        # 简单实现:首字母大写的词和长度大于4的词
        entities = []

        for token in tokens:
            if token[0].isupper() or len(token) > 4:
                entities.append(token)

        return entities[:5]  # 最多返回5个实体

    def _analyze_sentiment(self, tokens: List[str]) -> float:
        """分析情感"""
        positive_count = sum(
            1 for token in tokens if token in self.sentiment_words['positive'])
        negative_count = sum(
            1 for token in tokens if token in self.sentiment_words['negative'])

        if positive_count + negative_count == 0:
            return 0.0  # 中性

        sentiment = (positive_count - negative_count) / \
            (positive_count + negative_count)
        return sentiment

    def _calculate_complexity(self, text: str, tokens: List[str]) -> float:
        """计算复杂度"""
        sentence_length = len(text)
        word_count = len(tokens)
        unique_words = len(set(tokens))

        # 计算词汇多样性
        diversity = unique_words / word_count if word_count > 0 else 0

        # 综合复杂度评分
        complexity = (
            min(sentence_length / 100, 1.0) * 0.3 +
            min(word_count / 20, 1.0) * 0.3 +
            diversity * 0.4
        )

        return complexity

    def _calculate_confidence(self, intent: str, entities: List[str], sentiment: float) -> float:
        """计算置信度"""
        confidence = 0.5  # 基础置信度

        # 根据意图明确性调整
        if intent != 'statement':
            confidence += 0.2

        # 根据实体数量调整
        confidence += min(len(entities) * 0.05, 0.2)

        # 根据情感明确性调整
        if abs(sentiment) > 0.5:
            confidence += 0.1

        return min(confidence, 1.0)


class EmbeddingGenerator(BaseModule):
    """嵌入生成器"""

    def __init__(self, embedding_dim: int = 256):
        self.embedding_dim = embedding_dim
        self.word_embeddings = {}

    def generate_embedding(self, tokens: List[str]) -> np.ndarray:
        """生成文本嵌入"""
        embedding = np.zeros(self.embedding_dim)

        for token in tokens:
            word_embedding = self._get_word_embedding(token)
            embedding += word_embedding

        # 归一化
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def _get_word_embedding(self, word: str) -> np.ndarray:
        """获取词嵌入"""
        if word not in self.word_embeddings:
            # 使用哈希生成词嵌入
            embedding = np.random.randn(self.embedding_dim)

            # 根据词的字符生成更稳定的嵌入
            for i, char in enumerate(word):
                embedding[i % self.embedding_dim] += ord(char) / 256.0

            # 归一化
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            self.word_embeddings[word] = embedding

        return self.word_embeddings[word].copy()

    def get_semantic_features(self, tokens: List[str]) -> Dict[str, float]:
        """获取语义特征"""
        features = {}

        # 计算词频特征
        word_freq = {}
        for token in tokens:
            word_freq[token] = word_freq.get(token, 0) + 1

        # 提取关键特征
        features['word_count'] = len(tokens)
        features['unique_words'] = len(set(tokens))
        features['lexical_diversity'] = features['unique_words'] / \
            features['word_count'] if features['word_count'] > 0 else 0

        # 计算平均词长
        avg_word_length = sum(len(token) for token in tokens) / \
            features['word_count'] if features['word_count'] > 0 else 0
        features['avg_word_length'] = avg_word_length

        # 检查特殊词
        features['has_numbers'] = any(token.isdigit() for token in tokens)
        features['has_special_chars'] = any(
            not token.isalnum() for token in tokens)

        return features


class LanguageEncoderLanguage(BaseModule):
    """语言编码器主类"""

    def __init__(self, embedding_dim: int = 256):
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer()
        self.semantic_analyzer = SemanticAnalyzer()
        self.embedding_generator = EmbeddingGenerator(embedding_dim)

    def encode(self, text: str) -> LanguageEncoding:
        """编码文本"""
        # 分词
        tokens = self.tokenizer.tokenize(text)

        # 语义分析
        semantic_analysis = self.semantic_analyzer.analyze(text)

        # 生成嵌入
        embedding = self.embedding_generator.generate_embedding(tokens)

        # 获取语义特征
        semantic_features = self.embedding_generator.get_semantic_features(
            tokens)

        # 添加分析结果到语义特征
        semantic_features['intent'] = semantic_analysis.intent
        semantic_features['sentiment'] = semantic_analysis.sentiment
        semantic_features['complexity'] = semantic_analysis.complexity

        # 计算置信度
        confidence = semantic_analysis.confidence

        return LanguageEncoding(
            text=text,
            embedding=embedding,
            tokens=tokens,
            semantic_features=semantic_features,
            confidence=confidence
        )

    def analyze_intent(self, text: str) -> str:
        """分析意图"""
        return self.semantic_analyzer.analyze(text).intent

    def extract_keywords(self, text: str, top_n: int = 5) -> List[str]:
        """提取关键词"""
        return self.tokenizer.extract_keywords(text, top_n)

    def analyze_sentiment(self, text: str) -> float:
        """分析情感"""
        return self.semantic_analyzer.analyze(text).sentiment

    def compare_similarity(self, text1: str, text2: str) -> float:
        """比较文本相似度"""
        encoding1 = self.encode(text1)
        encoding2 = self.encode(text2)

        # 计算余弦相似度
        similarity = np.dot(encoding1.embedding, encoding2.embedding)

        return similarity

    def batch_encode(self, texts: List[str]) -> List[LanguageEncoding]:
        """批量编码文本"""
        return [self.encode(text) for text in texts]

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'embedding_dim': self.embedding_dim,
            'vocabulary_size': len(self.embedding_generator.word_embeddings)
        }

    def reset(self):
        """重置编码器"""
        self.embedding_generator.word_embeddings.clear()


def create_language_encoder(embedding_dim: int = 256) -> LanguageEncoderLanguage:
    """创建语言编码器实例"""
    return LanguageEncoderLanguage(embedding_dim)


def main():
    """测试语言编码器"""
    encoder = LanguageEncoderLanguage()

    # 测试文本
    test_texts = [
        "What is the current weather like today",
        "Please show me the latest news about AI developments",
        "The new neural network model performs exceptionally well on image recognition tasks",
        "I'm very disappointed with the system performance today"
    ]

    for text in test_texts:
        print(f"\n=== 文本: {text} ===")

        # 编码文本
        encoding = encoder.encode(text)

        print(f"  意图: {encoding.semantic_features['intent']}")
        print(f"  情感: {encoding.semantic_features['sentiment']:.3f}")
        print(f"  复杂度: {encoding.semantic_features['complexity']:.3f}")
        print(f"  关键词: {encoder.extract_keywords(text)}")
        print(f"  词数: {encoding.semantic_features['word_count']}")
        print(f"  置信度: {encoding.confidence:.3f}")
        print(f"  嵌入维度: {len(encoding.embedding)}")

    # 测试相似度比较
    text1 = "artificial intelligence",
    text2 = "machine learning",
    text3 = "weather forecast"

    similarity1 = encoder.compare_similarity(text1, text2),
    similarity2 = encoder.compare_similarity(text1, text3)

    print("\n=== 相似度比较 ===")
    print(f"  '{text1}' 与 '{text2}' 的相似度: {similarity1:.3f}")
    print(f"  '{text1}' 与 '{text3}' 的相似度: {similarity2:.3f}")


if __name__ == "__main__":
    main()
