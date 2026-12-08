# -*- coding: utf-8 -*-
"""全局预处理单元 - 实现统一语言预处理和基础视觉预处理

根据感知决策系统架构,提供全局输入的标准化处理
"""

import numpy as np
import cv2
import re
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

# 尝试导入nltk,如果失败则使用降级方案
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.preprocessor_types import (
    LanguagePreprocessResult,
    VisualPreprocessResult,
)
import logging
_logger = logging.getLogger(__name__)

try:
    import nltk
    NLTK_AVAILABLE = True
except ImportError as e:
    _logger.debug("global_preprocessor 执行失败: %s", e)
    NLTK_AVAILABLE = False


class GlobalPreprocessor(BaseModule):
    """全局预处理单元"""

    def __init__(self, language_config: Optional[Dict] = None, visual_config: Optional[Dict] = None):
        """
        初始化全局预处理单元

        Args:
            language_config: 语言预处理配置
            visual_config: 视觉预处理配置
        """
        self.language_config = language_config or {}
        self.visual_config = visual_config or {}

        # 语言处理参数
        self.min_token_length = self.language_config.get('min_token_length', 2)
        self.max_tokens = self.language_config.get('max_tokens', 100)

        # 视觉处理参数
        self.target_size = self.visual_config.get('target_size', (224, 224))
        self.normalize = self.visual_config.get('normalize', True)
        self.edge_detection = self.visual_config.get('edge_detection', True)

        # 初始化语言处理资源
        self._initialize_language_resources()
        print("[GlobalPreprocessor] 全局预处理单元初始化完成")

    def _initialize_language_resources(self):
        """初始化语言处理资源"""
        # 中文停用词(始终可用)
        self.chinese_stop_words = {
            '的', '了', '是', '我', '你', '他', '她', '它', '我们', '你们',
            '他们', '在', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着',
            '没有', '看', '好', '自己', '这'
        }

        # 英文停用词(使用内置列表,不依赖nltk)
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'with', 'by', 'about', 'as', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'between', 'under', 'again',
            'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
            'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
            'than', 'too', 'very', 'just', 'now'
        }

        if NLTK_AVAILABLE:
            try:
                # 仅在本地缺失时才下载（避免每次初始化都发起网络请求并产生连接错误噪声）
                import nltk.data
                for _res, _pkg in (("tokenizers/punkt", "punkt"),
                                   ("corpora/stopwords", "stopwords")):
                    try:
                        nltk.data.find(_res)
                    except LookupError as e:
                        _logger.warning("_initialize_language_resources 执行失败: %s", e)
                        nltk.download(_pkg, quiet=True)
                from nltk.corpus import stopwords
                self.stop_words.update(set(stopwords.words('english')))
                print("[GlobalPreprocessor] NLTK资源加载成功")
            except Exception as e:
                print(f"NLTK资源加载失败: {e}")
        else:
            print("[GlobalPreprocessor] NLTK不可用,使用内置停用词列表")

    def preprocess_language(self, text: str) -> LanguagePreprocessResult:
        """
        统一语言预处理

        Args:
            text: 输入文本(用户自然语言指令或上层认知系统任务指令)

        Returns:
            LanguagePreprocessResult: 预处理结果
        """
        # 1. 文本清洗
        cleaned_text = self._clean_text(text)

        # 2. 分词
        tokens = self._tokenize(cleaned_text)

        # 3. 去除停用词和短词
        filtered_tokens = self._filter_tokens(tokens)

        # 4. 标准化文本
        normalized_text = ' '.join(filtered_tokens)

        # 5. 意图识别
        intent = self._recognize_intent(filtered_tokens)

        # 6. 实体提取
        entities = self._extract_entities(filtered_tokens)

        # 7. 计算置信度
        confidence = self._calculate_confidence(text, filtered_tokens)

        return LanguagePreprocessResult(
            cleaned_text=cleaned_text,
            tokens=filtered_tokens,
            normalized_text=normalized_text,
            intent=intent,
            entities=entities,
            confidence=confidence
        )

    def preprocess_visual(self, image: np.ndarray) -> VisualPreprocessResult:
        """
        基础视觉预处理

        Args:
            image: 输入图像(环境图像输入)

        Returns:
            VisualPreprocessResult: 预处理结果
        """
        # 1. 调整大小
        resized_image = cv2.resize(image, self.target_size)

        # 2. 归一化
        if self.normalize:
            normalized_image = resized_image / 255.0
        else:
            normalized_image = resized_image

        # 3. 转换为灰度图
        if len(resized_image.shape) == 3:
            grayscale_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
        else:
            grayscale_image = resized_image

        # 4. 边缘检测
        if self.edge_detection:
            edge_image = cv2.Canny(grayscale_image, 100, 200)
        else:
            edge_image = np.zeros_like(grayscale_image)

        # 5. 特征映射(简化版)
        feature_map = self._extract_basic_features(normalized_image)

        return VisualPreprocessResult(
            resized_image=resized_image,
            normalized_image=normalized_image,
            grayscale_image=grayscale_image,
            edge_image=edge_image,
            feature_map=feature_map,
            resolution=self.target_size
        )

    def _clean_text(self, text: str) -> str:
        """文本清洗"""
        # 去除多余空格
        text = re.sub(r'\s+', ' ', text.strip())

        # 去除特殊字符(保留中文,英文,数字和基本标点)
        text = re.sub(r'[^\w\s\u4e00-\u9fa5,.?!，。？！]', '', text)
        return text

    def _tokenize(self, text: str) -> List[str]:
        """分词处理"""
        # 检测是否包含中文
        has_chinese = any('\u4e00' <= char <= '\u9fa5' for char in text)

        if has_chinese:
            # 中文分词(简化版)
            tokens = []
            current_token = []
            for char in text:
                if '\u4e00' <= char <= '\u9fa5':
                    if current_token:
                        tokens.append(''.join(current_token))
                        current_token = []
                    tokens.append(char)
                elif char.isalnum():
                    current_token.append(char)
                else:
                    if current_token:
                        tokens.append(''.join(current_token))
                        current_token = []
            if current_token:
                tokens.append(''.join(current_token))
        else:
            # 英文分词
            if NLTK_AVAILABLE:
                try:
                    from nltk.tokenize import word_tokenize
                    tokens = word_tokenize(text)
                except Exception as e:
                    _logger.warning("_tokenize 执行失败: %s", e)
                    # nltk分词失败,使用简单分词
                    tokens = text.split()
            else:
                # nltk不可用,使用简单分词
                tokens = text.split()

        return tokens

    def _filter_tokens(self, tokens: List[str]) -> List[str]:
        """过滤tokens"""
        filtered = []
        for token in tokens:
            # 去除短词
            if len(token) < self.min_token_length:
                continue

            # 去除停用词
            token_lower = token.lower()
            if token_lower in self.stop_words or token in self.chinese_stop_words:
                continue

            filtered.append(token)

        # 限制token数量
        return filtered[:self.max_tokens]

    def _recognize_intent(self, tokens: List[str]) -> str:
        """识别意图"""
        tokens_lower = [t.lower() for t in tokens]

        # 意图关键词映射
        intent_patterns = {
            'navigation': ['go', 'move', 'walk', 'drive', 'navigate', 'direction', '移动', '导航'],
            'detection': ['find', 'detect', 'look', 'see', 'identify', 'recognize', '识别', '看到'],
            'interaction': ['touch', 'grab', 'pick', 'use', 'interact', '操作', '触摸', '使用'],
            'query': ['what', 'where', 'when', 'why', 'how', 'who', '什么', '哪里', '什么时候', '为什么'],
            'command': ['do', 'execute', 'perform', 'run', 'start', '停止', '执行', '运行'],
            'learning': ['learn', 'study', 'understand', 'know', '学习', '了解', '知道'],
            'planning': ['plan', 'schedule', 'arrange', 'organize', '计划', '安排', '组织']
        }

        # 计算每个意图的匹配度
        intent_scores = {}
        for intent, keywords in intent_patterns.items():
            score = sum(1 for token in tokens_lower if token in keywords)
            if score > 0:
                intent_scores[intent] = score

        if intent_scores:
            return max(intent_scores.items(), key=lambda x: x[1])[0]

        return 'unknown'

    def _extract_entities(self, tokens: List[str]) -> List[str]:
        """提取实体"""
        entities = []

        # 数字识别
        for token in tokens:
            if token.isdigit() or ('.' in token and all(part.isdigit() for part in token.split('.'))):
                entities.append(token)

        # 简单命名实体识别(基于常见名词)
        common_nouns = {
            'person', 'people', 'man', 'woman', 'child', 'user', 'human',
            'object', 'thing', 'item', 'device', 'tool', 'equipment',
            'place', 'location', 'position', 'area', 'space',
            'time', 'moment', 'period', 'duration',
            'number', 'amount', 'quantity', 'value',
            '用户', '人', '设备', '工具', '物品', '位置', '时间', '数量'
        }

        for token in tokens:
            if token.lower() in common_nouns:
                entities.append(token)

        return entities

    def _calculate_confidence(self, original_text: str, processed_tokens: List[str]) -> float:
        """计算处理置信度"""
        if not original_text or not processed_tokens:
            return 0.0

        # 基于处理后tokens与原文本的比例计算置信度
        original_length = len(original_text.split())
        processed_length = len(processed_tokens)

        if original_length == 0:
            return 0.0

        ratio = processed_length / original_length

        # 置信度范围: 0.3-1.0
        confidence = 0.3 + 0.7 * min(ratio, 1.0)
        return confidence

    def _extract_basic_features(self, image: np.ndarray) -> np.ndarray:
        """提取基础视觉特征"""
        if len(image.shape) == 3:
            # 颜色特征
            color_mean = np.mean(image, axis=(0, 1))
            color_std = np.std(image, axis=(0, 1))

            # 纹理特征(基于边缘密度)
            if len(image.shape) == 3:
                gray = cv2.cvtColor(
                    (image * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            else:
                gray = (image * 255).astype(np.uint8)

            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.sum(edges > 0) / edges.size

            # 组合特征
            features = np.concatenate([color_mean, color_std, [edge_density]])
            return features
        else:
            # 灰度图特征
            mean_val = np.mean(image)
            std_val = np.std(image)
            return np.array([mean_val, std_val])

    def batch_preprocess_language(self, texts: List[str]) -> List[LanguagePreprocessResult]:
        """批量语言预处理"""
        return [self.preprocess_language(text) for text in texts]

    def batch_preprocess_visual(self, images: List[np.ndarray]) -> List[VisualPreprocessResult]:
        """批量视觉预处理"""
        return [self.preprocess_visual(image) for image in images]

    def get_config(self) -> Dict[str, Any]:
        """获取配置信息"""
        return {
            'language_config': self.language_config,
            'visual_config': self.visual_config,
            'target_size': self.target_size,
            'min_token_length': self.min_token_length,
            'max_tokens': self.max_tokens
        }

    def __str__(self) -> str:
        return f"GlobalPreprocessor(target_size={self.target_size}, language_config={self.language_config})"
