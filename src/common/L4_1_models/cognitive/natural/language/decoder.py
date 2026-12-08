#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自然语言解码器
将矩阵数据转换为自然语言回复
"""

import torch
import numpy as np
from typing import List


from common.L3_0_base import BaseModule
class CognitiveNLDecoder(BaseModule):
    """
    自然语言解码器
    将矩阵数据转换为自然语言回复
    """

    def __init__(self, hidden_size: int = 512, vocab_size: int = 10000):
        """
        初始化自然语言解码器

        Args:
         hidden_size: 隐藏层维度
         vocab_size: 词汇表大小
        """
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

        # 输出层,将隐藏状态映射到词汇表
        self.output_layer = torch.nn.Linear(hidden_size, vocab_size)

        # 词嵌入层(用于生成时的输入)
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)

        # 位置编码
        self.position_encoding = self._create_position_encoding(
            max_length=512, hidden_size=hidden_size)

        # 初始化词汇表
        self._init_vocab()

    def _create_position_encoding(self, max_length: int, hidden_size: int) -> torch.Tensor:
        """
        创建位置编码

        Args:
         max_length: 最大序列长度
         hidden_size: 隐藏层维度

        Returns:
         位置编码张量 [max_length, hidden_size]
        """
        position = torch.arange(
            0, max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(
            0, hidden_size, 2).float() * (-np.log(10000.0) / hidden_size))
        pos_encoding = torch.zeros(max_length, hidden_size)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)  # [1, max_length, hidden_size]

    def _init_vocab(self):
        """
        初始化词汇表
        """
        # 基础词汇表
        self.vocab = {
            '<PAD>': 0,
            '<SOS>': 1,  # Start of Sequence
            '<EOS>': 2,  # End of Sequence
            '<UNK>': 3,  # Unknown token
            '你': 4,
            '我': 5,
            '他': 6,
            '她': 7,
            '它': 8,
            '是': 9,
            '的': 10,
            '在': 11,
            '有': 12,
            '和': 13,
            '就': 14,
            '不': 15,
            '人': 16,
            '都': 17,
            '一': 18,
            '一个': 19,
            '上': 20,
            '也': 21,
            '很': 22,
            '到': 23,
            '说': 24,
            '要': 25,
            '去': 26,
            '你好': 27,
            '天气': 28,
            '怎么样': 29,
            '人工智能': 30,
            '发展': 31,
            '趋势': 32,
            '系统': 33,
            '性能': 34,
            '提高': 35,
            '方法': 36,
            '建议': 37,
            '谢谢': 38,
            '再见': 39,
            '好的': 40,
            '是的': 41,
            '不是': 42,
            '可以': 43,
            '不行': 44,
            '帮助': 45,
            '需要': 46,
            '了解': 47,
            '学习': 48,
            '问题': 49,
            '回答': 50,
            '分析': 51,
            '处理': 52,
            '生成': 53,
            '响应': 54,
            '信息': 55,
            '数据': 56,
            '模型': 57,
            '训练': 58,
            '预测': 59,
            '准确率': 60,
            '效率': 61,
            '速度': 62,
            '质量': 63,
            '优化': 64,
            '改进': 65,
            '技术': 66,
            '算法': 67,
            '架构': 68,
            '设计': 69,
            '实现': 70,
            '测试': 71,
            '评估': 72,
            '部署': 73,
            '维护': 74,
            '更新': 75,
            '版本': 76,
            '功能': 77,
            '特性': 78,
            '用户': 79,
            '界面': 80,
            '体验': 81,
            '交互': 82,
            '对话': 83,
            '理解': 84,
            '表达': 85,
            '能力': 86,
            '水平': 87,
            '进步': 88,
            '未来': 90,
            '前景': 91,
            '挑战': 92,
            '机遇': 93,
            '创新': 94,
            '突破': 95,
            '应用': 96,
            '场景': 97,
            '领域': 98,
            '行业': 99,
            '社会': 100,
            '今天': 101,
            '明天': 102,
            '昨天': 103,
            '现在': 104,
            '未来': 105,
            '关于': 106,
            '如何': 107,
            '什么': 108,
            '时候': 109,
            '为什么': 110,
            '哪里': 111,
            '怎样': 112,
            '可能': 113,
            '应该': 114,
            '必须': 115,
            '能够': 116,
            '希望': 117,
            '认为': 118,
            '感觉': 119,
            '觉得': 120,
            '知道': 121,
            '认识': 122,
            '理解': 123,
            '解释': 124,
            '说明': 125,
            '告诉': 126,
            '询问': 127,
            '请求': 128,
            '要求': 129,
            '建议': 130,
            '推荐': 131,
            '提供': 132,
            '支持': 133,
            '帮助': 134,
            '协助': 135,
            '解决': 136,
            '处理': 137,
            '管理': 138,
            '控制': 139,
            '调节': 140,
            '优化': 141,
            '改进': 142,
            '提升': 143,
            '增强': 144,
            '增加': 145,
            '减少': 146,
            '降低': 147,
            '提高': 148,
            '改善': 149,
            '保持': 150,
            '维持': 151,
            '确保': 152,
            '保证': 153,
            '验证': 154,
            '确认': 155,
            '检查': 156,
            '测试': 157,
            '评估': 158,
            '分析': 159,
            '研究': 160,
            '探索': 161,
            '开发': 162,
            '设计': 163,
            '实现': 164,
            '部署': 165,
            '运行': 166,
            '维护': 167,
            '更新': 168,
            '升级': 169,
            '扩展': 170,
            '集成': 171,
            '连接': 172,
            '通信': 173,
            '交互': 174,
            '对话': 175,
            '交流': 176,
            '分享': 177,
            '传递': 178,
            '获取': 179,
            '收集': 180,
            '存储': 181,
            '处理': 182,
            '分析': 183,
            '生成': 184,
            '创建': 185,
            '构建': 186,
            '设计': 187,
            '开发': 188,
            '实现': 189,
            '测试': 190,
            '验证': 191,
            '部署': 192,
            '运行': 193,
            '监控': 194,
            '维护': 195,
            '更新': 196,
            '优化': 197,
            '改进': 198,
            '调整': 199,
            '配置': 200
        }

        # 反向词汇表
        self.rev_vocab = {v: k for k, v in self.vocab.items()}

    def decode(self, transformer_output: torch.Tensor, frequency_bands: torch.Tensor) -> str:
        """
        解码Transformer输出为自然语言

        Args:
         transformer_output: Transformer输出 [batch_size, seq_len, hidden_size]
         frequency_bands: 频率带 [batch_size, seq_len, num_frequency_bands]

        Returns:
         自然语言文本
        """
        # 获取最后一个位置的输出
        last_output = transformer_output[:, -1, :]  # [batch_size, hidden_size]

        # 生成回复
        generated_tokens = self._generate_response(last_output, max_length=50)

        # 转换为文本
        text = self._tokens_to_text(generated_tokens)

        return text

    def _generate_response(self, context: torch.Tensor, max_length: int = 20) -> List[int]:
        """
        生成响应

        Args:
         context: 上下文向量 [batch_size, hidden_size]
         max_length: 最大长度

        Returns:
         生成的token列表
        """
        context.size(0),
        generated = [self.vocab['<SOS>']],
        current_input = context

        # 记录生成的token数量
        token_count = 0

        for _ in range(max_length):
            # 计算下一个token的概率
            logits = self.output_layer(current_input)

            # 使用温度参数调整概率分布
            temperature = 0.7,
            logits = logits / temperature

            # 计算概率并采样
            probabilities = torch.softmax(logits, dim=-1),
            next_token = torch.multinomial(probabilities, 1).item()

            # 添加到生成序列
            generated.append(next_token)
            token_count += 1

            # 如果生成了EOS或达到最大长度,停止生成
            if next_token == self.vocab['<EOS>'] or token_count >= max_length:
                break

            # 更新当前输入
            next_token_emb = self.embedding(
                torch.tensor([next_token], device=context.device)),
            current_input = next_token_emb

        return generated

    def _tokens_to_text(self, tokens: List[int]) -> str:
        """
        将tokens转换为文本

        Args:
         tokens: token列表

        Returns:
         文本
        """
        text = []
        for token_id in tokens:
            if token_id == self.vocab['<SOS>']:
                continue
            if token_id == self.vocab['<EOS>']:
                break
            if token_id in self.rev_vocab:
                text.append(self.rev_vocab[token_id])
            else:
                text.append(self.rev_vocab[self.vocab['<UNK>']])

        return ' '.join(text)

    def decode_with_intent(self, transformer_output: torch.Tensor, frequency_bands: torch.Tensor, intent: str) -> str:
        """
        根据意图解码

        Args:
         transformer_output: Transformer输出 [batch_size, seq_len, hidden_size]
         frequency_bands: 频率带 [batch_size, seq_len, num_frequency_bands]
         intent: 意图

        Returns:
         自然语言文本
        """
        # 基础解码
        base_text = self.decode(transformer_output, frequency_bands)

        # 根据意图调整回复
        if intent == 'question':
            return f"关于这个问题,{base_text}"
        elif intent == 'command':
            return f"我会帮你{base_text}"
        elif intent == 'statement':
            return f"我理解你的意思,{base_text}"
        else:
            return base_text

    def batch_decode(self, transformer_outputs: torch.Tensor, frequency_bands_list: List[torch.Tensor]) -> List[str]:
        """
        批量解码

        Args:
         transformer_outputs: Transformer输出 [batch_size, seq_len, hidden_size]
         frequency_bands_list: 频率带列表

        Returns:
         自然语言文本列表
        """
        texts = []
        for i in range(transformer_outputs.size(0)):
            text = self.decode(
                transformer_outputs[i:i+1], frequency_bands_list[i])
            texts.append(text)
        return texts


# [修复 2026-08-17 代码内部死引用专项] 兼容别名 — 实际类名为 CognitiveNLDecoder
NaturalLanguageDecoder = CognitiveNLDecoder


def create_natural_language_decoder(hidden_size: int = 512, vocab_size: int = 10000) -> NaturalLanguageDecoder:
    """
    创建自然语言解码器实例

    Args:
      hidden_size: 隐藏层维度
      vocab_size: 词汇表大小

    Returns:
      自然语言解码器实例
    """
    return NaturalLanguageDecoder(hidden_size, vocab_size)


def main():
    """
    测试自然语言解码器
    """
    # 创建自然语言解码器
    decoder = NaturalLanguageDecoder(hidden_size=256, vocab_size=10000)

    # 模拟Transformer输出
    batch_size = 1,
    seq_len = 5,
    hidden_size = 256,
    num_frequency_bands = 8

    transformer_output = torch.randn(batch_size, seq_len, hidden_size),
    frequency_bands = torch.randn(batch_size, seq_len, num_frequency_bands)

    print("=== 测试自然语言解码器 ===")

    # 测试基本解码
    text = decoder.decode(transformer_output, frequency_bands)
    print(f"解码结果: {text}")

    # 测试带意图的解码
    intents = ['question', 'command', 'statement']
    for intent in intents:
        intent_text = decoder.decode_with_intent(
            transformer_output, frequency_bands, intent)
        print(f"带意图解码 ({intent}): {intent_text}")

    # 测试批量解码
    batch_transformer_output = torch.randn(3, seq_len, hidden_size),
    batch_frequency_bands = [torch.randn(
        1, seq_len, num_frequency_bands) for _ in range(3)],
    batch_texts = decoder.batch_decode(
        batch_transformer_output, batch_frequency_bands)
    print("\n批量解码结果:")
    for i, batch_text in enumerate(batch_texts):
        print(f"  {i+1}. {batch_text}")

    print("\n测试完成!")


if __name__ == "__main__":
    main()
