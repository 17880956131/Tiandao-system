# -*- coding: utf-8 -*-
"""频率-概率编码器 + ASR-TTS闭环语义扩散

核心理论（2026-08-28 用户提出）：
  概率是频率的起点，频率是概率的确定。
  一个字/语义 → 概率分布 → 神经元发放频率 → 神经振荡 → 语义扩散

映射关系：
  概率 p ∈ [0,1]  →  发放频率 f = f_max * p  (rate coding)
  频率 f (Hz)     →  概率 p = f / f_max       (频率归一化)
  神经振荡频段：
    delta  0.5-4Hz   句子级语义/全局语境
    theta  4-8Hz     词语/短语级
    alpha  8-13Hz    注意力门控
    beta   13-30Hz   发音规划/运动
    gamma  30-100Hz  感知细节/特征绑定

ASR-TTS闭环：
  语言中枢生成文本 → TTS模拟发音 → 听觉系统拾取 → ASR识别 → 语义对比 → 误差回馈
  这是自我监控闭环，类似人类"出声思考"，通过语音传播实现语义跨模态扩散。
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
# 神经振荡频段定义
# ══════════════════════════════════════════════════════════════

NEURAL_BANDS = {
    "delta": {"min": 0.5, "max": 4.0, "function": "句子级语义/全局语境"},
    "theta": {"min": 4.0, "max": 8.0, "function": "词语/短语级语义"},
    "alpha": {"min": 8.0, "max": 13.0, "function": "注意力门控/抑制"},
    "beta": {"min": 13.0, "max": 30.0, "function": "发音规划/运动准备"},
    "gamma": {"min": 30.0, "max": 100.0, "function": "感知细节/特征绑定"},
}


class FrequencyProbabilityEncoder:
    """字/语义 → 概率分布 → 神经元发放频率编码器

    实现 rate coding：概率越高，神经元发放频率越高。
    """

    def __init__(self, n_neurons: int = 256, f_max: float = 100.0,
                 duration_ms: float = 1000.0):
        """
        Args:
            n_neurons: 神经元数量（对应词表/语义维度）
            f_max: 最大发放频率 (Hz)
            duration_ms: 编码时间窗口 (ms)
        """
        self.n_neurons = n_neurons
        self.f_max = f_max
        self.duration_ms = duration_ms
        self.duration_s = duration_ms / 1000.0
        self.time_steps = int(duration_ms / 10)  # 10ms分辨率

        # 神经元偏好频率（每个神经元对应一个中心频率）
        rng = np.random.RandomState(42)
        self.preferred_freqs = np.sort(rng.uniform(1, f_max, n_neurons))

    def probability_to_frequency(self, probabilities: np.ndarray) -> np.ndarray:
        """概率分布 → 发放频率 (rate coding)

        Args:
            probabilities: (n_neurons,) 概率分布，和为1

        Returns:
            frequencies: (n_neurons,) 每个神经元的发放频率 (Hz)
        """
        probs = np.asarray(probabilities, dtype=np.float32).flatten()
        if probs.size != self.n_neurons:
            probs = np.pad(probs, (0, max(0, self.n_neurons - probs.size)))[:self.n_neurons]
        # 线性映射：f = f_max * p
        # 但概率分布和为1，直接映射会导致频率太低
        # 用 softmax 逆变换：p → logit → 频率
        logits = np.log(probs + 1e-8)
        logits = logits - logits.min()
        logits = logits / (logits.max() + 1e-8)
        frequencies = logits * self.f_max
        return frequencies

    def frequency_to_probability(self, frequencies: np.ndarray) -> np.ndarray:
        """发放频率 → 概率分布（逆映射）

        Args:
            frequencies: (n_neurons,) 发放频率

        Returns:
            probabilities: (n_neurons,) 概率分布，softmax归一化
        """
        freqs = np.asarray(frequencies, dtype=np.float32).flatten()
        # 频率→logit→softmax
        logits = freqs / (self.f_max + 1e-8) * 10.0  # 缩放
        logits = logits - logits.max()
        exp_logits = np.exp(logits)
        probabilities = exp_logits / (exp_logits.sum() + 1e-8)
        return probabilities

    def encode_semantic_to_spikes(self, semantic_vector: np.ndarray,
                                   band: str = "theta") -> Dict[str, Any]:
        """语义向量 → 概率分布 → 频率 → 脉冲序列

        Args:
            semantic_vector: 语义向量（如字的embedding）
            band: 神经振荡频段

        Returns:
            {
                "probabilities": 概率分布,
                "frequencies": 发放频率,
                "spike_train": (n_neurons, time_steps) 脉冲序列,
                "band": 频段,
                "band_freq": 频段中心频率,
            }
        """
        vec = np.asarray(semantic_vector, dtype=np.float32).flatten()
        # 语义向量→概率分布（softmax）
        logits = vec - vec.max()
        exp_logits = np.exp(logits)
        probabilities = exp_logits / (exp_logits.sum() + 1e-8)

        # 概率→频率
        frequencies = self.probability_to_frequency(probabilities)

        # 频率→脉冲序列（泊松过程）
        spike_train = np.zeros((self.n_neurons, self.time_steps), dtype=np.float32)
        dt = self.duration_s / self.time_steps
        for i in range(self.n_neurons):
            rate = frequencies[i]
            if rate > 0:
                # 泊松发放：每个时间步的发放概率 = rate * dt
                p_spike = min(rate * dt, 1.0)
                spikes = (np.random.random(self.time_steps) < p_spike).astype(np.float32)
                spike_train[i] = spikes

        band_info = NEURAL_BANDS.get(band, NEURAL_BANDS["theta"])
        band_freq = (band_info["min"] + band_info["max"]) / 2

        return {
            "probabilities": probabilities,
            "frequencies": frequencies,
            "spike_train": spike_train,
            "band": band,
            "band_freq": band_freq,
            "mean_firing_rate": float(np.mean(frequencies)),
            "active_neurons": int(np.sum(frequencies > self.f_max * 0.1)),
        }

    def decode_spikes_to_semantic(self, spike_train: np.ndarray) -> Dict[str, Any]:
        """脉冲序列 → 频率 → 概率 → 语义向量（逆过程）

        Args:
            spike_train: (n_neurons, time_steps) 脉冲序列

        Returns:
            {"frequencies", "probabilities", "semantic_vector"}
        """
        spikes = np.asarray(spike_train, dtype=np.float32)
        # 脉冲计数→频率
        spike_counts = np.sum(spikes, axis=1)
        frequencies = spike_counts / self.duration_s

        # 频率→概率
        probabilities = self.frequency_to_probability(frequencies)

        # 概率→语义向量（logit）
        semantic_vector = np.log(probabilities + 1e-8)
        semantic_vector = semantic_vector - semantic_vector.mean()

        return {
            "frequencies": frequencies,
            "probabilities": probabilities,
            "semantic_vector": semantic_vector,
            "reconstruction_error": 0.0,  # 可计算与原始的误差
        }

    def encode_character(self, char: str, embedding: np.ndarray) -> Dict[str, Any]:
        """编码单个字符 → 频率+概率表示

        Args:
            char: 字符
            embedding: 字符的语义向量

        Returns:
            字符的频率-概率编码
        """
        result = self.encode_semantic_to_spikes(embedding, band="theta")
        result["character"] = char
        result["char_code"] = ord(char)
        return result

    def get_status(self) -> Dict[str, Any]:
        return {
            "n_neurons": self.n_neurons,
            "f_max": self.f_max,
            "duration_ms": self.duration_ms,
            "time_steps": self.time_steps,
            "neural_bands": list(NEURAL_BANDS.keys()),
        }


# ══════════════════════════════════════════════════════════════
# ASR-TTS闭环语义扩散
# ══════════════════════════════════════════════════════════════

class ASRTTSClosedLoop:
    """ASR-TTS-STT闭环：自我发音→自我监听→语义回馈

    流程：
      语言中枢生成文本
        → TTS模拟发音（文本→音频波形→频率编码）
        → 听觉系统拾取（音频→mel频谱→特征）
        → ASR模拟识别（特征→文本）
        → 语义对比（生成 vs 识别）
        → 误差回馈语言中枢（语义扩散强化）

    语义扩散：生成的语义通过"语音"传播，被听觉系统重新编码，
    形成跨模态的语义强化，类似人类"出声思考"的自我监控。
    """

    def __init__(self, fp_encoder: Optional[FrequencyProbabilityEncoder] = None):
        self.fp_encoder = fp_encoder or FrequencyProbabilityEncoder()
        self.loop_count = 0
        self.diffusion_history: List[Dict[str, Any]] = []
        self._tts_model = None  # 懒加载
        self._asr_model = None  # 懒加载

    def tts_simulate(self, text: str) -> Dict[str, Any]:
        """TTS模拟：文本→音频波形（简化版，用频率编码模拟）

        真实TTS会用声码器生成波形，这里用字符频率编码模拟。
        """
        chars = list(text)
        # 每个字符编码为一个频率片段
        audio_segments = []
        char_encodings = []

        for i, char in enumerate(chars):
            # 字符→语义向量（用hash模拟embedding）
            h = __import__("hashlib").sha256(char.encode("utf-8")).digest()
            embedding = np.array([(b / 255.0 - 0.5) for b in h[:32]], dtype=np.float32)
            embedding = np.pad(embedding, (0, 256 - 32))[:256]

            # 频率编码
            enc = self.fp_encoder.encode_character(char, embedding)
            char_encodings.append(enc)

            # 模拟音频：用发放频率叠加生成波形
            freqs = enc["frequencies"]
            t = np.linspace(0, 0.1, 1600)  # 每字符100ms, 16kHz
            segment = np.zeros_like(t)
            for f in freqs[freqs > 5]:  # 只取活跃频率
                segment += np.sin(2 * np.pi * f * t) * 0.01
            audio_segments.append(segment)

        audio = np.concatenate(audio_segments) if audio_segments else np.zeros(1600)
        # 归一化
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio)) * 0.5

        return {
            "text": text,
            "audio": audio,
            "duration_s": len(audio) / 16000,
            "char_encodings": char_encodings,
            "n_chars": len(chars),
        }

    def asr_simulate(self, audio: np.ndarray) -> Dict[str, Any]:
        """ASR模拟：音频波形→文本（简化版，用频率解码模拟）

        真实ASR会用声学模型+语言模型，这里用频率解码模拟。
        """
        # 分段：每1600样本（100ms）一个字符
        segment_len = 1600
        n_segments = max(1, len(audio) // segment_len)
        recognized_chars = []

        for i in range(n_segments):
            segment = audio[i * segment_len:(i + 1) * segment_len]
            if len(segment) == 0:
                continue

            # 频谱分析：找主要频率
            fft = np.abs(np.fft.rfft(segment))
            freqs = np.fft.rfftfreq(len(segment), 1 / 16000)
            dominant_freq = freqs[np.argmax(fft)] if len(fft) > 0 else 0

            # 频率→字符（简化映射：频率范围→字符）
            char_code = int(dominant_freq) % 2048
            # 尝试映射到可打印字符
            if 32 <= char_code < 127:
                char = chr(char_code)
            elif 0x4E00 <= char_code < 0x9FFF:
                char = chr(char_code)
            else:
                char = "?"
            recognized_chars.append(char)

        recognized_text = "".join(recognized_chars)

        return {
            "audio_length": len(audio),
            "n_segments": n_segments,
            "recognized_text": recognized_text,
            "dominant_freqs": [],
        }

    def semantic_diffusion(self, generated_text: str,
                            recognized_text: str) -> Dict[str, Any]:
        """语义扩散：对比生成与识别，计算语义误差并回馈

        语义扩散的核心：生成的语义通过语音传播后被重新识别，
        识别结果与原始生成的差异就是"语义扩散损失"。
        差异越小，说明语义在跨模态传播中保持得越好。
        """
        # 字符级对比
        gen_chars = list(generated_text)
        rec_chars = list(recognized_text)
        min_len = min(len(gen_chars), len(rec_chars))

        matches = sum(1 for i in range(min_len) if gen_chars[i] == rec_chars[i])
        char_accuracy = matches / max(len(gen_chars), 1)

        # 语义相似度（用字符集合的Jaccard相似度近似）
        gen_set = set(gen_chars)
        rec_set = set(rec_chars)
        intersection = gen_set & rec_set
        union = gen_set | rec_set
        semantic_similarity = len(intersection) / max(len(union), 1)

        # 扩散损失：1 - 语义相似度
        diffusion_loss = 1.0 - semantic_similarity

        return {
            "generated": generated_text,
            "recognized": recognized_text,
            "char_accuracy": char_accuracy,
            "semantic_similarity": semantic_similarity,
            "diffusion_loss": diffusion_loss,
            "n_generated": len(gen_chars),
            "n_recognized": len(rec_chars),
        }

    def run_loop(self, text: str, n_loops: int = 3) -> Dict[str, Any]:
        """运行ASR-TTS闭环：生成→发音→监听→识别→对比→回馈

        多次循环模拟语义扩散的累积效应。
        """
        current_text = text
        loop_results = []

        for loop in range(n_loops):
            self.loop_count += 1

            # 1. TTS：文本→音频
            tts_result = self.tts_simulate(current_text)

            # 2. ASR：音频→文本
            asr_result = self.asr_simulate(tts_result["audio"])

            # 3. 语义扩散：对比
            diffusion = self.semantic_diffusion(current_text, asr_result["recognized_text"])

            loop_results.append({
                "loop": loop + 1,
                "input_text": current_text,
                "tts_duration": tts_result["duration_s"],
                "recognized_text": asr_result["recognized_text"],
                "char_accuracy": diffusion["char_accuracy"],
                "semantic_similarity": diffusion["semantic_similarity"],
                "diffusion_loss": diffusion["diffusion_loss"],
            })

            # 回馈：用识别结果作为下一轮输入（模拟自我修正）
            # 如果识别准确率高，保持原文本；否则混合
            if diffusion["semantic_similarity"] > 0.5:
                current_text = current_text  # 保持
            else:
                # 混合：前半用原始，后半用识别（模拟修正）
                mid = len(current_text) // 2
                current_text = current_text[:mid] + asr_result["recognized_text"][mid:mid+len(current_text)-mid]

            self.diffusion_history.append(diffusion)

        # 累积效应
        avg_similarity = np.mean([r["semantic_similarity"] for r in loop_results])
        avg_loss = np.mean([r["diffusion_loss"] for r in loop_results])

        return {
            "original_text": text,
            "final_text": current_text,
            "n_loops": n_loops,
            "loops": loop_results,
            "avg_semantic_similarity": float(avg_similarity),
            "avg_diffusion_loss": float(avg_loss),
            "total_loops": self.loop_count,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "total_loops": self.loop_count,
            "history_len": len(self.diffusion_history),
            "fp_encoder": self.fp_encoder.get_status(),
            "avg_recent_similarity": (
                float(np.mean([d["semantic_similarity"] for d in self.diffusion_history[-10:]]))
                if self.diffusion_history else 0.0
            ),
        }


__all__ = [
    "FrequencyProbabilityEncoder",
    "ASRTTSClosedLoop",
    "NEURAL_BANDS",
]
