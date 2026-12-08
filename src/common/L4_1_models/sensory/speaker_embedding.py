# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""[P117-P4] 轻量说话人embedding — 借鉴人脑听觉系统原理

设计原理（借鉴人脑听觉通路）：
  1. 拓扑映射（Tonotopy）：mel滤波器组模拟耳蜗基底膜的频率拓扑排列
  2. 层级特征提取：Conv1d三层模拟耳蜗核→下丘→A1的层级处理
  3. 说话人特异性：在A1特征上加说话人embedding头（模拟右侧听觉皮层的音色处理）
  4. 频率统计辅助：F0+MFCC统计作为辅助特征（模拟脑干对基频/共振峰的提取）

架构：
  音频波形 → mel频谱 → AudioEncoder(Conv1d×3) → 256维
    + F0统计(3维) + MFCC统计(20维) → 拼接(279维)
    → speaker_head(Linear→128) → L2归一化 → 说话人embedding

训练：分类法（虚拟说话人=不同rate/pitch组合），训练完成后取倒数第二层为embedding。
零第三方权重，纯自训练。
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L4_1_models.sensory.variants.audio_models import AudioEncoder

logger = logging.getLogger(__name__)


class SpeakerEmbeddingExtractor(nn.Module):
    """轻量说话人embedding提取器

    借鉴人脑听觉系统：
      - AudioEncoder = 耳蜗→脑干→A1的层级频率分析
      - 统计特征 = 脑干对F0/共振峰的并行提取
      - speaker_head = 右侧听觉皮层的音色/说话人特异性处理
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        audio_encoder: Optional[AudioEncoder] = None,
        n_mfcc_stats: int = 10,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_mfcc_stats = n_mfcc_stats

        # 音频编码器（可复用已训练的SER编码器）
        if audio_encoder is not None:
            self.audio_encoder = audio_encoder
        else:
            self.audio_encoder = AudioEncoder(
                input_dim=80, hidden_dim=512, output_dim=256,
                sample_rate=16000, enable_ser=False
            )

        # 统计特征维度：F0(3) + MFCC均值(n) + MFCC方差(n)
        stats_dim = 3 + n_mfcc_stats * 2
        combined_dim = 256 + stats_dim

        # 说话人embedding头
        self.speaker_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )

        # 分类头（训练用，推理时不用）
        self._num_speakers = 0
        self.classifier = None

    def _extract_f0_stats(self, waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
        """提取F0基频统计（均值/方差/范围）

        模拟脑干耳蜗核对基频的提取。
        简化版：用自相关法估计F0。
        """
        if len(waveform) < sr * 0.1:
            return np.zeros(3, dtype=np.float32)

        # 分帧
        frame_len = int(sr * 0.04)  # 40ms
        hop = int(sr * 0.02)        # 20ms
        f0_list = []

        for i in range(0, len(waveform) - frame_len, hop):
            frame = waveform[i:i + frame_len].astype(np.float32)
            # 能量阈值
            if np.sqrt(np.mean(frame ** 2)) < 0.01:
                continue
            # 自相关
            frame = frame - frame.mean()
            corr = np.correlate(frame, frame, mode='full')[len(frame)-1:]
            # 在80-400Hz范围内找峰值
            min_lag = sr // 400
            max_lag = sr // 80
            if max_lag >= len(corr):
                max_lag = len(corr) - 1
            if min_lag >= max_lag:
                continue
            peak_idx = np.argmax(corr[min_lag:max_lag]) + min_lag
            if corr[peak_idx] > 0.3 * corr[0]:
                f0 = sr / peak_idx
                f0_list.append(f0)

        if len(f0_list) < 2:
            return np.zeros(3, dtype=np.float32)

        f0_arr = np.array(f0_list, dtype=np.float32)
        return np.array([
            f0_arr.mean(),
            f0_arr.std(),
            f0_arr.max() - f0_arr.min(),
        ], dtype=np.float32)

    def _extract_mfcc_stats(self, waveform: np.ndarray, sr: int = 16000,
                            n_mfcc: int = 10) -> np.ndarray:
        """提取MFCC统计（均值+方差）

        模拟耳蜗核对频谱包络的提取。
        简化版：用mel频谱的DCT近似MFCC。
        """
        try:
            mel = self.audio_encoder._waveform_to_mel(waveform)  # (80, T)
            mel_np = mel.numpy() if isinstance(mel, torch.Tensor) else mel
            # 简化MFCC：对mel频谱做DCT（只取前n_mfcc）
            from scipy.fft import dct
            mfcc = dct(mel_np, type=2, axis=0, norm='ortho')[:n_mfcc, :]
            # 统计：每维均值+方差
            mean = mfcc.mean(axis=1)
            std = mfcc.std(axis=1)
            return np.concatenate([mean, std]).astype(np.float32)
        except Exception as e:
            logger.debug("_extract_mfcc_stats 执行失败: %s", e)
            # scipy不可用时降级：用mel频谱均值+方差
            mel = self.audio_encoder._waveform_to_mel(waveform)
            mel_np = mel.numpy() if isinstance(mel, torch.Tensor) else mel
            mean = mel_np[:n_mfcc, :].mean(axis=1)
            std = mel_np[:n_mfcc, :].std(axis=1)
            return np.concatenate([mean, std]).astype(np.float32)

    def extract_stats(self, waveform: np.ndarray) -> torch.Tensor:
        """提取频率统计特征（F0+MFCC统计）"""
        f0 = self._extract_f0_stats(waveform)
        mfcc = self._extract_mfcc_stats(waveform, n_mfcc=self.n_mfcc_stats)
        stats = np.concatenate([f0, mfcc])
        # 归一化
        stats = stats / (np.abs(stats).max() + 1e-8)
        return torch.from_numpy(stats).float()

    def forward(self, mel: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            mel: (B, 80, T) mel频谱
            stats: (B, stats_dim) 频率统计特征

        Returns:
            (B, embedding_dim) L2归一化的说话人embedding
        """
        audio_feat = self.audio_encoder(mel)  # (B, 256)
        combined = torch.cat([audio_feat, stats], dim=-1)  # (B, 279)
        embedding = self.speaker_head(combined)  # (B, embedding_dim)
        # L2归一化
        embedding = F.normalize(embedding, p=2, dim=-1)
        return embedding

    def predict(self, waveform: np.ndarray) -> Dict[str, Any]:
        """从波形预测说话人embedding（推理接口）

        Args:
            waveform: np.ndarray 原始音频波形

        Returns:
            {'embedding': np.ndarray, 'embedding_dim': int}
        """
        mel = self.audio_encoder._waveform_to_mel(waveform)
        target_len = 100
        if mel.size(1) < target_len:
            mel = F.pad(mel, (0, target_len - mel.size(1)))
        else:
            mel = mel[:, :target_len]
        mel = mel.unsqueeze(0)  # (1, 80, 100)

        stats = self.extract_stats(waveform).unsqueeze(0)  # (1, stats_dim)

        self.eval()
        with torch.no_grad():
            emb = self.forward(mel, stats)

        return {
            'embedding': emb[0].cpu().numpy(),
            'embedding_dim': self.embedding_dim,
        }

    def set_num_speakers(self, num_speakers: int):
        """设置分类头（训练用）"""
        self._num_speakers = num_speakers
        self.classifier = nn.Linear(self.embedding_dim, num_speakers)

    def forward_with_classifier(self, mel: torch.Tensor,
                                stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """训练用：同时返回embedding和分类logits"""
        embedding = self.forward(mel, stats)
        logits = self.classifier(embedding)
        return embedding, logits


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦相似度"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ══════════════════════════════════════════════════════════════
# 自训练脚本
# ══════════════════════════════════════════════════════════════

def generate_speaker_corpus(
    n_speakers: int = 6,
    sentences_per_speaker: int = 10,
    cache_dir: str = "data/speaker/corpus",
) -> List[Dict[str, Any]]:
    """生成虚拟说话人语料

    每个虚拟说话人用固定的rate/pitch组合合成语音。
    说话人之间的rate/pitch差异足够大，确保可区分。
    """
    import tempfile
    import wave

    os.makedirs(cache_dir, exist_ok=True)

    # 定义虚拟说话人（rate, pitch组合）
    speaker_configs = [
        {"name": "speaker_0_low",  "rate": -3, "pitch": -3},
        {"name": "speaker_1_mid",  "rate": 0,  "pitch": 0},
        {"name": "speaker_2_high", "rate": 3,  "pitch": 3},
        {"name": "speaker_3_slow", "rate": -5, "pitch": 1},
        {"name": "speaker_4_fast", "rate": 5,  "pitch": -1},
        {"name": "speaker_5_hi",   "rate": 1,  "pitch": 5},
    ]
    speaker_configs = speaker_configs[:n_speakers]

    sentences = [
        "你好，今天天气很好",
        "我想知道现在几点了",
        "请帮我打开窗户",
        "这个东西真的太棒了",
        "我感到非常难过",
        "你怎么能这样做",
        "哇，太不可思议了",
        "我有点害怕",
        "明天我们一起去公园",
        "这个问题需要仔细思考",
    ][:sentences_per_speaker]

    dataset = []
    print(f"=== 生成虚拟说话人语料 ===")
    print(f"说话人数: {n_speakers}, 每说话人句子数: {sentences_per_speaker}")

    for spk_idx, spk in enumerate(speaker_configs):
        for sent_idx, sentence in enumerate(sentences):
            cache_file = os.path.join(
                cache_dir, f"{spk['name']}_{sent_idx}.wav"
            )

            if os.path.exists(cache_file) and os.path.getsize(cache_file) > 1000:
                waveform = _load_wav(cache_file)
            else:
                wav_path = _sapi_synthesize(
                    sentence, rate=spk["rate"], pitch=spk["pitch"],
                    output_path=cache_file
                )
                if wav_path is None:
                    continue
                waveform = _load_wav(wav_path)

            if waveform is None or len(waveform) < 1000:
                continue

            max_val = np.abs(waveform).max()
            if max_val > 0:
                waveform = waveform / max_val

            dataset.append({
                'waveform': waveform,
                'speaker_id': spk_idx,
                'speaker_name': spk['name'],
                'text': sentence,
            })

    print(f"语料生成完成: {len(dataset)} 条")
    spk_counts = {}
    for d in dataset:
        spk_counts[d['speaker_name']] = spk_counts.get(d['speaker_name'], 0) + 1
    print(f"说话人分布: {spk_counts}")
    return dataset


def _sapi_synthesize(text: str, rate: int = 0, pitch: int = 0,
                     output_path: str = None) -> Optional[str]:
    """TTS合成wav（[P398] 委托 OSAL，跨平台；pitch 参数保留签名兼容）"""
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".wav")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        ok = get_os_adapter().text_to_speech(text, output_path, rate=rate)
        if ok and os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            return output_path
    except Exception as e:
        logger.warning("_sapi_synthesize 执行失败: %s", e)
    return None


def _load_wav(path: str, target_sr: int = 16000) -> Optional[np.ndarray]:
    """加载wav"""
    try:
        import wave
        with wave.open(path, 'rb') as wf:
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()

        if sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)

        if sr != target_sr:
            ratio = target_sr / sr
            new_len = int(len(data) * ratio)
            indices = np.linspace(0, len(data) - 1, new_len)
            data = np.interp(indices, np.arange(len(data)), data)

        return data.astype(np.float32)
    except Exception as e:
        logger.warning("_load_wav 执行失败: %s", e)
        return None


def train_speaker_embedding(*args, **kwargs):
    """[P1052-说话人收口批] 已废弃：SAPI 虚拟 rate/pitch 说话人 + 自带优化器/backward/
    torch.save 的训练孤岛。

    虚拟说话人标签由 rate/pitch 合成差异派生，属循环论证，不构成真实能力证据，且本函数
    违反统一计算图与唯一保存入口约束。真实说话人识别闭环见：
      speaker_identification_trainable.SpeakerIdentificationTrainable
    （真实 RAVDESS 24 个演员标签，共享 AudioEncoder 单例，保存走 weight_save_contract）。
    """
    import warnings as _w
    _w.warn(
        "train_speaker_embedding 已废弃（SAPI 孤岛 + torch.save）；真实闭环走 "
        "speaker_identification_trainable，保存走 weight_save_contract",
        DeprecationWarning, stacklevel=2,
    )
    raise RuntimeError(
        "train_speaker_embedding 已停用；请改用 SpeakerIdentificationTrainable"
    )


if __name__ == "__main__":
    print("=" * 60)
    print("[P117-P4] 轻量说话人embedding自训练")
    print("=" * 60)

    dataset = generate_speaker_corpus(n_speakers=6, sentences_per_speaker=10)

    if len(dataset) < 10:
        print("语料太少，无法训练")
        sys.exit(1)

    model = train_speaker_embedding(
        dataset,
        epochs=40,
        batch_size=8,
        lr=1e-3,
        save_path="data/speaker/speaker_embedding.pt"
    )

    print("\n完成!")
