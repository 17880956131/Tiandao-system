# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""[P117-P5] 听觉注意力选择门控 — 对应人脑前额叶+顶叶的选择性注意

设计原理（神经科学依据）：
  人脑没有单独的"语音分离脑区"，而是多区域协同：
    耳蜗/上橄榄核 → A1/STG → 前额叶PFC(选择性注意) → 顶叶(空间注意)
  核心：人脑不是"分离波形"，而是"选择关注"——
    top-down信号增强目标声源，抑制其他声音。
    mask = 注意力权重，由认知目标驱动。

架构：
  混合音频 → AudioEncoder时频特征(B,C,T) → AuditoryAttentionGate
    ↑                                    ↑
    │                          top-down: 目标说话人embedding(P4)
    │                          + 空间位置(世界模型)
    ↓                                    ↓
  被抑制声音                       sigmoid mask(B,1,T)
                            被选择特征 = 输入 × mask → 语言区/认知矩阵

训练：自监督——混合语音→mask→分离目标语音，MSE损失。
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


class AuditoryAttentionGate(nn.Module):
    """听觉注意力选择门控 — 对应人脑前额叶选择性注意

    top-down条件驱动的时频掩码预测：
      - 输入：时频特征 (B, C, T) + 条件向量 (B, cond_dim)
      - 输出：sigmoid mask (B, 1, T) + 被选择特征 (B, C, T)

    条件向量来源：
      - 目标说话人embedding（P4 SpeakerEmbeddingExtractor，128维）
      - 空间位置（世界模型，可选）
      - 认知目标（认知矩阵，可选）
    """

    def __init__(
        self,
        feature_dim: int = 256,
        cond_dim: int = 128,
        hidden_dim: int = 64,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.cond_dim = cond_dim

        # 条件投影：cond_dim → hidden_dim，扩展到时间维度
        self.cond_projection = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 掩码预测：特征+条件 → Conv1d → sigmoid mask
        self.mask_predictor = nn.Sequential(
            nn.Conv1d(feature_dim + hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        # 可选：掩码平滑（后处理，减少突变）
        self.mask_smoothing = nn.AvgPool1d(kernel_size=5, stride=1, padding=2)

    def forward(
        self,
        features: torch.Tensor,
        condition: torch.Tensor,
        smooth_mask: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """前向传播

        Args:
            features: (B, C, T) 时频特征（AudioEncoder.forward_temporal输出）
            condition: (B, cond_dim) top-down条件向量（目标说话人embedding等）
            smooth_mask: 是否平滑掩码

        Returns:
            {
                'mask': (B, 1, T) sigmoid注意力掩码,
                'selected': (B, C, T) 被选择特征（features * mask）,
                'suppressed': (B, C, T) 被抑制特征（features * (1-mask)）,
                'condition_proj': (B, hidden_dim) 投影后的条件向量,
            }
        """
        B, C, T = features.shape

        # 条件投影并扩展到时间维度
        cond_proj = self.cond_projection(condition)  # (B, hidden)
        cond_expanded = cond_proj.unsqueeze(-1).expand(-1, -1, T)  # (B, hidden, T)

        # 拼接特征和条件
        combined = torch.cat([features, cond_expanded], dim=1)  # (B, C+hidden, T)

        # 预测掩码
        mask = self.mask_predictor(combined)  # (B, 1, T)

        if smooth_mask:
            mask = self.mask_smoothing(mask)
            mask = torch.clamp(mask, 0.0, 1.0)

        # 应用掩码
        selected = features * mask  # (B, C, T)
        suppressed = features * (1 - mask)  # (B, C, T)

        return {
            'mask': mask,
            'selected': selected,
            'suppressed': suppressed,
            'condition_proj': cond_proj,
        }

    def predict_mask(self, features: torch.Tensor,
                     condition: torch.Tensor) -> np.ndarray:
        """推理接口：预测注意力掩码

        Args:
            features: (1, C, T) 时频特征
            condition: (1, cond_dim) 条件向量

        Returns:
            (T,) numpy数组的掩码值
        """
        self.eval()
        with torch.no_grad():
            result = self.forward(features, condition)
        return result['mask'][0, 0].cpu().numpy()


class MixedSpeechGenerator:
    """混合语音生成器 — 生成两人混合语音作为训练数据

    用SAPI合成两个不同"说话人"（不同rate/pitch）的语音，然后叠加。
    对应鸡尾酒会问题的简化版。
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def synthesize_speaker(self, text: str, rate: int = 0,
                           output_path: str = None) -> Optional[np.ndarray]:
        """合成单个说话人的语音（[P398] 委托 OSAL，跨平台）"""
        if output_path is None:
            output_path = tempfile.mktemp(suffix=".wav")
        output_path = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            ok = get_os_adapter().text_to_speech(text, output_path, rate=rate)
            if ok and os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                return self._load_wav(output_path)
        except Exception as e:
            logger.warning("synthesize_speaker 执行失败: %s", e)
        return None

    def _load_wav(self, path: str) -> Optional[np.ndarray]:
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
            if sr != self.sample_rate:
                ratio = self.sample_rate / sr
                new_len = int(len(data) * ratio)
                indices = np.linspace(0, len(data) - 1, new_len)
                data = np.interp(indices, np.arange(len(data)), data)
            return data.astype(np.float32)
        except Exception as e:
            logger.warning("_load_wav 执行失败: %s", e)
            return None

    def generate_mixture(
        self,
        text_a: str,
        text_b: str,
        rate_a: int = -3,
        rate_b: int = 3,
        snr_db: float = 0.0,
        cache_dir: str = "data/auditory_attention/corpus",
    ) -> Optional[Dict[str, Any]]:
        """生成混合语音样本

        Args:
            text_a: 说话人A的文本（目标）
            text_b: 说话人B的文本（干扰）
            rate_a: 说话人A的语速
            rate_b: 说话人B的语速
            snr_db: 信噪比（目标/干扰）
            cache_dir: 缓存目录

        Returns:
            {
                'mixture': np.ndarray 混合波形,
                'target': np.ndarray 目标波形,
                'interferer': np.ndarray 干扰波形,
                'target_rate': int,
                'interferer_rate': int,
            }
        """
        os.makedirs(cache_dir, exist_ok=True)

        # 合成两个说话人
        cache_a = os.path.join(cache_dir, f"spkA_{rate_a}_{hash(text_a) % 10000}.wav")
        cache_b = os.path.join(cache_dir, f"spkB_{rate_b}_{hash(text_b) % 10000}.wav")

        wave_a = self.synthesize_speaker(text_a, rate=rate_a, output_path=cache_a)
        wave_b = self.synthesize_speaker(text_b, rate=rate_b, output_path=cache_b)

        if wave_a is None or wave_b is None:
            return None

        # 对齐长度
        max_len = max(len(wave_a), len(wave_b))
        wave_a = np.pad(wave_a, (0, max_len - len(wave_a)))
        wave_b = np.pad(wave_b, (0, max_len - len(wave_b)))

        # 归一化
        wave_a = wave_a / (np.abs(wave_a).max() + 1e-8)
        wave_b = wave_b / (np.abs(wave_b).max() + 1e-8)

        # 按SNR调整干扰音量
        snr_linear = 10 ** (snr_db / 20.0)
        wave_b_scaled = wave_b / snr_linear

        # 混合
        mixture = wave_a + wave_b_scaled
        mixture = mixture / (np.abs(mixture).max() + 1e-8)

        return {
            'mixture': mixture.astype(np.float32),
            'target': wave_a.astype(np.float32),
            'interferer': wave_b_scaled.astype(np.float32),
            'target_rate': rate_a,
            'interferer_rate': rate_b,
        }


def generate_training_corpus(
    n_samples: int = 60,
    cache_dir: str = "data/auditory_attention/corpus",
) -> List[Dict[str, Any]]:
    """生成训练语料

    每个样本：两个不同语速的说话人混合，目标是分离出说话人A。
    """
    print("=== 生成听觉注意力训练语料 ===")

    sentences = [
        "你好今天天气很好",
        "我想知道现在几点了",
        "请帮我打开窗户",
        "这个东西真的太棒了",
        "我感到非常难过",
        "你怎么能这样做",
        "哇太不可思议了",
        "我有点害怕",
        "明天我们一起去公园",
        "这个问题需要仔细思考",
    ]

    # 说话人配置（rate组合）
    speaker_pairs = [
        (-3, 3),   # A慢B快
        (0, 5),    # A正常B很快
        (-5, 0),   # A很慢B正常
        (2, -2),   # A快B慢
        (-2, 4),   # A稍慢B快
    ]

    generator = MixedSpeechGenerator()
    dataset = []

    for i in range(n_samples):
        text_a = sentences[i % len(sentences)]
        text_b = sentences[(i + 3) % len(sentences)]
        rate_a, rate_b = speaker_pairs[i % len(speaker_pairs)]

        sample = generator.generate_mixture(
            text_a, text_b, rate_a=rate_a, rate_b=rate_b,
            snr_db=0.0, cache_dir=cache_dir
        )
        if sample is not None:
            # 目标说话人条件：用rate作为简单条件（实际应用中用说话人embedding）
            sample['condition'] = np.array([rate_a / 10.0], dtype=np.float32)
            dataset.append(sample)

        if (i + 1) % 10 == 0:
            print(f"  已生成 {i+1}/{n_samples}")

    print(f"语料生成完成: {len(dataset)} 条")
    return dataset


def train_auditory_attention(*args, **kwargs):
    """[P1052-源分离收口批] 已废弃：SAPI 混合语料 + 自带优化器/backward 的训练孤岛。

    SAPI 合成的混合/目标不构成真实分离能力证据，且本函数违反统一计算图与唯一保存入口。
    真实源分离闭环见：
      auditory_source_separation_trainable.AuditorySourceSeparationTrainable
    （真实 RAVDESS 不同演员确定性线性混合 + 真实干净目标 + 真实 one-hot 条件，
    共享 AudioEncoder 单例，保存走 weight_save_contract）。
    """
    import warnings as _w
    _w.warn(
        "train_auditory_attention 已废弃（SAPI 孤岛）；真实闭环走 "
        "auditory_source_separation_trainable，保存走 weight_save_contract",
        DeprecationWarning, stacklevel=2,
    )
    raise RuntimeError(
        "train_auditory_attention 已停用；请改用 AuditorySourceSeparationTrainable"
    )


if __name__ == "__main__":
    print("=" * 60)
    print("[P117-P5] 听觉注意力选择门控自训练")
    print("=" * 60)

    dataset = generate_training_corpus(n_samples=60)

    if len(dataset) < 10:
        print("语料太少，无法训练")
        sys.exit(1)

    audio_encoder, gate = train_auditory_attention(
        dataset,
        epochs=40,
        batch_size=4,
        lr=1e-3,
        save_path="data/auditory_attention/auditory_attention_gate.pt"
    )

    # 快速验证
    print("\n=== 快速验证 ===")
    sample = dataset[0]
    mel = audio_encoder._waveform_to_mel(sample['mixture'])
    if mel.size(1) < 100:
        mel = F.pad(mel, (0, 100 - mel.size(1)))
    else:
        mel = mel[:, :100]
    mel_batch = mel.unsqueeze(0)
    cond = torch.from_numpy(sample['condition']).unsqueeze(0).float()

    with torch.no_grad():
        feat = audio_encoder.forward_temporal(mel_batch)
        result = gate(feat, cond)
        mask = result['mask'][0, 0].numpy()

    print(f"  掩码均值: {mask.mean():.3f}")
    print(f"  掩码范围: [{mask.min():.3f}, {mask.max():.3f}]")
    print(f"  掩码非零比例: {(mask > 0.1).mean():.1%}")
    print(f"  目标说话人rate: {sample['target_rate']}")
    print(f"  干扰说话人rate: {sample['interferer_rate']}")

    print("\n完成!")
