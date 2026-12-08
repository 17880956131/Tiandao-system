# -*- coding: utf-8 -*-
"""[P1052-说话人收口批] 真实说话人识别数据 loader（数据管线，非训练孤岛）。

边界（规则 Q / P145 / P382）：
  - 本模块只做"真实 wav → 真实 log-mel (80,T) + 真实说话人标签"，无可训练参数、无
    优化器、无 backward、无训练循环，不构成训练孤岛；
  - mel 提取复用注入的共享 AudioEncoder 的确定性 _waveform_to_mel（纯 STFT+mel 滤波
    +log1p，无 randn），调用方须传入同一个共享单例，禁止本模块自建第二个 AudioEncoder；
  - 数据定位走 load_yaml_config + path_canon.canonicalize，不写绝对路径；
  - 说话人标签由真实文件名的演员段（24 个真实演员）派生；情绪码仅用于诚实分源诊断。
    无合成/无缓存回放。

输出：
  mels      : (N,80,n_frames) float32 真实 log-mel
  speakers  : (N,) int64 24 类真实说话人标签（0..23）
  emotions  : (N,) int64 真实情绪码（1..8，仅诊断用）
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT  # noqa: E402
from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402


def _to_float_mono(data):
    """wav 整数/多声道 → 单声道 float32。"""
    import numpy as np

    if data.dtype == np.int16:
        data = data.astype("float32") / 32768.0
    elif data.dtype == np.int32:
        data = data.astype("float32") / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype("float32") - 128.0) / 128.0
    else:
        data = data.astype("float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def _fixed_mel(encoder, wav, n_frames: int) -> torch.Tensor:
    """真实波形 → (80,n_frames) 定长 log-mel（确定性裁剪/填充）。"""
    mel = encoder._waveform_to_mel(wav)
    if mel.size(1) < n_frames:
        mel = torch.nn.functional.pad(mel, (0, n_frames - mel.size(1)))
    else:
        mel = mel[:, :n_frames]
    return mel


def _canon_root(rel: str) -> Path:
    canon = path_canon.canonicalize(rel)
    p = Path(PROJECT_ROOT) / canon
    if not p.exists():
        raise FileNotFoundError(f"真实数据目录不存在: {canon}（禁止合成占位）")
    return p


def load_speaker_identification(
    encoder,
    config_name: str = "speaker_identification",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """加载真实 RAVDESS → (mels (N,80,F), speakers (N,), emotions (N,))。"""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    cfg = load_yaml_config(config_name)["speaker"]
    target_sr = int(cfg["target_sr"])
    n_frames = int(cfg["n_frames"])
    num_speakers = int(cfg["num_speakers"])
    rav = cfg["ravdess"]
    spk_field = int(rav["speaker_field_index"])
    emo_field = int(rav["emotion_field_index"])

    rav_root = _canon_root(rav["root"])
    files = sorted(rav_root.glob(rav["glob"]))
    if not files:
        raise RuntimeError(f"{rav_root} 未匹配到 wav（glob={rav['glob']}）")

    mels = []
    speakers = []
    emotions = []
    for fp in files:
        parts = fp.stem.split("-")
        actor = int(parts[spk_field])
        if not (1 <= actor <= num_speakers):
            raise RuntimeError(f"演员编号越界: {actor}（{fp.name}）")
        sr, raw = wavfile.read(str(fp))
        wav = _to_float_mono(raw)
        if int(sr) != target_sr:
            wav = resample_poly(wav, target_sr, int(sr)).astype("float32")
        mels.append(_fixed_mel(encoder, wav, n_frames))
        speakers.append(actor - 1)                 # 0..23
        emotions.append(int(parts[emo_field]))

    mel_tensor = torch.stack(mels).to(torch.float32)
    speaker_tensor = torch.tensor(speakers, dtype=torch.int64)
    emotion_tensor = torch.tensor(emotions, dtype=torch.int64)
    if not torch.isfinite(mel_tensor).all():
        raise RuntimeError("真实 mel 出现非有限值，禁止继续")
    return mel_tensor, speaker_tensor, emotion_tensor


def seeded_split(
    n: int, seed: int = 2026, test_ratio: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """确定性固定切分（seed 固定的随机置换），返回 (train_idx, test_idx)。"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_test = int(round(n * test_ratio))
    return perm[n_test:], perm[:n_test]
