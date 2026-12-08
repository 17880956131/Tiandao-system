# -*- coding: utf-8 -*-
"""[P1052-监督SER批] 真实语音情感识别（SER）数据 loader（数据管线，非训练孤岛）。

边界（规则 Q / P145 / P382）：
  - 本模块只做"真实 wav → 真实 log-mel (80,T) + 真实标签"，无可训练参数、无优化器、
    无 backward、无训练循环，不构成训练孤岛；
  - mel 提取复用注入的共享 AudioEncoder 的确定性 _waveform_to_mel（纯 STFT+mel 滤波+
    log1p，无 randn），调用方须传入同一个共享单例，禁止本模块自建第二个 AudioEncoder；
  - 数据定位走 load_yaml_config + path_canon.canonicalize，不写绝对路径；
  - 标签全部由真实目录名/文件名派生；RAVDESS 的 calm/disgust 无干净 6 类目标，按配置
    排除而非硬映射；无合成/无缓存回放。

输出：
  mels   : (N,80,n_frames) float32 真实 log-mel
  labels : (N,) int64 6 类标签
  source : (N,) bool（True=RAVDESS，False=六情绪目录），仅用于诚实分布分析
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT  # noqa: E402
from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402


def _to_float_mono(data: np.ndarray) -> np.ndarray:
    """wav 整数/多声道 → 单声道 float32。"""
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def _fixed_mel(encoder, wav: np.ndarray, n_frames: int) -> torch.Tensor:
    """真实波形 → (80,n_frames) 定长 log-mel（确定性裁剪/填充）。"""
    mel = encoder._waveform_to_mel(wav)          # (80,T)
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


def load_speech_emotion(
    encoder,
    config_name: str = "speech_emotion_ser",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """加载两个真实数据源 → (mels (N,80,F), labels (N,), source (N,))。"""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    cfg = load_yaml_config(config_name)["ser"]
    target_sr = int(cfg["target_sr"])
    n_frames = int(cfg["n_frames"])

    mels: List[torch.Tensor] = []
    labels: List[int] = []
    source: List[bool] = []

    # ── 数据源 1：六情绪目录（标签=目录名映射）──
    pool_cfg = cfg["emotion_pool"]
    pool_root = _canon_root(pool_cfg["root"])
    folder_map: Dict[str, int] = pool_cfg["folders"]
    for folder, y in folder_map.items():
        for fp in sorted((pool_root / folder).glob(pool_cfg["glob"])):
            sr, raw = wavfile.read(str(fp))
            wav = _to_float_mono(raw)
            if int(sr) != target_sr:
                wav = resample_poly(wav, target_sr, int(sr)).astype(np.float32)
            mels.append(_fixed_mel(encoder, wav, n_frames))
            labels.append(int(y))
            source.append(False)

    # ── 数据源 2：RAVDESS（标签=文件名情绪码映射，缺码自动排除）──
    rav_cfg = cfg["ravdess"]
    rav_root = _canon_root(rav_cfg["root"])
    field_idx = int(rav_cfg["label_field_index"])
    code_map = {int(k): int(v) for k, v in rav_cfg["code_to_label"].items()}
    files = sorted(rav_root.glob(rav_cfg["glob"]))
    if not files:
        raise RuntimeError(f"{rav_root} 未匹配到 wav（glob={rav_cfg['glob']}）")
    for fp in files:
        code = int(fp.stem.split("-")[field_idx])
        if code not in code_map:
            continue                                   # calm/disgust 等，干净排除
        sr, raw = wavfile.read(str(fp))
        wav = _to_float_mono(raw)
        if int(sr) != target_sr:
            wav = resample_poly(wav, target_sr, int(sr)).astype(np.float32)
        mels.append(_fixed_mel(encoder, wav, n_frames))
        labels.append(code_map[code])
        source.append(True)

    mel_tensor = torch.stack(mels).to(torch.float32)
    label_tensor = torch.tensor(labels, dtype=torch.int64)
    source_tensor = torch.tensor(source, dtype=torch.bool)
    if not torch.isfinite(mel_tensor).all():
        raise RuntimeError("真实 mel 出现非有限值，禁止继续")
    return mel_tensor, label_tensor, source_tensor


def seeded_split(
    n: int, seed: int = 2026, test_ratio: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """确定性固定切分（seed 固定的随机置换），返回 (train_idx, test_idx)。"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_test = int(round(n * test_ratio))
    return perm[n_test:], perm[:n_test]
