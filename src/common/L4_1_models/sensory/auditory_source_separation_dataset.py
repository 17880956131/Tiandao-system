# -*- coding: utf-8 -*-
"""[P1052-源分离收口批] 真实听觉源分离数据 loader（数据管线，非训练孤岛）。

边界（规则 Q / P145 / P382）：
  - 只做"真实 wav 确定性混合 → 真实 log-mel + 真实干净目标 + 真实说话人 one-hot"，无
    可训练参数、无优化器、无 backward、无训练循环，不构成训练孤岛；
  - mixture = 两个不同真实演员 wav 的固定权重线性叠加，干净目标 = 同一确定性缩放后的
    真实目标 wav；不是 SAPI 合成标签、不是随机噪声、无缓存回放；
  - mel 提取复用注入的共享 AudioEncoder 的确定性 _waveform_to_mel（无 randn），调用方
    传入同一个共享单例，禁止本模块自建第二个 AudioEncoder；
  - 数据定位走 load_yaml_config + path_canon.canonicalize，不写绝对路径。

输出：
  mix_mels   : (N,80,F) 真实混合 log-mel
  tgt_mels   : (N,80,F) 真实干净目标 log-mel
  conditions : (N,24) 目标说话人 one-hot（真实演员派生，替代合成 rate 标量）
  meta       : list[dict] 目标/干扰演员、目标情绪，仅用于诚实分源诊断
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


def _fixed_waveform(wav: np.ndarray, n_samples: int) -> np.ndarray:
    if len(wav) < n_samples:
        wav = np.pad(wav, (0, n_samples - len(wav)))
    else:
        wav = wav[:n_samples]
    return wav.astype("float32")


def _fixed_mel(encoder, wav: np.ndarray, n_frames: int) -> torch.Tensor:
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


def _load_waveform(fp: Path, target_sr: int) -> np.ndarray:
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    sr, raw = wavfile.read(str(fp))
    wav = _to_float_mono(raw)
    if int(sr) != target_sr:
        wav = resample_poly(wav, target_sr, int(sr)).astype("float32")
    return wav


def load_auditory_source_separation(
    encoder,
    config_name: str = "auditory_source_separation",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict]]:
    """真实确定性混合 → (mix_mels, tgt_mels, conditions, meta)。"""
    cfg = load_yaml_config(config_name)["separation"]
    target_sr = int(cfg["target_sr"])
    n_frames = int(cfg["n_frames"])
    n_samples = int(cfg["waveform_samples"])
    n_mix = int(cfg["n_mixtures"])
    num_speakers = int(cfg["num_speakers"])
    g_t = float(cfg["target_gain"])
    g_i = float(cfg["interferer_gain"])
    seed = int(cfg["seed"])
    rav = cfg["ravdess"]
    actor_field = int(rav["actor_field_index"])
    emo_field = int(rav["emotion_field_index"])

    root = _canon_root(rav["root"])
    # 按真实演员归档
    actor_files: Dict[int, List[Path]] = {a: [] for a in range(num_speakers)}
    for fp in sorted(root.glob(rav["glob"])):
        parts = fp.stem.split("-")
        actor = int(parts[actor_field]) - 1
        if 0 <= actor < num_speakers:
            actor_files[actor].append(fp)
    if any(len(v) == 0 for v in actor_files.values()):
        raise RuntimeError("存在无样本演员，无法构造平衡混合")

    rng = np.random.RandomState(seed)
    mix_mels, tgt_mels, conds, meta = [], [], [], []
    for i in range(n_mix):
        a = i % num_speakers                       # 目标演员，保证各 30 次
        b = int(rng.randint(1, num_speakers))
        b = (a + b) % num_speakers                # 干扰演员，必 != a
        t_fp = actor_files[a][int(rng.randint(len(actor_files[a])))]
        x_fp = actor_files[b][int(rng.randint(len(actor_files[b])))]

        t_wav = _fixed_waveform(_load_waveform(t_fp, target_sr), n_samples)
        x_wav = _fixed_waveform(_load_waveform(x_fp, target_sr), n_samples)

        raw_mix = g_t * t_wav + g_i * x_wav
        peak = float(np.abs(raw_mix).max()) + 1e-8
        s = 0.99 / peak                          # 同一确定性缩放
        mix_out = (s * raw_mix).astype("float32")
        tgt_out = (s * g_t * t_wav).astype("float32")

        mix_mels.append(_fixed_mel(encoder, mix_out, n_frames))
        tgt_mels.append(_fixed_mel(encoder, tgt_out, n_frames))
        onehot = torch.zeros(num_speakers, dtype=torch.float32)
        onehot[a] = 1.0
        conds.append(onehot)
        meta.append({
            "target_actor": a,
            "interferer_actor": b,
            "target_emotion": int(t_fp.stem.split("-")[emo_field]),
        })

    mix_tensor = torch.stack(mix_mels).to(torch.float32)
    tgt_tensor = torch.stack(tgt_mels).to(torch.float32)
    cond_tensor = torch.stack(conds).to(torch.float32)
    if not torch.isfinite(mix_tensor).all() or not torch.isfinite(tgt_tensor).all():
        raise RuntimeError("真实 mel 出现非有限值，禁止继续")
    return mix_tensor, tgt_tensor, cond_tensor, meta


def seeded_split(
    n: int, seed: int = 2026, test_ratio: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_test = int(round(n * test_ratio))
    return perm[n_test:], perm[:n_test]
