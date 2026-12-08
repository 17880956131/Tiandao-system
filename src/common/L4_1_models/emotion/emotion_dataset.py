# -*- coding: utf-8 -*-
"""[P1052-批10] RAVDESS 真实情绪数据 loader（数据管线组件，非训练孤岛）。

边界（规则 Q / P145 / P382）：
  - 本模块只做"真实 wav → 确定性韵律特征 + 文件名标签"的加载，无可训练参数、
    无优化器、无 backward、无训练循环，不构成训练孤岛；
  - 数据定位走配置（load_yaml_config）+ path_canon.canonicalize，源码内不写
    绝对路径、不硬编码数据集目录；
  - 复用既有确定性机械层 ProsodyFeatureExtractor（pitch/energy/rate）与
    normalize_features，不重写特征提取；无 randn/无合成/无缓存回放。

输出：
  features : (N,3,n_frames) float32，对齐 emotion_reconstruction 的 (B,3,T) 输入契约
  labels   : (N,) int64，文件名派生的 8 类情绪索引（自监督重构 head 不读标签，
             标签仅用于平凡基线与诚实对照，不被生产 head 消费）
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT  # noqa: E402
from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402
from common.L4_1_models.sensory.prosody_reconstruction import (  # noqa: E402
    make_feature_extractor,
    normalize_features,
)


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


def load_ravdess_emotion(
    config_name: str = "ravdess_emotion",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """按配置加载 RAVDESS 真实 wav → (features (N,3,T), labels (N,))。"""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    cfg = load_yaml_config(config_name)["dataset"]
    canon_root = path_canon.canonicalize(cfg["root"])
    data_root = Path(PROJECT_ROOT) / canon_root
    if not data_root.exists():
        raise FileNotFoundError(
            f"RAVDESS 数据目录不存在: {canon_root}（请先下载真实数据，禁止合成占位）"
        )

    target_sr = int(cfg["target_sr"])
    n_frames = int(cfg["n_frames"])
    label_idx = int(cfg["label_field_index"])
    label_off = int(cfg["label_offset"])

    extractor = make_feature_extractor(n_frames=n_frames)
    files = sorted(data_root.glob(cfg["glob"]))
    if not files:
        raise RuntimeError(f"{data_root} 下未匹配到 wav（glob={cfg['glob']}）")

    feats, labels = [], []
    for fp in files:
        sr, raw = wavfile.read(str(fp))
        wav = _to_float_mono(raw)
        if int(sr) != target_sr:
            wav = resample_poly(wav, target_sr, int(sr)).astype(np.float32)
        feat = extractor.extract(wav)                      # (3,n_frames)
        feats.append(feat)
        labels.append(int(fp.stem.split("-")[label_idx]) - label_off)

    features = normalize_features(
        torch.from_numpy(np.stack(feats).astype(np.float32))
    )
    label_tensor = torch.tensor(labels, dtype=torch.int64)
    if not torch.isfinite(features).all():
        raise RuntimeError("加载特征出现非有限值，禁止继续")
    return features, label_tensor


def seeded_split(
    n: int, seed: int = 2026, test_ratio: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """确定性固定切分（seed 固定的随机置换），返回 (train_idx, test_idx)。"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_test = int(round(n * test_ratio))
    return perm[n_test:], perm[:n_test]
