# -*- coding: utf-8 -*-
"""
特征提取器 — 公共特征提取
========================

提取多传感器数据的公共特征：
- 图像：边缘、颜色直方图、纹理等低级特征
- 音频：MFCC、频谱图、能量等
- 触觉：统计特征、频域特征

架构:
  StandardizedFrame → FeatureExtractor → FeatureVector
"""
from __future__ import annotations

import numpy as np
import torch
from typing import Optional, Dict, Any, List, Tuple
from .standardized_frame import StandardizedFrame


class FeatureExtractor:
    """
    公共特征提取器。
    
    对不同类型的传感器数据提取统一的特征向量，用于下游模块共享。
    """

    def __init__(
        self,
        image_feature_dim: int = 128,
        audio_feature_dim: int = 128,
        touch_feature_dim: int = 64,
        enable_mfcc: bool = True,
        enable_color_hist: bool = True,
        enable_edge: bool = True,
    ):
        self.image_feature_dim = image_feature_dim
        self.audio_feature_dim = audio_feature_dim
        self.touch_feature_dim = touch_feature_dim
        self.enable_mfcc = enable_mfcc
        self.enable_color_hist = enable_color_hist
        self.enable_edge = enable_edge

    def extract(self, frame: StandardizedFrame) -> Dict[str, Any]:
        """提取特征。"""
        features = {
            "sensor_type": frame.sensor_type,
            "timestamp_ns": frame.timestamp_ns,
            "features": {},
            "feature_vector": None,
        }

        if frame.sensor_type == "camera":
            img_features = self._extract_image_features(frame)
            features["features"].update(img_features)
            features["feature_vector"] = self._build_image_vector(img_features)

        elif frame.sensor_type == "audio":
            audio_features = self._extract_audio_features(frame)
            features["features"].update(audio_features)
            features["feature_vector"] = self._build_audio_vector(audio_features)

        elif frame.sensor_type == "touch":
            touch_features = self._extract_touch_features(frame)
            features["features"].update(touch_features)
            features["feature_vector"] = self._build_touch_vector(touch_features)

        else:
            features["feature_vector"] = self._build_generic_vector(frame)

        return features

    def _extract_image_features(self, frame: StandardizedFrame) -> Dict[str, np.ndarray]:
        """提取图像特征。"""
        features = {}
        data = frame.data.cpu().numpy()

        if data.ndim == 3 and data.shape[0] in (1, 3):
            if data.shape[0] == 3:
                gray = np.mean(data, axis=0)
            else:
                gray = data[0]

            if self.enable_color_hist and data.shape[0] == 3:
                for i, channel in enumerate(["r", "g", "b"]):
                    hist = np.histogram(data[i], bins=16, range=(0, 1))[0]
                    hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
                    features[f"color_hist_{channel}"] = hist

            if self.enable_edge:
                dx = np.abs(np.diff(gray, axis=0))
                dy = np.abs(np.diff(gray, axis=1))
                edge_magnitude = np.mean(dx) + np.mean(dy)
                features["edge_magnitude"] = np.array([edge_magnitude], dtype=np.float32)

                edge_hist = np.histogram(dx.flatten(), bins=8, range=(0, 1))[0]
                edge_hist = edge_hist.astype(np.float32) / (edge_hist.sum() + 1e-8)
                features["edge_hist"] = edge_hist

            features["brightness"] = np.array([np.mean(gray)], dtype=np.float32)
            features["contrast"] = np.array([np.std(gray)], dtype=np.float32)
            features["saturation"] = np.array([np.std(data.flatten())], dtype=np.float32)

            if data.shape[-2] >= 32:
                downsampled = self._downsample_image(data)
                features["downsampled"] = downsampled.flatten().astype(np.float32)

        return features

    def _downsample_image(self, data: np.ndarray, target_size: int = 16) -> np.ndarray:
        """下采样图像。"""
        h, w = data.shape[-2:]
        if h <= target_size and w <= target_size:
            return data

        scale_h = target_size / h
        scale_w = target_size / w
        scale = min(scale_h, scale_w)

        new_h = int(h * scale)
        new_w = int(w * scale)

        result = np.zeros((data.shape[0], new_h, new_w), dtype=np.float32)
        for c in range(data.shape[0]):
            for i in range(new_h):
                for j in range(new_w):
                    orig_i = int(i / scale)
                    orig_j = int(j / scale)
                    result[c, i, j] = data[c, min(orig_i, h - 1), min(orig_j, w - 1)]

        return result

    def _extract_audio_features(self, frame: StandardizedFrame) -> Dict[str, np.ndarray]:
        """提取音频特征。"""
        features = {}
        data = frame.data.cpu().numpy()

        flat_data = data.flatten()

        features["rms_energy"] = np.array([np.sqrt(np.mean(flat_data**2))], dtype=np.float32)
        features["zero_crossing_rate"] = np.array([
            np.mean(np.abs(np.diff(np.sign(flat_data))))
        ], dtype=np.float32)
        features["spectral_centroid"] = np.array([self._compute_spectral_centroid(flat_data)], dtype=np.float32)

        if self.enable_mfcc:
            mfcc = self._compute_mfcc(flat_data, n_mfcc=13)
            features["mfcc"] = mfcc.astype(np.float32)

        spectral_bandwidth = self._compute_spectral_bandwidth(flat_data)
        features["spectral_bandwidth"] = np.array([spectral_bandwidth], dtype=np.float32)

        return features

    def _compute_spectral_centroid(self, data: np.ndarray) -> float:
        """计算频谱质心。"""
        fft_result = np.fft.fft(data)
        magnitudes = np.abs(fft_result)[:len(fft_result) // 2]
        frequencies = np.fft.fftfreq(len(data))[:len(magnitudes)]

        if magnitudes.sum() < 1e-8:
            return 0.0
        return float(np.sum(frequencies * magnitudes) / magnitudes.sum())

    def _compute_spectral_bandwidth(self, data: np.ndarray) -> float:
        """计算频谱带宽。"""
        fft_result = np.fft.fft(data)
        magnitudes = np.abs(fft_result)[:len(fft_result) // 2]
        frequencies = np.fft.fftfreq(len(data))[:len(magnitudes)]

        if magnitudes.sum() < 1e-8:
            return 0.0

        centroid = np.sum(frequencies * magnitudes) / magnitudes.sum()
        variance = np.sum(magnitudes * (frequencies - centroid) ** 2) / magnitudes.sum()
        return float(np.sqrt(variance))

    def _compute_mfcc(self, data: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """计算 MFCC 特征。"""
        n_fft = max(512, 2 ** (int(np.log2(len(data))) + 1))
        n_mels = 40

        fft_result = np.fft.fft(data, n=n_fft)
        magnitudes = np.abs(fft_result)[:n_fft // 2]

        mel_filterbank = self._create_mel_filterbank(n_fft // 2, n_mels)
        mel_spectrum = np.dot(magnitudes, mel_filterbank.T)

        log_mel = np.log(mel_spectrum + 1e-8)

        dct_matrix = self._create_dct_matrix(n_mels, n_mfcc)
        mfcc = np.dot(log_mel, dct_matrix.T)

        return mfcc[:n_mfcc]

    def _create_mel_filterbank(self, n_fft: int, n_mels: int) -> np.ndarray:
        """创建 Mel 滤波器组。"""
        filterbank = np.zeros((n_mels, n_fft))
        mel_low = 0
        mel_high = 2595 * np.log10(1 + (n_fft / 2) / 700)

        for i in range(n_mels):
            mel_center = mel_low + (mel_high - mel_low) * (i + 0.5) / n_mels
            freq_center = 700 * (10 ** (mel_center / 2595) - 1)
            freq_left = 700 * (10 ** ((mel_center - 1) / 2595) - 1)
            freq_right = 700 * (10 ** ((mel_center + 1) / 2595) - 1)

            f_left = int(freq_left * n_fft / (n_fft / 2))
            f_center = int(freq_center * n_fft / (n_fft / 2))
            f_right = int(freq_right * n_fft / (n_fft / 2))

            if f_left < f_center:
                filterbank[i, f_left:f_center] = np.linspace(0, 1, f_center - f_left)
            if f_center < f_right:
                filterbank[i, f_center:f_right] = np.linspace(1, 0, f_right - f_center)

        return filterbank

    def _create_dct_matrix(self, n_mels: int, n_mfcc: int) -> np.ndarray:
        """创建 DCT 矩阵。"""
        dct = np.zeros((n_mfcc, n_mels))
        for i in range(n_mfcc):
            for j in range(n_mels):
                dct[i, j] = np.cos(np.pi * i * (2 * j + 1) / (2 * n_mels))
        return dct

    def _extract_touch_features(self, frame: StandardizedFrame) -> Dict[str, np.ndarray]:
        """提取触觉特征。"""
        features = {}
        data = frame.data.cpu().numpy()

        flat_data = data.flatten()

        features["mean"] = np.array([np.mean(flat_data)], dtype=np.float32)
        features["std"] = np.array([np.std(flat_data)], dtype=np.float32)
        features["min"] = np.array([np.min(flat_data)], dtype=np.float32)
        features["max"] = np.array([np.max(flat_data)], dtype=np.float32)
        features["skewness"] = np.array([self._compute_skewness(flat_data)], dtype=np.float32)
        features["kurtosis"] = np.array([self._compute_kurtosis(flat_data)], dtype=np.float32)

        if len(flat_data) >= 32:
            fft_result = np.fft.fft(flat_data)
            magnitudes = np.abs(fft_result)[:len(fft_result) // 2]
            features["fft_magnitude"] = magnitudes[:16].astype(np.float32)

        return features

    def _compute_skewness(self, data: np.ndarray) -> float:
        """计算偏度。"""
        mean = np.mean(data)
        std = np.std(data)
        if std < 1e-8:
            return 0.0
        return float(np.mean(((data - mean) / std) ** 3))

    def _compute_kurtosis(self, data: np.ndarray) -> float:
        """计算峰度。"""
        mean = np.mean(data)
        std = np.std(data)
        if std < 1e-8:
            return 0.0
        return float(np.mean(((data - mean) / std) ** 4))

    def _build_image_vector(self, features: Dict[str, np.ndarray]) -> torch.Tensor:
        """构建图像特征向量。"""
        vectors = []
        for key in ["color_hist_r", "color_hist_g", "color_hist_b", "edge_hist"]:
            if key in features:
                vectors.append(features[key])
        if "downsampled" in features:
            vectors.append(features["downsampled"][:64])

        if not vectors:
            return torch.zeros(self.image_feature_dim)

        concatenated = np.concatenate(vectors)
        if len(concatenated) < self.image_feature_dim:
            padded = np.zeros(self.image_feature_dim, dtype=np.float32)
            padded[:len(concatenated)] = concatenated
            concatenated = padded
        else:
            concatenated = concatenated[:self.image_feature_dim]

        return torch.from_numpy(concatenated).float()

    def _build_audio_vector(self, features: Dict[str, np.ndarray]) -> torch.Tensor:
        """构建音频特征向量。"""
        vectors = []
        for key in ["rms_energy", "zero_crossing_rate", "spectral_centroid", "spectral_bandwidth"]:
            if key in features:
                vectors.append(features[key])
        if "mfcc" in features:
            vectors.append(features["mfcc"])

        if not vectors:
            return torch.zeros(self.audio_feature_dim)

        concatenated = np.concatenate(vectors)
        if len(concatenated) < self.audio_feature_dim:
            padded = np.zeros(self.audio_feature_dim, dtype=np.float32)
            padded[:len(concatenated)] = concatenated
            concatenated = padded
        else:
            concatenated = concatenated[:self.audio_feature_dim]

        return torch.from_numpy(concatenated).float()

    def _build_touch_vector(self, features: Dict[str, np.ndarray]) -> torch.Tensor:
        """构建触觉特征向量。"""
        vectors = []
        for key in ["mean", "std", "min", "max", "skewness", "kurtosis"]:
            if key in features:
                vectors.append(features[key])
        if "fft_magnitude" in features:
            vectors.append(features["fft_magnitude"])

        if not vectors:
            return torch.zeros(self.touch_feature_dim)

        concatenated = np.concatenate(vectors)
        if len(concatenated) < self.touch_feature_dim:
            padded = np.zeros(self.touch_feature_dim, dtype=np.float32)
            padded[:len(concatenated)] = concatenated
            concatenated = padded
        else:
            concatenated = concatenated[:self.touch_feature_dim]

        return torch.from_numpy(concatenated).float()

    def _build_generic_vector(self, frame: StandardizedFrame) -> torch.Tensor:
        """构建通用特征向量。"""
        data = frame.data.cpu().numpy()
        flat = data.flatten()[:64]
        vec = np.zeros(64, dtype=np.float32)
        vec[:len(flat)] = flat
        return torch.from_numpy(vec).float()


__all__ = ["FeatureExtractor"]
