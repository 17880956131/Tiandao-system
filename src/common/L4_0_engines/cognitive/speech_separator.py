# -*- coding: utf-8 -*-
"""[P106] DSP 语音分离器（零训练，感知前处理组件）

鸡尾酒会问题前处理：单通道混合音频 → 频谱分析 → 估计说话人数 + 谐波分组
分离摘要（简化版，非完整 MossFormer 复刻）。DSP 级：基频（F0）检测 + 谐波
峰值分组，输出说话人数量与分离建议。配置驱动 + L8 降级（分离不可用 →
调用方 STT 直吃混合音零回归）。

生产口径：configs/model/cognitive/speech_separator.yaml enabled=false 默认关零回归。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("speech_separator")

# ── 默认配置（yaml 覆盖；缺失 → 本默认，L8） ──
DEFAULT_CFG: Dict[str, Any] = {
    "enabled": False,        # 默认关零回归（配置驱动）
    "min_freq": 80,          # F0 搜索下限（Hz，男声低至 ~80）
    "max_freq": 400,         # F0 搜索上限（Hz，女声/童声高至 ~400）
    "f0_threshold": 0.35,    # 归一化自相关 F0 峰值阈值（过低视为无语音）
    "speaker_merge_ratio": 0.85,  # F0 聚类合并阈值（相近基频归同一说话人）
    "hop_ms": 10,            # 分析帧步进（ms）
    "frame_ms": 40,          # 分析帧长（ms）
    "min_voice_frames": 3,   # 判定为有效说话人的最少语音帧数
}

_cfg_cache: Optional[Dict[str, Any]] = None


def _load_config() -> Dict[str, Any]:
    """读取 speech_separator.yaml（L8 缺失 → 默认配置）"""
    global _cfg_cache
    if _cfg_cache is not None:
        return _cfg_cache
    cfg = dict(DEFAULT_CFG)
    try:
        import os
        import yaml as _yaml
        p = ""
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            p = _get_cfg("speech_separator", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_config 执行失败: %s", e)
            p = ""
        if not p:
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            p = os.path.join(root, "configs", "speech_separator.yaml")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = _yaml.safe_load(f) or {}
            scfg = data.get("speech_separator", {}) or {}
            for k in DEFAULT_CFG:
                if k in scfg:
                    cfg[k] = scfg[k]
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("speech_separator 配置加载失败(用默认): %s", str(e)[:100])
    _cfg_cache = cfg
    return cfg


def reset_cache() -> None:
    """测试用：清空配置缓存"""
    global _cfg_cache
    _cfg_cache = None


def _to_mono_float(audio: Any, sample_rate: int) -> Optional[np.ndarray]:
    """转单声道 float32；无效输入 → None"""
    try:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)  # 多声道取均值
        arr = np.asarray(arr, dtype=np.float32).ravel()
        if arr.size == 0:
            return None
        # 峰值归一化（避免幅度差异影响 F0）
        peak = float(np.abs(arr).max())
        if peak < 1e-6:
            return None
        return arr / peak
    except Exception as e:  # noqa: BLE001
        logger.warning("_to_mono_float 执行失败: %s", e)
        return None


def _frame_f0(frame: np.ndarray, sample_rate: int,
              cfg: Dict[str, Any]) -> Optional[float]:
    """单帧主基频估计：FFT 频谱谐波分组法（DSP，numpy 级）

    语音是周期信号 → 频谱含基频 + 整数倍谐波峰。找满足"峰频率 ≈ k·F0"
    谐波关系的基频候选（多说话人各自有独立谐波序列），取谐波支持最多的 F0。
    """
    cands = _frame_f0s(frame, sample_rate, cfg, top_k=1)
    return cands[0][0] if cands else None

def _frame_f0s(frame: np.ndarray, sample_rate: int,
               cfg: Dict[str, Any], top_k: int = 3) -> list:
    """单帧基频多峰估计：FFT 频谱峰 → 谐波分组 → 候选 F0 列表

    混合音频（多说话人）频谱中有多组谐波序列（每组共享一个基频）——
    对每个频谱峰，向上找其整数倍频峰形成谐波链，谐波链数 ≈ 说话人数。
    """
    n = frame.size
    if n < 4:
        return []
    frame = frame - float(frame.mean())  # 去直流
    rms = float(np.sqrt(np.mean(frame ** 2)))
    if rms < 1e-4:
        return []
    # 幅度谱（加汉宁窗抑制频谱泄漏）
    win = np.hanning(n).astype(np.float64)
    spec = np.abs(np.fft.rfft(frame.astype(np.float64) * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    # 基频搜索范围 [min_freq, max_freq]
    f_min, f_max = float(cfg["min_freq"]), float(cfg["max_freq"])
    if f_max >= sample_rate / 2:
        f_max = float(sample_rate / 2) - 1.0
    # 频谱峰（局部极大，幅度超均值阈值）——全频段收集（谐波可达数 kHz）
    if spec.size < 3:
        return []
    th = float(np.mean(spec)) * 2.5  # 峰幅度阈值
    peaks_all = []
    for i in range(1, spec.size - 1):
        if spec[i] >= th and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]:
            peaks_all.append((float(spec[i]), float(freqs[i])))
    # 候选 F0：基频搜索范围内的频谱峰（含峰值幅度与全频峰列表）
    peaks = [(a, f) for a, f in peaks_all if f_min <= f <= f_max]
    if not peaks:
        return []
    # 谐波支持度：该候选 F0 的 2~6 倍频处是否有全频谱峰（允许 ±8% 容差）
    def _support(f0: float) -> int:
        s = 0
        for k in range(2, 7):
            target = f0 * k
            if target >= sample_rate / 2:
                break
            if any(abs(f - target) <= 0.08 * target for _, f in peaks_all):
                s += 1
        return s

    scored = [(float(a), f, _support(f)) for a, f in peaks]
    # 排序：谐波支持多的优先，其次峰强度
    scored.sort(key=lambda x: (x[2], x[0]), reverse=True)
    return [(round(f, 1), s, round(float(a), 6)) for a, f, s in scored[:top_k]]


def analyze(audio: Any, sample_rate: int = 16000) -> Dict[str, Any]:
    """DSP 语音分离分析：估计说话人数量 + 谐波分组摘要

    Args:
        audio: 单通道混合音频（float32 数组 / (n,) 或 (ch,n)）
        sample_rate: 采样率（Hz）

    Returns:
        {"ok": bool, "speaker_count": int|None, "f0s": [...],
         "summary": str|None, "reason": str|None}
      - 分离不可用/失败/静音 → {"ok": False, "reason": ...}（调用方降级）
      - 检测到语音 → {"ok": True, "speaker_count": N, "summary": "检测到 N 个说话人"}
    """
    cfg = _load_config()
    if not bool(cfg.get("enabled", False)):
        return {"ok": False, "reason": "分离器未启用（配置默认关）"}
    sig = _to_mono_float(audio, sample_rate)
    if sig is None:
        return {"ok": False, "reason": "音频无效或静音"}
    frame_len = max(16, int(sample_rate * cfg["frame_ms"] / 1000))
    hop = max(4, int(sample_rate * cfg["hop_ms"] / 1000))
    if sig.size < frame_len:
        return {"ok": False, "reason": "音频过短（<1 帧）"}
    # 分帧 + 多峰 F0 估计（每帧取 top-k 候选 + 谐波支持度，供说话人聚类）
    f0s: list = []  # [(f0, support, amp)]
    start = 0
    while start + frame_len <= sig.size:
        cands = _frame_f0s(sig[start:start + frame_len], sample_rate, cfg, top_k=3)
        f0s.extend(cands)
        start += hop
    if len(f0s) < cfg["min_voice_frames"]:
        return {"ok": False, "reason": "未检测到稳定语音（帧数不足）"}
    # 谐波支持度过滤：无整数倍频峰的孤立候选（谐波支持=0）是频谱伪峰/互调
    # 产物，不计入说话人（真语音必有谐波结构）——DSP 鲁棒性关键。
    f0s = [(f0, amp) for f0, s, amp in f0s if s >= 1]
    if len(f0s) < cfg["min_voice_frames"]:
        return {"ok": False, "reason": "未检测到稳定语音（无谐波结构）"}
    # 谐波归并聚类：候选 F0 中呈整数倍关系（f2 ≈ k·f1, k∈[2,5]）的并入同簇
    # （同一说话人的基频+谐波峰），否则为新说话人。容差 12% 覆盖 FFT 分辨率偏差。
    # **幅度判据**：真谐波峰幅度显著弱于基频（<50%）；若两候选幅度同量级
    # （>=50%），说明是独立说话人的基频（各自有谐波结构），不并入——防止
    # 把"恰好近整数倍"的第二说话人误判为谐波（V3 150+330 实锤：325 与 150
    # 呈 2.17 倍落入容差，但 325 是独立说话人基频非谐波）。
    merge_ratio = float(cfg["speaker_merge_ratio"])
    clusters: list = []

    def _harmonic_of(f0: float, other: float, amp_other: float,
                     amp_center: float) -> bool:
        """other 是否为 f0 的整数倍（2~5 倍，±12%）且幅度明显更弱（谐波特征）"""
        if amp_other >= 0.5 * max(amp_center, 1e-9):
            return False  # 幅度同量级 → 独立说话人基频，非谐波
        for k in range(2, 6):
            if abs(other - k * f0) <= 0.12 * k * f0:
                return True
        return False

    for f0, amp in sorted(f0s):
        placed = False
        for cl in clusters:
            center = cl["center"]  # 基频代表值（簇内最小 F0，不随谐波并入漂移）
            if _harmonic_of(center, f0, amp, cl["amp"]) \
                    or _harmonic_of(f0, center, cl["amp"], amp) \
                    or abs(f0 - center) <= merge_ratio * center:
                cl["f0s"].append(f0)
                cl["center"] = min(cl["center"], f0)  # 基频取最小值
                cl["amp"] = max(cl["amp"], amp)
                placed = True
                break
        if not placed:
            clusters.append({"center": float(f0), "f0s": [f0], "amp": amp})
    speaker_count = len(clusters)
    summary = (f"检测到 {speaker_count} 个说话人（基频聚类）"
               if speaker_count > 0 else None)
    return {
        "ok": True,
        "speaker_count": speaker_count,
        "f0s": [f0 for f0, _ in f0s],
        "clusters": [round(c["center"], 1) for c in clusters],
        "summary": summary,
    }


__all__ = ["analyze", "_load_config", "reset_cache"]
