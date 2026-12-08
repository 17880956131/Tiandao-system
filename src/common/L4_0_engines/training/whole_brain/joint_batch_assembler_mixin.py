# -*- coding: utf-8 -*-
"""
[P249] JointBatchAssemblerMixin — 真实数据装配链路（全脑统一训练图数据源对接）

背景
----
P239-P248 已把 15 区接入 `train_joint_step`，但验证全部使用**随机输入**
（JEPA 随机目标不可预测 → P246 诊断：数据问题非机制问题）。真实数据
管道层（RealtimeTrainingData + _VideoBatchStream + VideoMultimodalLoader）
已存在，但其输出为**语义键**（text/vision/audio/touch），与统一训练图
的**张量键**（input_ids/image_flat/mel_spectrogram/visual_obs/...）未对接。

P249：构建**装配适配层**——把真实数据（语料文本 / 真实图片 / 真实 wav）
装配成 `train_joint_step` 的共享多模态 batch，跑通"真实数据 → 15 区
联合训练"链路。

[P249 修复] 视频多模态同源接入：`data/movies` 有视频时，`assemble_joint_batch`
先把视频解复用为**同一时间窗对齐**的三模态（视觉帧序列 / 音频波形 / ASR 文本），
分别交给视觉（videos/image_flat/visual_obs...）、听觉（mel_spectrogram/audio_flat...）、
语言（input_ids）编码器在**同一联合批次**中训练；视频不可用 → 回退图片/音频池（L8）。
（此前 videos 为 np.roll 合成伪视频、音频取自 wav 池、文本取自语料，三模态不同源。）

P145/P168 合规：
  - 不建独立模块：作为 WholeBrainTrainingEngine 的 Mixin 接入（引擎扩展点）
  - 不建独立训练器/验证脚本：仅装配数据，训练仍走 train_joint_step

契约（输出键与 train_joint_step 共享多模态 batch 对齐）：
  input_ids        (1,L≤64)       真实文本 BPE token（优先视频 ASR）
  image_flat       (B,3,64,64)    真实图片/视频中帧
  videos           (B,4,3,64,64)  真实视频同窗帧序列（无视频 → 合成伪视频回退）
  visual_obs       (B,512)        图片全局统计特征（时序观测）
  visual_obs_next  (B,512)        同窗末帧统计（真实后继；无视频 → 扰动帧）
  mel_spectrogram  (B,80,40)      真实 wav/视频音轨 → AudioEncoder._waveform_to_mel
  audio_flat       (B,64)         mel 降维
  state/target     (B,64)         visual_obs / visual_obs_next 切片
  cognitive_input  (B,128)        visual_obs 切片
  action           (B,64)         相邻帧差分（下一状态预测）
  spike_output     (B,32,64)      mel 片段堆叠（听觉尖峰输入）
  cnn_output       (B,256)        mel 前段（卷积尖峰输入）
  touch_flat       (B,32)         亮度梯度派生（触觉统计模拟，_simulated 标注）

L8 纪律：真实源不可用 → 结构化合成（渐变图/正弦波，非纯随机），
来源标注 _simulated=True。
"""

from __future__ import annotations
import hashlib

import logging
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class JointBatchAssemblerMixin:
    """真实数据装配 — 全脑统一训练图的数据源适配层（引擎 Mixin）"""

    # 懒加载缓存
    _asm_image_pool: Optional[List[str]] = None
    _asm_wav_pool: Optional[List[str]] = None
    _asm_rtd = None
    _asm_audio_encoder = None
    _asm_vstream = None
    _asm_vstream_ready = False

    # ── 数据池 ──

    def _asm_project_root(self) -> str:
        # 本文件 src/common/L4_0_engines/training/whole_brain/ → 向上 6 级到项目根
        return os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))))))

    def _asm_scan_images(self) -> List[str]:
        """真实图片池：datasets/**/*.{png,jpg,jpeg,bmp}（递归）
        [P868] 扩展：原仅扫 datasets/*/processed/images（apple 10 张），
        漏掉 datasets/video/*/frames（电影帧 60 张）、multimodal/vision、
        apple/raw——全递归扫描让真实图片全部进入训练池。
        """
        if self._asm_image_pool is not None:
            return self._asm_image_pool
        pool: List[str] = []
        base = os.path.join(self._asm_project_root(), "data", "datasets")
        if os.path.isdir(base):
            for root, _, files in os.walk(base):
                for f in sorted(files):
                    if f.lower().endswith(
                            (".png", ".jpg", ".jpeg", ".bmp")):
                        pool.append(os.path.join(root, f))
        self._asm_image_pool = pool
        if not pool:
            logger.warning("P249 装配: 无真实图片池（datasets 下无图片）")
        return pool

    def _asm_scan_wavs(self) -> List[str]:
        """真实音频池：data/datasets/audio/** + data/audio/**/*.wav（递归）
        [P868] 扩展：原仅扫 data/audio（空），612 个 wav 实际在
        data/datasets/audio/**（ser/speaker/prosody_intent/情绪六类）——
        双基路径扫描让真实音频进入训练池。
        """
        if self._asm_wav_pool is not None:
            return self._asm_wav_pool
        pool: List[str] = []
        _roots = [
            os.path.join(self._asm_project_root(), "data", "datasets", "audio"),
            os.path.join(self._asm_project_root(), "data", "audio"),
        ]
        for base in _roots:
            if os.path.isdir(base):
                for root, _, files in os.walk(base):
                    for f in sorted(files):
                        if f.lower().endswith(".wav"):
                            pool.append(os.path.join(root, f))
        self._asm_wav_pool = pool
        if not pool:
            logger.warning("P249 装配: 无真实音频池（data/datasets/audio 为空）")
        return pool

    # ── 真实数据读取 ──

    def _asm_visual_features(self, img: np.ndarray) -> np.ndarray:
        """[P261] 512 维多尺度视觉统计特征（消除零填充）。

        此前 visual_obs 仅 9 维真实信号、其余 503 维零填充 → 依赖
        visual_obs[:, 64:192] 的 cognitive_input 全零 → 认知矩阵吃零
        输入、recon_loss≈0（机制空转）。本函数以多尺度统计填充：
          全局 9 + 4×4 分块均值/方差 96 + 亮度直方图 8 + 通道相关 3
          + 边缘响应 12 + 纹理梯度 3 + 色度直方图 8 + 时序调制 3 = 142
        维真实信号，其余维保持 0（契约长度 512，越界 pad 由调用方处理）。
        """
        g_mean = img.mean(axis=(1, 2))                                  # 3
        g_std = img.std(axis=(1, 2))                                    # 3
        g_grad = np.abs(np.diff(img.mean(axis=2))).mean(axis=1)         # 3
        feats = [g_mean, g_std, g_grad]
        # 4×4 分块均值 + 分块方差（16 块 × 3 通道 × 2 = 96）
        for _r in range(4):
            for _c in range(4):
                _blk = img[:, _r * 16:(_r + 1) * 16, _c * 16:(_c + 1) * 16]
                feats.append(_blk.mean(axis=(1, 2)))
                feats.append(_blk.std(axis=(1, 2)))
        # 亮度直方图 8 bins（Y = 0.299R + 0.587G + 0.114B）
        _y = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
        _h, _ = np.histogram(_y, bins=8, range=(0.0, 1.0), density=True)
        feats.append(_h.astype(np.float32))
        # 通道相关性 3（corr(R,G) / corr(G,B) / corr(R,B)）
        _rg = np.corrcoef(img[0].ravel(), img[1].ravel())[0, 1]
        _gb = np.corrcoef(img[1].ravel(), img[2].ravel())[0, 1]
        _rb = np.corrcoef(img[0].ravel(), img[2].ravel())[0, 1]
        feats.append(np.nan_to_num(
            np.array([_rg, _gb, _rb], dtype=np.float32)))
        # 边缘响应：水平/垂直 + 半分辨率粗尺度（2 尺度 × 2 方向 × 3 通道）
        feats.append(np.abs(np.diff(img, axis=2)).mean(axis=(1, 2)))     # 3
        feats.append(np.abs(np.diff(img, axis=1)).mean(axis=(1, 2)))     # 3
        _lo = img[:, ::2, ::2]
        feats.append(np.abs(np.diff(_lo, axis=2)).mean(axis=(1, 2)))     # 3
        feats.append(np.abs(np.diff(_lo, axis=1)).mean(axis=(1, 2)))     # 3
        # 纹理梯度（环形差分幅度，粗粒度表面粗糙度）
        feats.append(np.sqrt((img - np.roll(img, 1, axis=2)) ** 2
                             ).mean(axis=(1, 2)))                        # 3
        # 色度直方图 Cb 4 + Cr 4（R-B / G-B 色差分布）
        _cb = img[2] - img[0]
        _cr = img[1] - img[0]
        _hb, _ = np.histogram(_cb, bins=4, range=(-1.0, 1.0), density=True)
        _hr, _ = np.histogram(_cr, bins=4, range=(-1.0, 1.0), density=True)
        feats.append(_hb.astype(np.float32))
        feats.append(_hr.astype(np.float32))
        # 时序调制（帧内相移差分，为 obs_n 时序预测提供锚点）
        feats.append(np.abs(img - np.roll(img, 1, axis=1)).mean(
            axis=(1, 2)))                                                # 3
        _cat = np.concatenate(feats).astype(np.float32)
        return _cat[:512]  # 契约 512 维（实际 142 维信号，其余由调用方 pad）

    def _asm_load_image(self) -> np.ndarray:
        """真实图片 → (3,64,64) float32 [0,1]；无池 → 结构化渐变图（合成）
        [P259] 数据质量护栏：纯色占位图（std≈0，无纹理信息，触觉/视觉
        特征全零）自动丢弃并回退结构化正弦合成图；坏图路径记入
        _asm_bad_images，避免每步重读重判。"""
        pool = self._asm_scan_images()
        if pool:
            try:
                from PIL import Image
                # 坏图集合（纯色占位）→ 不再从池中读取
                if not hasattr(self, "_asm_bad_images"):
                    self._asm_bad_images = set()
                if not hasattr(self, "_asm_img_cache"):
                    self._asm_img_cache = {}
                cands = [p for p in pool if p not in self._asm_bad_images]
                if cands:
                    p = random.choice(cands)
                    # [P253] 内容级缓存：路径 → (3,64,64)
                    if p in self._asm_img_cache:
                        return self._asm_img_cache[p]
                    img = Image.open(p).convert("RGB").resize((64, 64))
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    arr = arr.transpose(2, 0, 1)
                    # [P259] 无纹理判据：相邻差分恒 0（大色块占位图，
                    #   std 可能很大但无任何纹理信息）→ 丢弃回退合成
                    _dh = float(np.abs(np.diff(arr, axis=2)).max())
                    _dw = float(np.abs(np.diff(arr, axis=1)).max())
                    if _dh < 1e-6 and _dw < 1e-6:
                        self._asm_bad_images.add(p)
                        logger.warning(
                            "P259 图片池 %s 为无纹理占位图，已丢弃（回退合成）",
                            os.path.basename(p))
                    else:
                        self._asm_img_cache[p] = arr
                        return arr
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("P249 装配: 图片读取失败(降级合成): %s", e)
        # 结构化合成（渐变 + 条带，有语义非纯随机）
        # [P259] 非整数频率 + 相位偏移：整数周期正弦的行列梯度
        #   均值各元素全等（触觉零均值后退化为 0、无脉冲）→ 破坏对称
        y = np.linspace(0, 1, 64, dtype=np.float32)
        x = np.linspace(0, 1, 64, dtype=np.float32)
        gx, gy = np.meshgrid(x, y)
        r = 0.5 + 0.5 * np.sin(2 * np.pi * gx * 1.3 + 0.7)
        g = 0.5 + 0.5 * np.cos(2 * np.pi * gy * 1.7 + 0.3)
        b = 0.5 + 0.5 * np.sin(2 * np.pi * (1.7 * gx + 0.9 * gy))
        return np.stack([r, g, b], axis=0)

    def _asm_load_wav(self) -> np.ndarray:
        """真实 wav → 单声道 float32 [-1,1]（16k 重采样由 encoder 内部处理）；
        无池 → 合成正弦波（有语义）"""
        pool = self._asm_scan_wavs()
        if pool:
            try:
                from scipy.io import wavfile
                p = random.choice(pool)
                # [P253] 内容级缓存：路径 → 单声道波形，避免每步 scipy 重读
                if not hasattr(self, "_asm_wav_cache"):
                    self._asm_wav_cache = {}
                if p in self._asm_wav_cache:
                    return self._asm_wav_cache[p]
                sr, data = wavfile.read(p)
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
                if data.size > 16000 * 2:
                    data = data[: 16000 * 2]
                data = data.astype(np.float32)
                self._asm_wav_cache[p] = data
                return data
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("P249 装配: wav 读取失败(降级合成): %s", e)
        t = np.linspace(0, 1, 16000, dtype=np.float32)
        return 0.5 * np.sin(2 * np.pi * 220 * t) + \
            0.25 * np.sin(2 * np.pi * 440 * t)

    def _asm_get_audio_encoder(self):
        if self._asm_audio_encoder is None:
            from common.L4_1_models.sensory.variants.audio_models import (
                AudioEncoder)
            self._asm_audio_encoder = AudioEncoder()
        return self._asm_audio_encoder

    def _asm_wav_to_mel(self, waveform: np.ndarray) -> np.ndarray:
        """波形 → mel (80,T) numpy；失败 → 结构化 mel（合成）"""
        try:
            # [P253] 内容级缓存：波形哈希 → mel，避免每步 torch 计算
            if not hasattr(self, "_asm_mel_cache"):
                self._asm_mel_cache = {}
            _key = hashlib.md5(
                np.ascontiguousarray(waveform).tobytes()).hexdigest()
            if _key in self._asm_mel_cache:
                return self._asm_mel_cache[_key]
            enc = self._asm_get_audio_encoder()
            mel = enc._waveform_to_mel(waveform)
            mel = np.asarray(mel.detach().numpy(), dtype=np.float32)
            self._asm_mel_cache[_key] = mel
            return mel
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("P249 装配: wav→mel 失败(降级合成): %s", e)
            mel = np.zeros((80, 40), dtype=np.float32)
            for i in range(80):
                mel[i] = 0.4 + 0.3 * np.sin(
                    np.linspace(0, 3, 40) + i * 0.1)
            return mel

    # ── 真实硬件数据探针（P256：摄像头/麦克风/触摸接入，失败回退）──

    def _asm_probe_hardware(self) -> None:
        """一次性探测摄像头/麦克风/触摸屏，结果缓存（失败不影响训练）"""
        if getattr(self, "_asm_hw_probed", False):
            return
        self._asm_hw_probed = True
        self._asm_has_camera = False
        self._asm_has_mic = False
        self._asm_has_touch = False
        # [P277 真实优先] 摄像头多摄轮询探测（本机常见 0/1/2/3，任一可用即注册）
        self._asm_cameras: list = []
        try:
            # [P690-6] 探测不再直连 CAP_DSHOW：主进程自行打开本地摄像头会与
            #   UnifiedHardwarePool 拉流线程 + xpu_inference_worker 形成三方争用；
            #   387MB 完整 MINIDUMP 的异常线程栈实锤崩溃落在
            #   cv2.pyd → quartz.dll / mfksproxy.dll（DSHOW KS proxy）→
            #   ntdll 堆校验（0xC0000374 @ ntdll+0x112FC5）。
            #   改探 UnifiedSensorPool 已推的真实帧 topic。
            self._asm_cameras = list(
                range(len(self._asm_pool_camera_frames(4))))
            self._asm_has_camera = bool(self._asm_cameras)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P256 摄像头探测失败: %s", _e)
        # 麦克风（存在可用输入设备即视为可用）
        try:
            import sounddevice as _sd
            _devs = _sd.query_devices()
            self._asm_has_mic = bool(_devs) and any(
                _d.get("max_input_channels", 0) > 0 for _d in _devs)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P256 麦克风探测失败: %s", _e)
        # 触摸屏（Windows SM_MAXIMUMTOUCHES=95）
        try:
            import ctypes
            self._asm_has_touch = bool(
                ctypes.windll.user32.GetSystemMetrics(95) > 0)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("_asm_probe_hardware 执行失败: %s", e)
            self._asm_has_touch = False
        logger.info("P256 硬件探测: camera=%s mic=%s touch=%s",
                    self._asm_has_camera, self._asm_has_mic,
                    self._asm_has_touch)

    def _asm_pool_camera_frames(self, max_n: int = 3) -> list:
        """[P690-6] 从 UnifiedSensorPool 取真实摄像头帧（BGR ndarray）。

        本 mixin 不再自己打开 DSHOW/本地摄像头。真实帧唯一来源是
        UnifiedHardwarePool 的拉流线程 push 到 camera/rgb（第0路）与
        camera/rgb/{idx}（第1路起）——与训练侧 trainer_acquisition_mixin
        既有消费口径一致。池无帧返回空列表，调用方保留图片池真实帧。
        """
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool)
            _pool = UnifiedSensorPool.get_instance()
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P690 池句柄获取失败: %s", _e)
            return []
        _out = []
        _topics = ["camera/rgb"] + [
            "camera/rgb/%d" % _i for _i in range(1, max_n + 1)]
        for _t in _topics:
            try:
                _sf = _pool.get_latest(_t)
            except Exception as e:  # noqa: BLE001 — 单 topic 失败跳过
                logger.warning("_asm_pool_camera_frames 执行失败: %s", e)
                _sf = None
            _d = getattr(_sf, "data", None) if _sf is not None else None
            if _d is None or getattr(_d, "ndim", 0) != 3:
                continue
            _out.append(_d)
            if len(_out) >= max_n:
                break
        return _out

    def _asm_real_camera_frame(self) -> Optional[np.ndarray]:
        """[P277 真实优先] 真实摄像头帧 → (3,64,64)；取自池，无帧返回
        None（调用方保留图片池真实帧，不降级合成）"""
        for _f in self._asm_pool_camera_frames(1):
            try:
                import cv2
                _f = cv2.resize(_f, (64, 64))
                _f = cv2.cvtColor(_f, cv2.COLOR_BGR2RGB)
                return np.asarray(_f, dtype=np.float32).transpose(
                    2, 0, 1) / 255.0
            except Exception as _e:  # noqa: BLE001 — L8
                logger.debug("P256 摄像头取帧失败: %s", _e)
                continue
        return None

    def _asm_multi_camera_frame(self) -> Optional[np.ndarray]:
        """[P278 多视角] 多摄同开取帧 → 拼接监控画面 (3,64,64)；
        取自池，可用摄 <2 返回 None（调用方保留图片池真实帧）"""
        try:
            import cv2
            _frames = []
            for _f in self._asm_pool_camera_frames(3):
                try:
                    _frames.append(cv2.resize(_f, (96, 72)))
                except Exception as e:  # noqa: BLE001 — 单帧尺寸异常跳过
                    logger.warning("_asm_multi_camera_frame 执行失败: %s", e)
                    continue
            if len(_frames) < 2:
                return None
            _wall = np.hstack(_frames)
            _wall = cv2.resize(_wall, (64, 64))
            _wall = cv2.cvtColor(_wall, cv2.COLOR_BGR2RGB)
            return np.asarray(_wall, dtype=np.float32).transpose(
                2, 0, 1) / 255.0
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P278 多视角取帧失败: %s", _e)
            return None

    def _asm_multi_view_tensor(self, n_views: int = 3
                              ) -> Optional[np.ndarray]:
        """[P279-3] 多摄独立帧 → (N,3,64,64) 堆叠（各视角独立，非拼接）；
        取自池，可用摄 <2 返回 None"""
        try:
            import cv2
            _frames = []
            for _f in self._asm_pool_camera_frames(n_views):
                try:
                    _f = cv2.resize(_f, (64, 64))
                    _f = cv2.cvtColor(_f, cv2.COLOR_BGR2RGB)
                    _frames.append(np.asarray(
                        _f, dtype=np.float32).transpose(2, 0, 1) / 255.0)
                except Exception as e:  # noqa: BLE001 — 单帧尺寸异常跳过
                    logger.warning("_asm_multi_view_tensor 执行失败: %s", e)
                    continue
            if len(_frames) < 2:
                return None
            return np.stack(_frames)  # (N,3,64,64)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P279 多视角独立帧失败: %s", _e)
            return None

    def _asm_real_mic_waveform(self) -> Optional[np.ndarray]:
        """[P279 多麦混合] 多真实麦克风并行采集 → 加权混合
        0.4s@16k 单声道 float32 [-1,1]；失败降级默认设备/None"""
        try:
            import sounddevice as _sd
            _sr = 16000
            _n = int(0.4 * _sr)
            # 多麦设备选择：输入通道>0，排除混音/扬声器输入
            _devs = _sd.query_devices()
            _mics = []
            for _i, _d in enumerate(_devs):
                _n0 = str(_d.get("name", ""))
                if _d.get("max_input_channels", 0) > 0 and \
                        "混音" not in _n0 and \
                        "扬声器" not in _n0 and \
                        "output" not in _n0.lower():
                    _mics.append(_i)
            if not _mics:
                return self._asm_real_mic_default(_sr, _n)
            _pick = _mics[:3]
            _wavs = []
            for _i in _pick:
                try:
                    _w = _sd.rec(_n, samplerate=_sr, channels=1,
                                 dtype="float32", device=_i)
                    _sd.wait()
                    _wavs.append(np.asarray(_w).reshape(-1))
                except Exception as e:  # noqa: BLE001 — 单麦失败跳过
                    logger.warning("_asm_real_mic_waveform 执行失败: %s", e)
                    continue
            if not _wavs:
                return self._asm_real_mic_default(_sr, _n)
            # [P285] 延迟对齐波束成形（delay-and-sum）：互相关时延估计 →
            # 相位对齐 → 加权求和（目标方向相干增强、噪声平均抑制）
            return self._asm_delay_align_beamform(_wavs, _n).astype(
                np.float32)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P256 麦克风采集失败: %s", _e)
            return None

    def _asm_delay_align_beamform(self, _wavs: list,
                                  _n: int) -> np.ndarray:
        """[P285] 多麦延迟对齐波束成形：以麦0为参考，互相关估计各麦
        相对延迟，移位对齐后按 0.5/0.3/0.2 加权求和——目标方向信号
        相干增强、非相干噪声平均抑制（真实声源分离工程基础）。
        单麦退化：原样返回（等长截断/填充）。
        """
        if len(_wavs) == 1:
            _w = _wavs[0]
            return (_w[:_n] if _w.size >= _n
                    else np.pad(_w, (0, _n - _w.size))).astype(np.float32)
        _ref = _wavs[0]
        _aligned = [_ref]
        for _w in _wavs[1:]:
            _c = np.correlate(_ref, _w, "full")
            _lag = int(np.argmax(np.abs(_c))) - len(_ref) + 1
            _out = np.zeros_like(_ref)
            if _lag >= 0:
                _src = _w[_lag:_lag + _ref.size]
                _out[:_src.size] = _src
            else:
                _src = _w[:_ref.size + _lag]
                _out[-_src.size:] = _src
            _aligned.append(_out)
        _mix = np.zeros(_ref.size, dtype=np.float32)
        _wgt = [0.5, 0.3, 0.2][:len(_aligned)]
        for _a, _g in zip(_aligned, _wgt):
            _mix += _a * _g
        return _mix

    def _asm_real_mic_default(self, _sr: int, _n: int) -> Optional[np.ndarray]:
        """[P279] 降级：默认输入设备单麦采集"""
        try:
            import sounddevice as _sd
            _wav = _sd.rec(_n, samplerate=_sr, channels=1, dtype="float32")
            _sd.wait()
            _wav = np.asarray(_wav).reshape(-1)
            if _wav.size == 0:
                return None
            return _wav.astype(np.float32)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P256 麦克风采集失败(默认): %s", _e)
            return None

    # ── 真实文本 ──

    def _asm_real_texts(self, n: int = 2) -> List[str]:
        """真实语料（RealtimeTrainingData.corpus_batch_multi）；无 → 内置"""
        try:
            if self._asm_rtd is None:
                from common.L4_0_engines.cognitive.realtime_training_data import (
                    RealtimeTrainingData)
                self._asm_rtd = RealtimeTrainingData()
            cb = self._asm_rtd.corpus_batch_multi(n=n, min_len=8)
            if cb and cb.get("texts"):
                return [t for t in cb["texts"] if t]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("P249 装配: 语料源不可用(降级内置): %s", e)
        return ["森林里住着一只聪明的狐狸，它每天都要穿过小溪去觅食。",
                "清晨的阳光洒在湖面上，波光粼粼，鸟儿在枝头歌唱。"]

    # ── 真实视频多模态源（P249 修复：视频自带图像/音频/文字 → 对应模态编码器）──

    def _asm_video_stream(self):
        """懒加载真实视频窗口流（configs/services/training/realtime_training_data.yaml 驱动）。

        复用感知侧 `_VideoBatchStream`（按 config 扫描 path/*.{mp4,...} + loop），
        保证装配层与感知层**同源同窗**。无视频/加载失败 → None（回退图片/音频池，L8 不阻塞训练）。
        """
        if self._asm_vstream_ready:
            return self._asm_vstream
        self._asm_vstream_ready = True
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import (
                _VideoBatchStream, _load_config)
            cfg = (_load_config() or {}).get("video", {}) or {}
            if not bool(cfg.get("enabled", True)):
                return None
            stream = _VideoBatchStream(cfg, self._asm_project_root())
            if not stream._videos:
                logger.warning("P249 装配: 视频源为空(path=%s) → 回退图片/音频池",
                               cfg.get("path"))
                return None
            self._asm_vstream = stream
            logger.info("P249 装配: 视频多模态源就绪 → %d 个文件",
                        len(stream._videos))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("P249 装配: 视频源初始化失败(回退): %s", e)
        return self._asm_vstream

    @staticmethod
    def _asm_prep_video_frame(raw: np.ndarray) -> np.ndarray:
        """BGR HWC uint8 → (3,64,64) float32[0,1]（与图片池同空间同尺度）"""
        import cv2
        f = cv2.resize(raw, (64, 64))
        if f.ndim == 3 and f.shape[2] >= 3:
            f = cv2.cvtColor(f[..., :3], cv2.COLOR_BGR2RGB)
        f = np.asarray(f, dtype=np.float32) / 255.0
        return f.transpose(2, 0, 1)

    def _asm_video_window(self, seq_len: int = 4) -> Optional[Dict[str, Any]]:
        """取下一个真实视频时间窗 → 同步 {frames, audio, text}（同窗口对齐）。

        视频本身即多模态源（图像 + 音频 + 文字）：本方法把**同一时间窗**的视觉帧序列、
        音频波形、ASR 文本一次性取出，供装配层分别交给视觉/听觉/语言编码器训练
        （同一空间、时序对齐）。视频耗尽/不可用 → None（回退池）。
        """
        stream = self._asm_video_stream()
        if stream is None:
            return None
        try:
            batch = stream.next()
            if not batch:
                return None
            meta = batch.get("_metadata") or {}
            t0 = float(meta.get("t0", 0.0))
            t1 = float(meta.get("t1", 0.0))
            loader = getattr(stream, "_loader", None)
            frames: List[np.ndarray] = []
            if loader is not None and hasattr(loader, "_window_frames"):
                raw = loader._window_frames(t0, t1)
                if raw:
                    # 均匀抽 seq_len 帧（保留真实时序运动，非合成平移）
                    ids = np.linspace(0, len(raw) - 1,
                                      seq_len).round().astype(int)
                    frames = [self._asm_prep_video_frame(raw[i]) for i in ids]
            if not frames:
                v = batch.get("vision")
                if v is not None:
                    _f = self._asm_prep_video_frame(v)
                    frames = [_f] * seq_len
            audio = batch.get("audio")
            audio = (None if audio is None else
                     np.asarray(audio, dtype=np.float32).ravel())
            return {"frames": frames, "audio": audio,
                    "text": batch.get("text"), "t0": t0, "t1": t1}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("P249 装配: 视频窗口取用失败(回退): %s", e)
            return None

    # ── 装配入口 ──

    def _asm_apply_content_gate(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """[P616 激活] 对装配好的真实 batch 做内容级数据门校验。

        此前 content_data_gate 的判定函数零调用（死代码）。本方法在
        assemble_joint_batch 返回前统一校验三模态，把无信息样本拦截并
        计数，结果写入 batch["_content_gate"]；配置化开关，异常不阻断。

        口径说明：视觉用 visual_obs 特征范数（feature_norm 次判据），
        语言用 input_ids 元素数；音频取 mel 均方根作为声能近似
        （mel 近零必无有效声能；与波形 rms 阈值口径不同，仅用于近零拦截）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            gate_cfg = load_yaml_config("content_data_gate") or {}
            if not bool(gate_cfg.get("enabled", True)):
                batch["_content_gate"] = {"enforced": False}
                return batch
            from common.L4_0_engines.training.whole_brain.content_data_gate import (
                evaluate_vision, evaluate_audio, evaluate_language)

            verdicts: Dict[str, Dict[str, Any]] = {}
            vo = batch.get("visual_obs")
            if vo is not None and torch.is_tensor(vo):
                fnorm = float(vo.norm().item())
                verdicts["vision"] = evaluate_vision([], feature_norm=fnorm)
            mel = batch.get("mel_spectrogram")
            if mel is not None and torch.is_tensor(mel):
                mel_rms = float(torch.sqrt(
                    torch.mean(mel.float() ** 2)).item())
                verdicts["audio"] = evaluate_audio(rms=mel_rms)
            ids = batch.get("input_ids")
            if ids is not None and torch.is_tensor(ids):
                verdicts["language"] = evaluate_language(
                    char_count=int(ids.numel()))

            qualified = {k: bool(v.get("qualified"))
                         for k, v in verdicts.items()}
            dropped = [k for k, ok in qualified.items() if not ok]
            batch["_content_gate"] = {
                "enforced": True,
                "qualified": qualified,
                "dropped": dropped,
                "reasons": {k: v.get("reason")
                            for k, v in verdicts.items()},
            }
            if dropped:
                self._asm_gate_dropped = int(
                    getattr(self, "_asm_gate_dropped", 0)) + len(dropped)
                logger.info("[P616] 内容门拦截无信息模态: %s", dropped)
            return batch
        except Exception as e:  # noqa: BLE001 — L8 不阻断
            logger.debug("[P616] 内容门校验异常(不阻断): %s", e)
            batch["_content_gate"] = {"enforced": False,
                                      "error": str(e)[:80]}
            return batch

    def assemble_joint_batch(self, image_size: int = 64) -> Dict[str, Any]:
        """真实数据 → 共享多模态 batch（train_joint_step 契约）"""
        B = 2
        # [P277 真实优先] 用户拍板：真实传感器为优先级，虚拟传感器层为次一级。
        # 默认 asm_use_real_sensors=True 探测并使用真实摄像头/麦克风帧；
        # 真实设备不可用时静默回退图片池/合成（L8 降级，训练不中断）。
        _real = bool(getattr(self, "asm_use_real_sensors", True))
        if _real:
            self._asm_probe_hardware()
        # [P249 修复] 真实视频窗口：图像/音频/文字同源同步（每样本一窗）
        _vwins = [self._asm_video_window() for _ in range(B)]
        _video_used = any(v is not None for v in _vwins)
        # 文本：优先视频窗口 ASR（视频自带文字模态）；无 → 语料/内置
        _vtext = None
        for _vw in _vwins:
            _t = (_vw or {}).get("text")
            if _t and not str(_t).startswith("[视频窗"):
                _vtext = str(_t)
                break
        if _vtext is None:
            for _vw in _vwins:
                _t = (_vw or {}).get("text")
                if _t:
                    _vtext = str(_t)
                    break
        # 文本
        texts = [_vtext] if _vtext else self._asm_real_texts(n=1)
        tok = None
        input_ids = None
        try:
            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
            import json
            vdir = os.path.join(self._asm_project_root(),
                                "data", "vocab", "qwen_bpe")
            tok = QwenBPE(
                json.load(open(os.path.join(vdir, "vocab.json"),
                                encoding="utf-8")),
                [l for l in json.load(open(os.path.join(vdir, "merges.json"),
                                           encoding="utf-8"))],
                bos_id=0, eos_id=0)
            ids = tok.encode(texts[0])[:64]
            input_ids = torch.tensor([ids])
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("P249 装配: tokenize 失败(降级): %s", e)
        if input_ids is None:
            input_ids = torch.tensor([[0, 1, 2, 3]])

        # 图像（真实帧 + 相邻帧对）；image_flat 契约 = 平铺 (B, 3*H*W)
        imgs = []
        obs_list = []
        obs_next_list = []
        vid_frames = []   # [P251] 伪视频：每样本 T 帧已知扰动序列
        for _bi in range(B):
            _vw = _vwins[_bi]
            _vf = (_vw or {}).get("frames") or []
            if _vf:
                # [P249 修复] 真实视频帧序列（同一时间窗，真实时序运动）
                _seq = _vf
                img = _vf[len(_vf) // 2]       # 窗内中帧 → 视觉观测
                nxt = _vf[-1]                  # 窗内末帧 → 下一观测（真实后继）
            else:
                img = self._asm_load_image()   # (3,64,64)
                if _real and getattr(self, "_asm_has_camera", False):
                    # [P278 多视角] 多摄拼接监控画面优先 → 单摄回退
                    _multi = self._asm_multi_camera_frame()
                    if _multi is not None:
                        img = _multi
                    else:
                        _cam = self._asm_real_camera_frame()
                        if _cam is not None:
                            img = _cam
                # [P278 多视角] 真实多摄帧序列（监控视角时序）；无多摄时
                # [P251] 伪视频帧序列回退（平移累积 + 亮度扰动）
                _seq = [img]
                if _real and getattr(self, "_asm_has_camera", False):
                    _f2 = self._asm_multi_camera_frame()
                    if _f2 is not None:
                        _f3 = self._asm_multi_camera_frame()
                        _seq = ([img] + [f for f in (_f2, _f3) if f is not None]
                                + [img])[:4]
                if len(_seq) < 4:
                    _cur = img
                    for _t in range(1, 4):
                        _cur = np.roll(_cur, _t, axis=2) * (
                            1.0 + 0.04 * _t * np.random.randn())
                        _cur = np.clip(_cur, 0, 1).astype(np.float32)
                        _seq.append(_cur)
                    _seq = _seq[:4]
                # 相邻帧：亮度扰动 + 微小几何平移（时序关联，可预测）
                nxt = np.roll(img, 1, axis=1) * (1.0 + 0.05 *
                                                 np.random.randn())
                nxt = np.clip(nxt, 0, 1).astype(np.float32)
            imgs.append(img)
            vid_frames.append(np.stack(_seq))
            obs = self._asm_visual_features(img)
            obs_n = self._asm_visual_features(nxt)
            obs_list.append(np.pad(obs, (0, 512 - obs.size)))
            obs_next_list.append(np.pad(obs_n, (0, 512 - obs_n.size)))

        image_flat = torch.from_numpy(np.stack(imgs)).reshape(
            B, 3 * 64 * 64).float()
        videos = torch.from_numpy(np.stack(vid_frames)).float()  # (B,4,3,64,64)
        visual_obs = torch.from_numpy(np.stack(obs_list)).float()
        visual_obs_next = torch.from_numpy(np.stack(obs_next_list)).float()

        # 音频（真实 wav → mel）
        mels = []
        for _bi in range(B):
            _vw = _vwins[_bi]
            _vwav = (_vw or {}).get("audio")
            if _vwav is not None and _vwav.size:
                # [P249 修复] 真实视频同窗音频 → 听觉编码器
                wav = _vwav
            else:
                wav = self._asm_load_wav()
                if _real and getattr(self, "_asm_has_mic", False):
                    _mic = self._asm_real_mic_waveform()
                    if _mic is not None:
                        wav = _mic
            mel = self._asm_wav_to_mel(wav)       # (80,T)
            T = mel.shape[1]
            if T > 40:
                start = max(0, (T - 40) // 2)
                mel = mel[:, start:start + 40]
            elif T < 40:
                pad = np.zeros((80, 40 - T), dtype=np.float32)
                mel = np.concatenate([mel, pad], axis=1)
            mels.append(mel)
        mel_spectrogram = torch.from_numpy(np.stack(mels)).float()  # (B,80,40)
        audio_flat = mel_spectrogram.mean(dim=1)[:, :64]            # (B,64)

        # 衍生键（真实派生，非纯随机）
        state = visual_obs[:, :64]
        target = visual_obs_next[:, :64]
        cognitive_input = visual_obs[:, 64:192]
        action = (visual_obs_next[:, :64] - visual_obs[:, :64])
        spike_output = mel_spectrogram.permute(0, 2, 1)[:, :32, :64].float()
        cnn_output = mel_spectrogram.reshape(B, -1)[:, :256]
        if cnn_output.shape[1] < 256:
            cnn_output = torch.cat([
                cnn_output,
                torch.zeros(B, 256 - cnn_output.shape[1])], dim=1)
        # [P259] 触觉尺度校正：亮度梯度差分量级 ~1e-3，远低于触觉
        #   IF 编码器发放阈值（TouchSpikeTrain threshold=1.2）→ 永不发放、
        #   spike_rate=0。修复：
        #   1) 双方向梯度(H+W)度量表面纹理（单方向对水平渐变恒 0）；
        #   2) 零均值化（负值维度不发放，仅强正值累积超阈值 → 稀疏发放，
        #      率可控向 target_rate=0.1 收敛，避免全发放无信息）；
        #   3) 峰值归一化到 1.5 > 阈值 1.2（真实触摸数据接入时同尺度约定）。
        _img_t = torch.from_numpy(np.stack(imgs)).float()  # (B,C,H,W)
        touch_flat = (torch.abs(torch.diff(_img_t, dim=2)).mean(dim=(1, 2))
                      + torch.abs(torch.diff(_img_t, dim=3)).mean(dim=(1, 3)))
        touch_flat = touch_flat[:, :32].float()
        touch_flat = touch_flat - touch_flat.mean(dim=1, keepdim=True)
        _tf_max = touch_flat.abs().max()
        if float(_tf_max) > 1e-9:
            touch_flat = touch_flat / _tf_max * 1.5

        # [P279-3] 多视角独立帧键（融合编码器消费；真实优先）
        multi_view = None
        if _real and getattr(self, "_asm_has_camera", False):
            _mv = self._asm_multi_view_tensor()
            if _mv is not None:
                multi_view = torch.from_numpy(_mv).unsqueeze(0).float()

        # [P256] 来源标注：真实硬件 > 物理池/视频 > 合成；触摸屏存在时标 real
        _hw = _real and (getattr(self, "_asm_has_camera", False) or
                         getattr(self, "_asm_has_mic", False))
        _has_pool = bool(self._asm_scan_images() or self._asm_scan_wavs())
        _src = "real_hardware" if _hw else (
            "physical" if (_video_used or _has_pool) else "synthetic")
        _sim = not _hw and not (_video_used or _has_pool)
        _touch_real = _real and getattr(self, "_asm_has_touch", False)

        # [P512 波段感知] WiFi CSI 特征（真实优先：WiFiCsiSensorAdapter 文件源→Widar3；
        #   不可用时仿真降级，保证 batch 契约键 wifi_csi 恒存在，训练不中断）
        wifi_csi = None
        try:
            from common.L3_0_base.base.sensory.sensor_adapter import WiFiCsiSensorAdapter
            _wifi = WiFiCsiSensorAdapter()
            _csi = _wifi.read()
            if _csi is not None and getattr(_csi, "size", 0) > 0:
                _csi_np = np.asarray(_csi, dtype=np.float32).reshape(1, -1)
                if _csi_np.shape[1] < 64:
                    _csi_np = np.concatenate([
                        _csi_np,
                        np.zeros((1, 64 - _csi_np.shape[1]), dtype=np.float32)], axis=1)
                wifi_csi = torch.from_numpy(_csi_np[:, :64]).repeat(B, 1)
                self._asm_wifi_source = "real_file"  # 文件源（Widar3 真实 CSI）
        except Exception as _we:  # noqa: BLE001 — L8
            logger.debug("[P512] WiFi CSI 装配降级(仿真): %s", str(_we)[:80])
        if wifi_csi is None:
            wifi_csi = torch.randn(B, 64)
            self._asm_wifi_source = "synthetic"

        # [P715] labels：因果 LM 移位对齐（labels[:,t]=input_ids[:,t+1]，末位 -100 由
        # forward shift_logits[..., :-1] vs shift_labels[..., 1:] 丢弃）。
        # 此前批次缺 labels 键 → language 系 labels=None → CE loss=None → 主 loss 降级
        # tensor(0.0) 无梯度，仅 auxiliary gate_warmup 连到 2 个门控参数（2/173 根因）。
        labels = torch.cat([
            input_ids[:, 1:],
            torch.full((input_ids.shape[0], 1), -100, dtype=torch.long),
        ], dim=1) if input_ids is not None else None
        # [P715] spk_seq：3D 脉冲序列键（(B,T,32)，F=in_f=32 匹配 liquid_synapse）——
        # 此前批次无 3D 序列键 → liquid_synapse_temporal_integrator 恒走跳过路径（0/3 根因）。
        spk_seq = spike_output[:, :, :32]

        batch = {
            "multi_view": multi_view,
            "input_ids": input_ids,
            "labels": labels,
            "spk_seq": spk_seq,
            "image_flat": image_flat,
            "visual_obs": visual_obs,
            "visual_obs_next": visual_obs_next,
            "videos": videos,
            "mel_spectrogram": mel_spectrogram,
            "audio_flat": audio_flat,
            "state": state,
            "target": target,
            "cognitive_input": cognitive_input,
            "action": action,
            "spike_output": spike_output,
            "cnn_output": cnn_output,
            "touch_flat": touch_flat,
            "wifi_csi": wifi_csi,            # [P512] WiFi CSI 特征 (B,64) 波段感知
            "_wifi_source": getattr(self, "_asm_wifi_source", "synthetic"),
            "_source": _src,
            "_simulated": _sim,
            "_touch_real": _touch_real,
            "_video": bool(_video_used),
            "_kind": "real_assembly",
            # [§48] 来源可信度：真实硬件/物理池/视频文件 → real_external；
            # 合成降级 → untrusted（不可信，不冒充真实采集）。
            "provenance": "real_external" if not _sim else "untrusted",
        }
        return self._asm_apply_content_gate(batch)
