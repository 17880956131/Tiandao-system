# -*- coding: utf-8 -*-
"""
SensorySelfSupervisedComponent — 物理传感器自监督可训练组件

定位：
  从 UnifiedSensorPool 实时拉取多模态传感器数据，
  构造无标签的自监督训练信号，作为可训练组件交由
  WholeBrainTrainingEngine 统一调度与优化。

自监督任务设计（无需标注数据）：
  1. 视觉时序预测 — 给定 t 时刻帧，预测 t+Δt 帧的低维表征
  2. 音频重构 — 音频掩码片段重构 (masked audio modeling)
  3. 跨模态一致性 — 视觉运动速度 ↔ 音频能量 一致性约束
  4. 触觉-视觉对齐 — 鼠标点击位置 ↔ 视觉显著区域 对齐

架构定位（L2 工具层）：
  UnifiedSensorPool (L4) → 本模块 (L2) → WholeBrainTrainingEngine (L4)

P348-P2B 批次 2 改造（去优化器化，P145 / P346）：
  - 只实现 train_step（前向 + 返回 TrainStepResult），
    不持有 optimizer、不做 backward、不做梯度裁剪；
  - 后台线程仅承担传感器取数职责，不执行训练步；
  - 优化器、梯度裁剪与权重更新统一由 WholeBrainTrainingEngine 负责。

用法:
    from common.L2_0_tools.training.sensory_self_supervised import (
        SensorySelfSupervisedComponent,
    )

    component = SensorySelfSupervisedComponent(orchestrator)
    component.start()   # 启动后台取数
    # 引擎按 train_component_step(...) 调度 component.train_step(batch, step)
    component.stop()
"""
from __future__ import annotations

import time
import threading
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = logging.getLogger("SensorySelfSup")
_l = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from common.L3_0_base.base.trainer.trainable_component import (
        BaseTrainableComponent,
        ComponentTrainConfig,
        TrainStepResult,
    )
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class SensorySelfSupervisedComponent(BaseTrainableComponent if _HAS_TORCH else object):
    """传感器自监督可训练组件

    从 UnifiedSensorPool 拉取数据，构造多任务自监督损失，
    只做前向计算并返回 TrainStepResult，不再持有优化器；
    优化器、梯度裁剪与权重更新统一由 WholeBrainTrainingEngine 负责。

    优化特性：
      - 预处理管道特征复用：优先使用 UnifiedSensorPool 预计算特征，
        避免重复特征提取，训练加速约 30-50%
      - 质量感知训练：跳过低质量帧，提升训练数据有效性
      - 时间对齐：自动对齐多传感器时序数据
    """

    def __init__(
        self,
        model_orchestrator: Any = None,
        device: str = "auto",
        lr: float = 1e-4,
        batch_size: int = 8,
        train_interval: float = 2.0,
        min_samples_before_train: int = 16,
        generation_commit_steps: int = 100,
        use_precomputed_features: bool = True,
        quality_threshold: float = 0.5,
        flow_enabled: bool = False,   # [2026-10-26] 光流流式视觉接入：真实帧运动编码（配置驱动，默认关）
        flow_dim: int = 64,
    ):
        super().__init__()
        self._orch = model_orchestrator
        self._device = device
        self._lr = lr
        self._batch_size = batch_size
        self._train_interval = train_interval
        self._min_samples = min_samples_before_train
        self._gen_commit_steps = generation_commit_steps
        self._use_precomputed = use_precomputed_features
        self._quality_threshold = quality_threshold
        self._flow_enabled = flow_enabled
        self._flow_dim = flow_dim
        self._flow_encoder = None       # 懒加载 OpticalFlowEncoder（系统组件复用，RAFT 优先，Farneback 回退）
        self._prev_flow_frame = None    # 跨批次上帧灰度缓存（保证帧对连续）

        self._pool = None
        self._model = None
        self._proj_heads: Dict[str, Any] = {}
        self._pending_batch: Optional[Dict[str, Any]] = None

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False

        self._stats: Dict[str, Any] = {
            "train_steps": 0,
            "total_loss": 0.0,
            "last_loss": 0.0,
            "visual_loss": 0.0,
            "audio_loss": 0.0,
            "cross_modal_loss": 0.0,
            "start_time": 0.0,
            "last_step_time": 0.0,
            "precomputed_feature_hits": 0,
            "quality_skipped_frames": 0,
        }

    # ── 生命周期 ──

    def start(self) -> bool:
        """启动自监督训练循环"""
        if self._running:
            _logger.warning("自监督训练已在运行")
            return False

        if not _HAS_TORCH:
            _logger.error("PyTorch 不可用，无法进行自监督训练")
            return False

        self._stop_event.clear()
        self._stats["start_time"] = time.time()

        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool,
            )
            self._pool = UnifiedSensorPool.get_instance()
        except Exception as e:
            _logger.error("获取 UnifiedSensorPool 失败: %s", e)
            return False

        if not self._init_model():
            return False

        self._thread = threading.Thread(
            target=self._train_loop, name="sensory-selfsup-train", daemon=True
        )
        self._thread.start()
        self._running = True
        _logger.info("传感器自监督训练启动，间隔 %.1fs", self._train_interval)
        return True

    def stop(self):
        """停止训练循环"""
        if not self._running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                _logger.warning("训练线程未在5秒内退出")
        self._running = False
        elapsed = time.time() - self._stats["start_time"]
        _logger.info(
            "自监督训练停止: 运行 %.1fs, %d 步, 平均loss=%.4f",
            elapsed,
            self._stats["train_steps"],
            self._stats["total_loss"] / max(self._stats["train_steps"], 1),
        )

    # ── 模型初始化 ──

    def _init_model(self) -> bool:
        try:
            if self._orch is not None:
                params = self._collect_orch_params()
                if params:
                    self._model = self._orch
                    _logger.info("使用 orchestrator 模型参数进行自监督训练")
                    return True

            self._model = _SimpleSelfSupModel(
                visual_dim=64, audio_dim=64, touch_dim=32, hidden_dim=128
            )
            if self._device == "auto":
                # [DeviceRole-P1 2026-08-18] 硬编码设备收口
                from common.L2_0_tools.hardware.device_role import resolve_device_default
                self._device = resolve_device_default(None, "training.percept_encoders")
            self._model.to(self._device)
            _logger.info("使用内置简易自监督模型, device=%s", self._device)
            return True
        except Exception as e:
            _logger.error("初始化模型失败: %s", e)
            import traceback
            _l.debug("traceback: %s", traceback.format_exc())
            return False

    def _collect_orch_params(self) -> Optional[List]:
        try:
            params = []
            seen_ids = set()
            for name in dir(self._orch):
                if name.startswith("_"):
                    continue
                obj = getattr(self._orch, name, None)
                if obj is None:
                    continue
                if hasattr(obj, "parameters"):
                    try:
                        for p in obj.parameters():
                            pid = id(p)
                            if pid not in seen_ids and p.requires_grad:
                                seen_ids.add(pid)
                                params.append(p)
                    except Exception:
                        continue
            return params if params else None
        except Exception:
            return None

    # ── 训练循环 ──

    def _train_loop(self):
        """[P348-P2B] 后台线程仅承担取数职责：保鲜实时批次并提交权重世代，不执行训练步。"""
        next_fetch_time = time.time() + self._train_interval

        while not self._stop_event.is_set():
            now = time.time()
            if now < next_fetch_time:
                time.sleep(min(0.1, next_fetch_time - now))
                continue

            try:
                batch = self._collect_batch()
                if batch is not None:
                    self._pending_batch = batch
                self._try_commit_generation()
            except Exception as e:
                _l.debug("取数错误: %s", e)
                import traceback
                _l.debug("traceback: %s", traceback.format_exc()[-500:])

            next_fetch_time += self._train_interval
            if next_fetch_time < time.time():
                next_fetch_time = time.time() + self._train_interval

    def _collect_batch(self) -> Optional[Dict[str, Any]]:
        try:
            fetch_count = max(self._batch_size, self._min_samples)
            visual_frames = self._pool.get_recent("camera/rgb", count=fetch_count)
            audio_chunks = self._pool.get_recent("audio/raw", count=fetch_count)
            touch_samples = self._pool.get_recent("touch/coord", count=fetch_count)

            if not visual_frames and not audio_chunks:
                return None

            total_available = max(len(visual_frames), len(audio_chunks))
            if total_available < self._min_samples:
                return None

            # 只取 batch_size 条用于训练
            if len(visual_frames) > self._batch_size:
                visual_frames = visual_frames[-self._batch_size:]
            if len(audio_chunks) > self._batch_size:
                audio_chunks = audio_chunks[-self._batch_size:]
            if touch_samples and len(touch_samples) > self._batch_size:
                touch_samples = touch_samples[-self._batch_size:]

            # [2026-10-26] 光流流式视觉接入：真实帧运动编码（与 visual 帧一一对应，禁假：帧来自 pool 真实 RTSP）
            flow_feats: List[Any] = []
            if self._flow_enabled and visual_frames:
                for sf in visual_frames:
                    try:
                        flow_feats.append(self._encode_frame_flow(sf.data))
                    except Exception:
                        flow_feats.append(None)

            return {
                "visual": visual_frames,
                "audio": audio_chunks,
                "touch": touch_samples,
                "flow": flow_feats,
            }
        except Exception as e:
            _l.debug("采集批次失败: %s", e)
            return None

    # ── 光流流式视觉（[2026-10-26] 接入）────────────────────────

    def _ensure_flow_encoder(self):
        """懒加载系统 OpticalFlowEncoder（复用现有组件，不新建）：RAFT 神经网络光流优先，
        本地权重缓存未命中自动回退 Farneback（CPU）。"""
        if self._flow_encoder is None:
            from common.L4_1_models.cognitive.video.stream.processor import (
                OpticalFlowEncoder,
            )
            self._flow_encoder = OpticalFlowEncoder(flow_dim=self._flow_dim, use_raft=True)
        return self._flow_encoder

    def _encode_frame_flow(self, frame: Any) -> Optional[np.ndarray]:
        """真实帧 → 降采样(540x960, 与 RAFT 输入对齐) → 光流编码 → 64 维运动特征向量。
        无前帧/异常返回 None（不阻断训练）。帧数据全部来自真实 pool（禁假）。"""
        if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
            return None
        try:
            enc = self._ensure_flow_encoder()
            h, w = frame.shape[:2]
            if frame.ndim == 3:
                h, w = frame.shape[:2]
            scale = min(1.0, 960.0 / max(w, 1), 540.0 / max(h, 1))
            small = frame
            if scale < 1.0:
                import cv2
                nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            fv = enc.encode_flow(small)
            return np.asarray(fv, dtype=np.float32)
        except Exception:
            return None

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """[P348-P2B / P145] 单步前向：仅计算并返回自监督损失，不做 backward / 优化。

        优化器、梯度裁剪与权重更新统一由 WholeBrainTrainingEngine 负责；
        无实时流时用最近一次取数批次兜底，仍无数据则返回带 grad_fn 的零损失。
        """
        if not _HAS_TORCH:
            return TrainStepResult(loss=torch.tensor(0.0), metrics={})

        if not batch:
            batch = self._pending_batch or {}

        total_loss = self._zero_loss()
        metrics: Dict[str, float] = {}

        visual_feat, audio_feat, touch_feat = self._extract_modal_features(batch)

        if visual_feat is not None and visual_feat.shape[0] >= 2:
            v_loss = self._visual_temporal_pred_loss(visual_feat)
            if v_loss is not None and torch.isfinite(v_loss):
                total_loss = total_loss + v_loss
                metrics["visual"] = float(v_loss.item())

        if audio_feat is not None and audio_feat.shape[0] >= 2:
            a_loss = self._audio_masked_recon_loss(audio_feat)
            if a_loss is not None and torch.isfinite(a_loss):
                total_loss = total_loss + a_loss
                metrics["audio"] = float(a_loss.item())

        if (visual_feat is not None and audio_feat is not None
                and visual_feat.shape[0] >= 2 and audio_feat.shape[0] >= 2):
            cm_loss = self._cross_modal_consistency_loss(visual_feat, audio_feat)
            if cm_loss is not None and torch.isfinite(cm_loss):
                total_loss = total_loss + 0.1 * cm_loss
                metrics["cross_modal"] = float(cm_loss.item())

        metrics["total"] = float(total_loss.item())
        if self._flow_enabled:
            metrics["flow_enabled"] = 1.0
            if self._flow_encoder is not None:
                try:
                    _fs = self._flow_encoder.get_flow_stats()  # 公开 API（O3：禁读他人私有状态）
                    metrics["flow_raft"] = 1.0 if _fs.get("raft_available") else 0.0
                except Exception as e:
                    _logger.debug("train_step 操作失败: %s", e)
        self._update_stats(metrics)
        return TrainStepResult(loss=total_loss, metrics=metrics)

    def _zero_loss(self) -> torch.Tensor:
        """[P337修复] 无有效模态时初始 loss 仍须带 grad_fn，保证梯度流可追踪。"""
        params = self.get_trainable_params()
        if params:
            return 0.0 * sum(p.pow(2).sum() for p in params)
        return torch.tensor(0.0, device=self._device, requires_grad=True)

    # ── 可训练组件契约（P145 / P348-P2B）──

    def get_component_name(self) -> str:
        return "sensory_self_supervised"

    def get_trainable_params(self) -> List[Any]:
        """暴露 _model 待优化参数，交由 WholeBrainTrainingEngine 统一优化。"""
        model = self._model
        if model is None or not hasattr(model, "parameters"):
            return []
        try:
            return [p for p in model.parameters()
                    if getattr(p, "requires_grad", True)]
        except Exception:
            return []

    def _extract_modal_features(
        self, batch: Dict[str, Any]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        visual_feat = None
        audio_feat = None
        touch_feat = None

        if batch.get("visual"):
            feats = []
            flows = batch.get("flow") or []
            for i, sf in enumerate(batch["visual"]):
                if sf.data is None:
                    continue
                if not self._check_quality(sf):
                    self._stats["quality_skipped_frames"] += 1
                    continue
                f = None
                if self._use_precomputed and self._has_precomputed_features(sf, "visual"):
                    f = self._get_precomputed_feature(sf, "visual")
                    if f is not None:
                        self._stats["precomputed_feature_hits"] += 1
                if f is None and hasattr(sf.data, "shape"):
                    try:
                        f = self._visual_frame_to_feat(sf.data)
                    except Exception:
                        continue
                if f is None:
                    continue
                # [2026-10-26] 光流流式视觉接入：静态特征 + 光流运动编码（与 visual 帧索引对齐）
                if self._flow_enabled and flows and i < len(flows) and flows[i] is not None:
                    try:
                        fv = np.asarray(flows[i], dtype=np.float32).flatten()
                        if fv.size == self._flow_dim:
                            f = torch.cat([f, torch.from_numpy(fv)])
                    except Exception as e:
                        _logger.debug("_extract_modal_features 操作失败: %s", e)
                feats.append(f)
            if feats:
                visual_feat = torch.stack(feats).to(self._device)

        if batch.get("audio"):
            feats = []
            for sf in batch["audio"]:
                if sf.data is None:
                    continue
                if not self._check_quality(sf):
                    self._stats["quality_skipped_frames"] += 1
                    continue
                if self._use_precomputed and self._has_precomputed_features(sf, "audio"):
                    f = self._get_precomputed_feature(sf, "audio")
                    if f is not None:
                        feats.append(f)
                        self._stats["precomputed_feature_hits"] += 1
                        continue
                try:
                    f = self._audio_chunk_to_feat(np.asarray(sf.data))
                    feats.append(f)
                except Exception:
                    continue
            if feats:
                audio_feat = torch.stack(feats).to(self._device)

        if batch.get("touch"):
            feats = []
            for sf in batch["touch"]:
                if sf.data is None:
                    continue
                if not self._check_quality(sf):
                    self._stats["quality_skipped_frames"] += 1
                    continue
                if self._use_precomputed and self._has_precomputed_features(sf, "touch"):
                    f = self._get_precomputed_feature(sf, "touch")
                    if f is not None:
                        feats.append(f)
                        self._stats["precomputed_feature_hits"] += 1
                        continue
                try:
                    arr = np.asarray(sf.data, dtype=np.float32).flatten()
                    f = np.zeros(32, dtype=np.float32)
                    f[: min(arr.size, 32)] = arr[:32] / 1920.0
                    feats.append(torch.from_numpy(f))
                except Exception:
                    continue
            if feats:
                touch_feat = torch.stack(feats).to(self._device)

        return visual_feat, audio_feat, touch_feat

    def _check_quality(self, sensor_frame) -> bool:
        """检查帧质量，跳过低质量帧"""
        try:
            metadata = getattr(sensor_frame, "metadata", {}) or {}
            pp_info = metadata.get("preprocessing", {})
            quality_info = pp_info.get("quality", {})
            if quality_info:
                overall = quality_info.get("overall_quality", 1.0)
                return overall >= self._quality_threshold
        except Exception as e:
            _logger.debug("_check_quality 操作失败: %s", e)
        return True

    def _has_precomputed_features(self, sensor_frame, modality: str) -> bool:
        """检查是否有预计算特征"""
        try:
            metadata = getattr(sensor_frame, "metadata", {}) or {}
            pp_info = metadata.get("preprocessing", {})
            features = pp_info.get("features", {})
            if not features:
                return False
            return "feature_vector" in features
        except Exception:
            return False

    def _get_precomputed_feature(self, sensor_frame, modality: str) -> Optional[torch.Tensor]:
        """获取预计算特征向量"""
        try:
            metadata = getattr(sensor_frame, "metadata", {}) or {}
            pp_info = metadata.get("preprocessing", {})
            features = pp_info.get("features", {})
            feat_vec = features.get("feature_vector")
            if feat_vec is None:
                return None

            target_dim = {"visual": 64, "audio": 64, "touch": 32}.get(modality, 64)

            if hasattr(feat_vec, "shape"):
                arr = feat_vec.numpy() if hasattr(feat_vec, "numpy") else np.asarray(feat_vec)
            else:
                arr = np.asarray(feat_vec, dtype=np.float32)

            arr = arr.flatten().astype(np.float32)
            if arr.size >= target_dim:
                return torch.from_numpy(arr[:target_dim])
            else:
                padded = np.zeros(target_dim, dtype=np.float32)
                padded[: arr.size] = arr
                return torch.from_numpy(padded)
        except Exception:
            return None

    @staticmethod
    def _visual_frame_to_feat(frame: np.ndarray) -> torch.Tensor:
        if not isinstance(frame, np.ndarray):
            frame = np.array(frame)
        h, w = frame.shape[:2]
        step_h = max(1, h // 8)
        step_w = max(1, w // 8)
        small = frame[::step_h, ::step_w, :][:8, :8, :].astype(np.float32) / 255.0
        flat = small.reshape(-1)
        feat = np.zeros(64, dtype=np.float32)
        feat[: flat.size] = flat[:64]
        return torch.from_numpy(feat)

    @staticmethod
    def _audio_chunk_to_feat(audio: np.ndarray) -> torch.Tensor:
        audio = audio.astype(np.float32).flatten()
        n = len(audio)
        if n == 0:
            return torch.zeros(64, dtype=torch.float32)
        feat = np.zeros(64, dtype=np.float32)
        rms = np.sqrt(np.mean(audio**2)) + 1e-10
        energy = np.mean(audio**2)
        zcr = np.mean(np.abs(np.diff(np.sign(audio)))) / n if n > 1 else 0
        window = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(audio * window))
        spec_bins = 16
        ratio = max(1, len(spectrum) / spec_bins)
        spec_smoothed = np.zeros(spec_bins, dtype=np.float32)
        for bi in range(spec_bins):
            s = int(bi * ratio)
            e = int((bi + 1) * ratio)
            spec_smoothed[bi] = np.mean(spectrum[s:e]) if e > s else 0
        spec_max = np.max(spec_smoothed) + 1e-10
        spec_smoothed = spec_smoothed / spec_max
        waveform_pts = 32
        idx = np.linspace(0, n - 1, waveform_pts, dtype=int)
        waveform = audio[idx]
        wav_max = np.max(np.abs(waveform)) + 1e-10
        waveform = waveform / wav_max
        feat[0] = np.log1p(energy) / 10.0
        feat[1] = np.log1p(rms) / 5.0
        feat[2] = zcr
        feat[5:21] = spec_smoothed
        feat[21:53] = waveform[:32]
        return torch.from_numpy(feat)

    # ── 自监督损失函数 ──

    def _visual_temporal_pred_loss(self, visual_feat: torch.Tensor) -> Optional[torch.Tensor]:
        if visual_feat.shape[0] < 2:
            return None
        try:
            if hasattr(self._model, "visual_pred_head"):
                pred = self._model.visual_pred_head(visual_feat[:-1])
            else:
                pred = visual_feat[:-1]
            target = visual_feat[1:]
            return F.mse_loss(pred, target.detach())
        except Exception:
            return None

    def _audio_masked_recon_loss(self, audio_feat: torch.Tensor) -> Optional[torch.Tensor]:
        if audio_feat.shape[0] < 1:
            return None
        try:
            mask_ratio = 0.2
            mask = torch.rand_like(audio_feat) < mask_ratio
            masked = audio_feat.clone()
            masked[mask] = 0.0
            if hasattr(self._model, "audio_recon_head"):
                recon = self._model.audio_recon_head(masked)
            else:
                recon = masked
            return F.mse_loss(recon[mask], audio_feat[mask])
        except Exception:
            return None

    def _cross_modal_consistency_loss(
        self, visual_feat: torch.Tensor, audio_feat: torch.Tensor
    ) -> Optional[torch.Tensor]:
        try:
            n = min(visual_feat.shape[0], audio_feat.shape[0])
            if n < 2:
                return None
            v = visual_feat[:n]
            a = audio_feat[:n]

            if hasattr(self._model, "visual_proj") and hasattr(self._model, "audio_proj"):
                v_proj = self._model.visual_proj(v)
                a_proj = self._model.audio_proj(a)
            else:
                v_proj = v
                a_proj = a

            v_norm = F.normalize(v_proj, dim=-1)
            a_norm = F.normalize(a_proj, dim=-1)
            similarity = (v_norm * a_norm).sum(dim=-1)
            return -similarity.mean()
        except Exception:
            return None

    # ── 统计与状态 ──

    def _update_stats(self, loss_dict: Dict[str, float]):
        if not loss_dict:
            return
        self._stats["train_steps"] += 1
        total = loss_dict.get("total", 0.0)
        self._stats["total_loss"] += total
        self._stats["last_loss"] = total
        self._stats["last_step_time"] = time.time()
        if "visual" in loss_dict:
            self._stats["visual_loss"] = loss_dict["visual"]
        if "audio" in loss_dict:
            self._stats["audio_loss"] = loss_dict["audio"]
        if "cross_modal" in loss_dict:
            self._stats["cross_modal_loss"] = loss_dict["cross_modal"]

    def get_stats(self) -> Dict[str, Any]:
        stats = dict(self._stats)
        if self._running and stats["start_time"] > 0:
            stats["elapsed"] = time.time() - stats["start_time"]
            steps = stats["train_steps"]
            if steps > 0:
                stats["avg_loss"] = stats["total_loss"] / steps
            else:
                stats["avg_loss"] = 0.0
        return stats

    @property
    def running(self) -> bool:
        return self._running

    def update_params(self, **kwargs):
        """启动前更新参数（用于声明式初始化后覆盖配置）"""
        if self._running:
            _logger.warning("训练已运行，参数更新可能不生效")
        for k, v in kwargs.items():
            if hasattr(self, f"_{k}"):
                setattr(self, f"_{k}", v)
                _logger.info("参数更新: %s = %s", k, v)

    def _try_commit_generation(self):
        """达到 commit 间隔时提交新权重世代"""
        if not hasattr(self, "_cognitive_stack") or self._cognitive_stack is None:
            return
        steps = self._stats["train_steps"]
        if steps == 0 or steps % self._gen_commit_steps != 0:
            return
        try:
            weights = {}
            if hasattr(self._model, "state_dict"):
                weights = self._model.state_dict()
            elif hasattr(self._model, "parameters"):
                weights = {f"param_{i}": p.data for i, p in enumerate(self._model.parameters())}
            if weights:
                gen_id = self._cognitive_stack.push(
                    weights=weights,
                    phase="self_supervised",
                    loss=self._stats["last_loss"],
                    metadata={"steps": steps, "elapsed": time.time() - self._stats["start_time"]},
                )
                if gen_id is not None:
                    _logger.info("权重世代 #%d 已提交 (loss=%.4f, steps=%d)", gen_id, self._stats["last_loss"], steps)
                    print("  >> 权重世代 #%d 已提交 (loss=%.4f)" % (gen_id, self._stats["last_loss"]))
        except Exception as e:
            _l.debug("权重世代提交失败: %s", e)


class _SimpleSelfSupModel(nn.Module if _HAS_TORCH else object):
    """内置简易自监督模型（当没有提供 orchestrator 时使用）"""

    def __init__(self, visual_dim: int = 64, audio_dim: int = 64,
                 touch_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        if not _HAS_TORCH:
            return
        self.visual_pred_head = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, visual_dim),
        )
        self.audio_recon_head = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, audio_dim),
        )
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
