# -*- coding: utf-8 -*-
"""
视频时序知识 HUD — 视频帧序列 → 时序建模 → 语义提示注入（Phase 8-耦合-HUD-视频 补丁模块）

用户思想（2026-08-02）：
  模型"看视频"学习多模态视频知识——不只单帧识别（YOLO），还要从帧序列
  提取时序模式（运动/变化/动作），才是真正的"视频知识"。

设计（复用优先，禁止重造轮子）：
  1. 复用 ContinuousVideoUnderstanding（现成视频理解管道）：
     CNN 特征（mobilenet_v2）→ 光流 → LSTM/Transformer 时序建模
     → 希尔伯特意识空间概念排列（视频/运动/物体/场景/动作/变化 种子概念）
  2. summarize(media_path)：读视频 → 抽帧（frame_skip 降频）→ 时序建模
     → 意识空间 top 概念 + coherence/entropy → 文本摘要（HUD 提示）
  3. L8 优雅降级：管道初始化失败/视频读取失败 → None（感知路径不受影响）
  4. L13 激活报告：管道状态/处理帧数/摘要次数

接线（补丁方法论）：
  - perception_hud translate()：视频意图 + _media_path 为视频 → 调 summarize
    → _hud["video_hint"]
  - e2e_language_bridge hint_texts 加 video_hint
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any, Dict, Optional

from common.L1_0_definitions.brand import get_logger

logger = get_logger("video_knowledge")

# 默认配置
VIDEO_HINT_ENABLED = True
VIDEO_HINT_MAX_TEXT = 200     # 注入提示文本最大长度
VIDEO_HINT_MIN_INTERVAL_S = 10.0  # 两次视频摘要最小间隔（管道处理开销大）
VIDEO_MAX_FRAMES = 48         # 最多处理的帧数上限（控制耗时）

# [P103] 阶段演化分析（借鉴 NDMN：多阶段快照 → 阶段识别/演化预测，numpy 级）
STAGE_WINDOW = 8              # 阶段快照滑动窗口（帧）
STAGE_FLOW_STILL = 0.1        # flow 均值 < 此值 → 阶段"静止"
STAGE_FLOW_ACTIVE = 0.5       # flow 均值 ≥ 此值 → 阶段"剧烈"；之间 → "缓变"
STAGE_CHANGE_STABLE = 0.1     # 相邻快照归一化距离 < 此值 → 场景"稳定"
STAGE_CHANGE_SWITCH = 0.3     # ≥ 此值 → 场景"切换"；之间 → "缓变"
STAGE_SLOPE_FLAT = 0.02       # 趋势斜率 |slope| < 此值 → 趋势"平稳"

_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v", ".ts")


class VideoKnowledgeChannel:
    """视频时序知识 HUD — 帧序列 → 时序建模 → 视频语义提示"""

    _instance: Optional["VideoKnowledgeChannel"] = None

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._last_summary_at = 0.0
        self._summary_count = 0
        self._frames_processed = 0
        self._camera_frames = 0
        self._camera_flow_avg = 0.0
        self._camera_flow_n = 0
        self._camera_last_state: Dict[str, float] = {}
        self._stage_buffer = deque(maxlen=STAGE_WINDOW)  # [P103] 多阶段快照缓冲
        self._activation: Dict[str, Any] = {"ok": False, "error": "未初始化"}
        self._init()

    @classmethod
    def get_instance(cls) -> "VideoKnowledgeChannel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """动态激活（L8）：视频理解管道可用即激活（懒加载，失败降级）"""
        try:
            from common.L3_0_base.vision_core.continuous.video.understanding import (
                ContinuousVideoUnderstanding,
                VideoUnderstandingConfig,
            )
            cfg = VideoUnderstandingConfig(
                frame_skip=2, sequence_length=16,
                use_optical_flow=True, temporal_model="lstm",
            )
            self._pipeline = ContinuousVideoUnderstanding(config=cfg)
            self._activation = {
                "ok": True, "error": None,
                "pipeline": "CNN(mobilenet_v2)+光流+LSTM+意识空间",
                "enabled": VIDEO_HINT_ENABLED,
            }
            logger.info("视频时序知识 HUD 已激活（CNN+光流+LSTM+意识空间）")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._pipeline = None
            self._activation = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
                "enabled": VIDEO_HINT_ENABLED,
            }
            logger.warning("视频时序知识 HUD 激活失败(降级无视频摘要): %s", e)

    @staticmethod
    def _is_video(path: str) -> bool:
        return str(path).lower().endswith(_VIDEO_EXTS)

    # ── 视频 → 时序摘要 ──

    def summarize(self, media_path: str) -> Optional[str]:
        """视频文件 → 时序建模 → 语义摘要文本

        Returns:
            "视频内容：运动/物体/场景… 时序一致性X 熵Y" 或 None
        """
        if not VIDEO_HINT_ENABLED or self._pipeline is None:
            return None
        path = str(media_path or "").strip()
        if not path or not os.path.exists(path) or not self._is_video(path):
            return None
        now = time.time()
        if now - self._last_summary_at < VIDEO_HINT_MIN_INTERVAL_S:
            return None  # 节流
        try:
            import cv2
            import numpy as np
            cap = cv2.VideoCapture(path)
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                processed = 0
                # 均匀抽帧（最多 VIDEO_MAX_FRAMES），控制耗时
                step = max(1, total // VIDEO_MAX_FRAMES) if total else 1
                idx = 0
                while processed < VIDEO_MAX_FRAMES:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if idx % step == 0:
                        self._pipeline.process_frame(frame)  # BGR → 内部处理
                        processed += 1
                    idx += 1
            finally:
                cap.release()
            self._frames_processed += processed
            summary = self._build_summary()
            if not summary:
                return None
            self._last_summary_at = now
            self._summary_count += 1
            return summary
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("视频时序摘要失败(降级): %s", str(e)[:80])
            return None

    def _build_summary(self) -> Optional[str]:
        """从管道状态构建文本摘要（意识空间 top 概念 + 时序指标）"""
        try:
            space = self._pipeline._consciousness_space
            concepts = []
            if space is not None:
                # 概念名在 _basis（name→idx），权重 = _concept_weights tensor
                # 的 Born 概率 |ψ[idx]|²
                basis = getattr(space, "_basis", {}) or {}
                weights = space._concept_weights
                scored = []
                for name, idx in basis.items():
                    if idx < len(weights):
                        w = float(weights[idx].detach())
                        if w > 1e-3:
                            scored.append((name, w))
                scored.sort(key=lambda kv: kv[1], reverse=True)
                concepts = [name for name, _ in scored[:4]]
            if not concepts:
                return None
            stats = self._pipeline.get_stats()
            return ("视频内容：" + "/".join(concepts) +
                    f"（处理{stats.get('frames_processed', 0)}帧"
                    f"，意识空间概念排列）")[:VIDEO_HINT_MAX_TEXT]
        except Exception as e:
            logger.warning("_build_summary 执行失败: %s", e)
            return None

    # ── 摄像头真实帧 → 持续视频理解（P83） ──

    # [P103] 多阶段快照分析：阶段识别 + 演化趋势 + 场景变化率（numpy 级）
    # 借鉴 NDMN：滑动窗口状态快照 = "多阶段"，产出阶段/趋势/变化率，零新模型。
    def _stage_analysis(self) -> Optional[Dict[str, Any]]:
        try:
            import numpy as np
            buf = list(self._stage_buffer)
            if len(buf) < 2:
                return None
            flows = np.array([b["flow_magnitude"] for b in buf], dtype=np.float64)
            # 阶段识别（运动活跃度：flow 均值）
            flow_avg = float(flows.mean())
            if flow_avg < STAGE_FLOW_STILL:
                stage = "静止"
            elif flow_avg < STAGE_FLOW_ACTIVE:
                stage = "缓变"
            else:
                stage = "剧烈"
            # 场景变化率（相邻快照归一化欧氏距离**最大值**：稳定/缓变/切换）
            # 取 max 而非均值——场景切换是单次显著突变，均值会被零距离稀释
            dists = []
            for i in range(1, len(buf)):
                a = np.array([buf[i - 1]["flow_magnitude"],
                              buf[i - 1].get("coherence", 0.0),
                              buf[i - 1].get("entropy", 0.0)], dtype=np.float64)
                b = np.array([buf[i]["flow_magnitude"],
                              buf[i].get("coherence", 0.0),
                              buf[i].get("entropy", 0.0)], dtype=np.float64)
                d = float(np.linalg.norm(b - a) / max(np.linalg.norm(b), 1e-9))
                dists.append(d)
            change = float(max(dists)) if dists else 0.0
            if change < STAGE_CHANGE_STABLE:
                scene = "稳定"
            elif change < STAGE_CHANGE_SWITCH:
                scene = "缓变"
            else:
                scene = "切换"
            # 演化趋势（flow 最小二乘斜率 → 下一阶段方向）
            slope = 0.0
            if len(flows) >= 2 and float(flows.std()) > 1e-9:
                slope = float(np.polyfit(np.arange(len(flows)), flows, 1)[0])
            if abs(slope) < STAGE_SLOPE_FLAT:
                trend = "平稳"
            elif slope > 0:
                trend = "上升"
            else:
                trend = "下降"
            return {"stage": stage, "scene": scene, "change": round(change, 3),
                    "trend": trend, "slope": round(slope, 4),
                    "flow_avg": round(flow_avg, 3)}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_stage_analysis 执行失败: %s", e)
            return None

    def feed_camera_frame(self, frame: Any) -> Optional[Dict[str, float]]:
        """摄像头真实帧 → 视频理解管道（复用 process_frame）

        逐帧喂入 CNN+光流+LSTM+意识空间，返回本帧感知状态。
        L8：管道不可用/帧无效 → None（摄像头视频理解不阻塞其他通路）。

        Returns:
            {"flow_magnitude": float, "coherence": float, "entropy": float}
            或 None
        """
        if self._pipeline is None or frame is None:
            return None
        try:
            import numpy as np
            arr = np.asarray(frame)
            if arr.size == 0 or arr.ndim < 2:
                return None
            if arr.ndim == 2:  # 灰度 → BGR
                arr = np.stack([arr] * 3, axis=-1)
            # [P141-修复] 通道格式归一化：ToPILImage期望(H,W,C)，
            # 但摄像头帧可能是(C,H,W)（如torch张量转numpy、PIL错误转换），
            # 导致 "pic should not have > 4 channels. Got 1920 channels"。
            # 检测：ndim==3 且 第一维∈{1,3,4} 且 后两维>4 → 判定为(C,H,W)，转置为(H,W,C)
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[1] > 4 and arr.shape[2] > 4:
                arr = np.transpose(arr, (1, 2, 0))
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            r = self._pipeline.process_frame(arr)
            self._camera_frames += 1
            if not r:
                return None
            st = r.get("consciousness") or {}
            state = {
                "flow_magnitude": float(r.get("flow_magnitude", 0.0)),
                "coherence": float(st.get("coherence", 0.0)),
                "entropy": float(st.get("entropy", 0.0)),
            }
            # 滑动平均运动强度（评估"摄像头看到运动"）
            self._camera_flow_n += 1
            self._camera_flow_avg += (state["flow_magnitude"] - self._camera_flow_avg) / self._camera_flow_n
            self._camera_last_state = state
            self._stage_buffer.append(state)  # [P103] 多阶段快照缓冲
            return state
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("摄像头帧视频理解失败(降级): %s", str(e)[:80])
            return None

    def get_camera_summary(self) -> Optional[str]:
        """摄像头实时视频理解摘要（意识空间 top 概念）

        Returns:
            "摄像头理解：运动/变化/视频…" 或 None（无概念/管道不可用）
        """
        if self._pipeline is None:
            return None
        try:
            base = self._build_summary()
            if not base:
                return None
            st = self._camera_last_state
            flow = f" flow={st.get('flow_magnitude', 0.0):.2f}" if st else ""
            # [P103] 阶段演化分析（借鉴 NDMN）：阶段/场景/趋势/变化率
            stage_info = self._stage_analysis()
            stage_txt = ""
            if stage_info:
                stage_txt = (f"（阶段={stage_info['stage']}-{stage_info['scene']}"
                             f"，趋势={stage_info['trend']}"
                             f"，变化率={stage_info['change']}）")
            return ("摄像头理解：" + base.replace("视频内容：", "", 1) +
                    stage_txt + flow)[:VIDEO_HINT_MAX_TEXT]
        except Exception as e:
            logger.warning("get_camera_summary 执行失败: %s", e)
            return None

    def get_camera_status(self) -> Dict[str, Any]:
        """摄像头视频理解实时状态（L13 报告用）"""
        return {
            "ok": self._pipeline is not None and self._camera_frames > 0,
            "frames": self._camera_frames,
            "flow_avg": round(self._camera_flow_avg, 4),
            "last_state": dict(self._camera_last_state),
            "summary": self.get_camera_summary(),
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "VideoKnowledgeChannel (Phase 8-耦合-HUD-视频 / P83 摄像头流)",
            "activation": self._activation,
            "summary_count": self._summary_count,
            "frames_processed": self._frames_processed,
            "min_interval_s": VIDEO_HINT_MIN_INTERVAL_S,
            "camera": self.get_camera_status(),
        }


__all__ = ["VideoKnowledgeChannel", "VIDEO_HINT_ENABLED"]
