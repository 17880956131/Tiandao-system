# -*- coding: utf-8 -*-
"""感知-认知桥接 — 将持续感知引擎的ULS数据接入认知意识矩阵

功能：
1. 从持续感知引擎获取最新ULS表示
2. 转换为numpy数组
3. 调用认知意识矩阵update方法
4. 标记感知来源（external/self）
5. 支持事件驱动的认知唤醒

P321: 系统侧感知 → 模型侧认知
"""
from __future__ import annotations

import inspect
import logging
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

_logger = logging.getLogger("PerceptionCognitiveBridge")


class PerceptionCognitiveBridge:
    """感知-认知桥接器

    将持续感知引擎的多模态ULS数据接入认知意识矩阵
    """

    def __init__(
        self,
        cognitive_matrix: Any,
        perception_engine=None,
        update_interval: float = 0.1,  # 更新间隔（秒）
        residual_weight: float = 0.2,
    ):
        """初始化感知-认知桥接器

        Args:
            cognitive_matrix: 认知意识矩阵实例
            perception_engine: 持续感知引擎实例（可选，后续设置）
            update_interval: 更新间隔
            residual_weight: 残差权重
        """
        self.cognitive_matrix = cognitive_matrix
        self.perception_engine = perception_engine
        self.update_interval = update_interval
        self.residual_weight = residual_weight
        # [P348-P1B] 目标认知矩阵 update 接口形态（L3 sensory_input / L4 visual_feat）
        self._matrix_api = self._detect_matrix_api(cognitive_matrix)

        # 统计
        self.stats = {
            "total_updates": 0,
            "vision_updates": 0,
            "audio_updates": 0,
            "event_wakeups": 0,
            "start_time": None,
        }

        # 线程控制
        self._running = False
        self._thread = None
        self._lock = threading.Lock()
        self._warned_error = False  # [P348-P1B] 写入失败一次性告警标志

        _logger.info(
            "感知-认知桥接器初始化: interval=%.2fs, residual=%.2f, matrix_api=%s",
            update_interval, residual_weight, self._matrix_api)

    def set_perception_engine(self, perception_engine):
        """设置持续感知引擎"""
        self.perception_engine = perception_engine
        _logger.info("持续感知引擎已接入桥接器")

    @staticmethod
    def _detect_matrix_api(cognitive_matrix) -> str:
        """探测目标认知矩阵的 update 输入契约

        [P348-P1B] 认知层存在两套同名 update：
          - L3 CognitiveConsciousnessMatrix: update(sensory_input, ...)
          - L4 CognitiveMatrixCore:          update(visual_feat, ...)
        桥接器按目标真实签名分发，避免关键字被 L4 的 **kwargs 静默吞掉。
        """
        try:
            params = inspect.signature(cognitive_matrix.update).parameters
        except (TypeError, ValueError):
            return "visual_feat"
        return "sensory_input" if "sensory_input" in params else "visual_feat"

    def _push_sensory(self, sensory_input: np.ndarray) -> None:
        """按目标契约将感知向量标准化送入认知矩阵

        [P348-P1B] 感知输出 → 认知输入的标准化入口（视觉/听觉共用）。
        """
        if self._matrix_api == "sensory_input":
            self.cognitive_matrix.update(
                sensory_input=sensory_input,
                residual=True,
                residual_weight=self.residual_weight,
                source="external",  # 外部环境感知
            )
        else:
            self.cognitive_matrix.update(visual_feat=sensory_input)

    def _report_error(self, prefix: str, error: Exception) -> None:
        """记录写入失败（首次 warning，其后降级 debug）

        [P348-P1B] 修复"静默丢数据"：原先仅 debug 级吞异常，
        导致接口错配长期不可见。
        """
        if not self._warned_error:
            _logger.warning("%s(仅首次告警): %s", prefix, error)
            self._warned_error = True
        else:
            _logger.debug("%s: %s", prefix, error)

    def _uls_to_numpy(self, uls_tensor: torch.Tensor) -> np.ndarray:
        """将ULS张量转换为numpy数组

        Args:
            uls_tensor: ULS表示张量

        Returns:
            numpy数组
        """
        if uls_tensor is None:
            return np.zeros(256)
        return uls_tensor.detach().cpu().numpy()

    def update_vision(self, vision_uls: torch.Tensor):
        """更新视觉感知到认知矩阵

        Args:
            vision_uls: 视觉ULS表示
        """
        if vision_uls is None:
            return

        try:
            sensory_input = self._uls_to_numpy(vision_uls)
            self._push_sensory(sensory_input)

            self.stats["total_updates"] += 1
            self.stats["vision_updates"] += 1

        except Exception as e:
            self._report_error("视觉感知更新失败", e)

    def update_audio(self, audio_uls: torch.Tensor):
        """更新听觉感知到认知矩阵

        Args:
            audio_uls: 音频ULS表示
        """
        if audio_uls is None:
            return

        try:
            sensory_input = self._uls_to_numpy(audio_uls)
            self._push_sensory(sensory_input)

            self.stats["total_updates"] += 1
            self.stats["audio_updates"] += 1

        except Exception as e:
            self._report_error("听觉感知更新失败", e)

    def handle_event_wakeup(self, event: Dict[str, Any], modality: str):
        """处理事件驱动的认知唤醒

        Args:
            event: 事件信息
            modality: 模态（vision/audio）
        """
        self.stats["event_wakeups"] += 1
        _logger.info(
            "认知唤醒: modality=%s, type=%s, z_score=%.2f",
            modality, event.get("type"), event.get("z_score", 0)
        )

    def _bridge_loop(self):
        """桥接主循环（后台线程）"""
        _logger.info("感知-认知桥接循环启动")
        self.stats["start_time"] = time.time()

        while self._running:
            try:
                if self.perception_engine is not None:
                    # 获取最新视觉ULS
                    vision_uls = self.perception_engine.get_current_uls()
                    if vision_uls is not None:
                        self.update_vision(vision_uls)

                    # [P348-P1B] 听觉ULS标准化接入（引擎未启用音频时返回None，自动跳过）
                    get_audio = getattr(
                        self.perception_engine, "get_current_audio_uls", None)
                    if callable(get_audio):
                        audio_uls = get_audio()
                        if audio_uls is not None:
                            self.update_audio(audio_uls)

                # 控制更新频率
                time.sleep(self.update_interval)

            except Exception as e:
                _logger.debug("桥接循环错误: %s", e)
                time.sleep(0.5)

        _logger.info("感知-认知桥接循环停止")

    def start(self) -> bool:
        """启动桥接循环（后台线程）"""
        if self._running:
            _logger.warning("桥接器已经在运行")
            return False

        self._running = True
        self._thread = threading.Thread(target=self._bridge_loop, daemon=True)
        self._thread.start()
        _logger.info("感知-认知桥接器已启动")
        return True

    def stop(self):
        """停止桥接循环"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        _logger.info("感知-认知桥接器已停止")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        elapsed = 0
        if self.stats["start_time"]:
            elapsed = time.time() - self.stats["start_time"]

        return {
            "running": self._running,
            "total_updates": self.stats["total_updates"],
            "vision_updates": self.stats["vision_updates"],
            "audio_updates": self.stats["audio_updates"],
            "event_wakeups": self.stats["event_wakeups"],
            "elapsed_seconds": round(elapsed, 1),
            "matrix_api": self._matrix_api,
            # [P348-P1B] L3 专有属性读保护：L4 矩阵无这些字段时返回 None
            "cognitive_energy": getattr(
                self.cognitive_matrix, "consciousness_energy", None),
            "external_count": getattr(
                self.cognitive_matrix, "_external_count", None),
            "self_count": getattr(
                self.cognitive_matrix, "_self_generated_count", None),
        }

    def get_cognitive_state(self) -> Dict[str, Any]:
        """获取当前认知状态"""
        return {
            "matrix_api": self._matrix_api,
            # [P348-P1B] L3 专有属性读保护：L4 矩阵无这些字段时返回 None
            "consciousness_energy": getattr(
                self.cognitive_matrix, "consciousness_energy", None),
            "current_step": getattr(
                self.cognitive_matrix, "current_step", None),
            "hilbert_coherence": getattr(
                self.cognitive_matrix, "_hilbert_coherence", None),
            "hilbert_entropy": getattr(
                self.cognitive_matrix, "_hilbert_entropy", None),
            "hilbert_purity": getattr(
                self.cognitive_matrix, "_hilbert_purity", None),
            "external_sources": getattr(
                self.cognitive_matrix, "_external_count", None),
            "self_sources": getattr(
                self.cognitive_matrix, "_self_generated_count", None),
        }


__all__ = [
    "PerceptionCognitiveBridge",
]
