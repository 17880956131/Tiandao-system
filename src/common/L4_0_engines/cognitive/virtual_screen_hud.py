# -*- coding: utf-8 -*-
"""
虚拟屏阅读 HUD — 意图驱动"看"（Phase 8-耦合-HUD-虚拟屏 补丁模块）

用户思想（2026-08-02）：
  模型需要"看视频/看电子书"时，应调用虚拟屏作为它的眼睛去"看"——
  抓取屏幕帧 → 注入感知（多模态视觉通路）→ HUD 转译（YOLO 场景标签）→
  感知语义融合，让模型从屏幕内容中学习多模态/视频知识。

现状缺口（调研实锤）：
  - vision/visual/virtual_screen/ 已有"眼+手"抽象（ScreenCapture 三种源 +
    ActionDispatcher 四种后端），但未接到模型侧感知转译 HUD（perception_hud）
  - 本模块 = 桥梁：把虚拟屏抓帧接到感知注入链（补丁方法论，复用不重造）

设计：
  1. 意图驱动：用户输入命中"看"意图词（看视频/看屏幕/电子书/播放…）或
     显式 _read_request → 才抓帧（默认不常开，流量/算力控制）
  2. 节流：VIRTUAL_SCREEN_MIN_INTERVAL_S 内最多抓一次
  3. 不覆盖已有帧：perception["vision"] 已有内容则跳过
  4. L8 优雅降级：虚拟屏不可用/抓帧失败 → 返回空（感知路径不受影响）
  5. L13 激活报告：捕获源/抓帧次数/节流次数

接线（补丁方法论）：
  - perception_hud.translate() 开头调 read_if_requested（≤5 行）
  - 激活报告加 virtual_screen 字段
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("virtual_screen_hud")

# 默认配置
VIRTUAL_SCREEN_ENABLED = True        # 总开关
VIRTUAL_SCREEN_MIN_INTERVAL_S = 5.0  # 两次"看"最小间隔（秒）
VIRTUAL_SCREEN_SOURCE = "screen"     # 捕获源: screen | window | camera

# "看"意图词（命中任一即触发虚拟屏阅读；覆盖看视频/看屏幕/看电子书场景）
READ_INTENT_WORDS = (
    "看视频", "看屏幕", "看看", "观察", "电子书", "看书", "播放",
    "打开视频", "视频里", "屏幕上", "看这个", "画面", "屏幕",
)


class VirtualScreenReaderHud:
    """虚拟屏阅读 HUD — 意图驱动抓帧注入感知 + 转译"""

    _instance: Optional["VirtualScreenReaderHud"] = None

    def __init__(self) -> None:
        self._screen: Any = None
        self._last_read_at = 0.0
        self._read_count = 0
        self._throttle_count = 0
        self._activation: Dict[str, Any] = {"ok": False, "error": "未初始化"}
        self._init()

    @classmethod
    def get_instance(cls) -> "VirtualScreenReaderHud":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """动态激活（L8）：虚拟屏可用即激活，失败降级不 crash"""
        try:
            from common.L4_0_engines.vision.visual.virtual_screen.interface import (
                VirtualScreenFactory,
            )
            # 复用既有虚拟屏（"眼"抽象层），动作后端 simulated 更稳定
            self._screen = VirtualScreenFactory.create_screen_based()
            self._activation = {
                "ok": True, "error": None,
                "source": VIRTUAL_SCREEN_SOURCE,
                "enabled": VIRTUAL_SCREEN_ENABLED,
            }
            logger.info("虚拟屏阅读 HUD 已激活（捕获源=%s）", VIRTUAL_SCREEN_SOURCE)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._screen = None
            self._activation = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
                "enabled": VIRTUAL_SCREEN_ENABLED,
            }
            logger.warning("虚拟屏阅读 HUD 激活失败(降级无虚拟屏): %s", e)

    # ── 意图识别 ──

    def _is_read_request(self, text: Optional[str]) -> bool:
        """用户输入是否含"看"意图（看视频/看屏幕/看电子书等）"""
        t = str(text or "").strip()
        if not t:
            return False
        return any(w in t for w in READ_INTENT_WORDS)

    # ── 媒体源：直接读视频/图片文件帧（"看视频"学习多模态的正统路径） ──

    def _read_media_frame(self, media_path: str) -> Optional[np.ndarray]:
        """读取媒体文件单帧（图片直接读；视频取首帧）

        与屏幕源互补：模型"看视频"不依赖弹窗（OpenCV 窗口无事件循环
        时不进入合成屏，mss 抓不到），直接读视频文件帧更可靠。
        """
        try:
            import cv2
            path = str(media_path or "").strip()
            if not path or not os.path.exists(path):
                return None
            lower = path.lower()
            if lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                img = cv2.imread(path)
                return None if img is None else img[:, :, ::-1]  # BGR→RGB
            if lower.endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv")):
                cap = cv2.VideoCapture(path)
                try:
                    ok, frame = cap.read()
                    return None if not ok or frame is None \
                        else frame[:, :, ::-1]  # BGR→RGB
                finally:
                    cap.release()
            return None
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("媒体帧读取失败(降级): %s", str(e)[:80])
            return None

    # ── 抓帧注入 ──

    def read_if_requested(self, perception: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """意图驱动：命中"看"意图 → 抓帧注入 perception["vision"]

        帧源优先级：
          1. _media_path（显式媒体文件：视频/图片）——"看视频"直接读帧
          2. 虚拟屏屏幕源（mss 抓屏）——"看屏幕"

        Args:
            perception: 感知帧字典（含 _input_text 查询意图 / _read_request 显式请求
                        / _media_path 媒体文件路径）

        Returns:
            {"ok": bool, "mode": str, "throttled": bool, ...}（不抛异常）
        """
        empty = {"ok": False, "mode": "none"}
        if not self._enabled() and not self._screen and \
                not perception.get("_media_path"):
            return empty
        if not isinstance(perception, dict):
            return empty
        req = perception.get("_read_request")
        text = perception.get("_input_text")
        if not (req or self._is_read_request(text)):
            return empty
        # 已有视觉帧则不重复抓（真实摄像头帧优先）
        if perception.get("vision") is not None:
            return {"ok": False, "mode": "already_has_vision"}
        now = time.time()
        if now - self._last_read_at < VIRTUAL_SCREEN_MIN_INTERVAL_S:
            self._throttle_count += 1
            return {"ok": False, "mode": "throttled"}
        try:
            # 媒体源优先：显式媒体文件（看视频/看图片）
            media = perception.get("_media_path")
            frame = None
            src_tag = None
            if media:
                frame = self._read_media_frame(media)
                src_tag = f"media:{os.path.basename(str(media))}"
            if frame is None:
                if self._screen is None:
                    return {"ok": False, "mode": "no_source"}
                frame = self._screen.render()  # RGB numpy 帧
                src_tag = f"virtual_screen:{VIRTUAL_SCREEN_SOURCE}"
            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                return {"ok": False, "mode": "no_frame"}
            perception["vision"] = frame.astype(np.uint8)
            perception["vision_source"] = src_tag
            self._last_read_at = now
            self._read_count += 1
            return {"ok": True, "mode": src_tag.split(":")[0],
                    "source": src_tag, "shape": list(frame.shape)}
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("虚拟屏抓帧失败(降级): %s", str(e)[:80])
            return {"ok": False, "mode": "error", "error": str(e)[:80]}

    def _enabled(self) -> bool:
        return bool(VIRTUAL_SCREEN_ENABLED and self._screen is not None)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "VirtualScreenReaderHud (Phase 8-耦合-HUD-虚拟屏)",
            "activation": self._activation,
            "read_count": self._read_count,
            "throttle_count": self._throttle_count,
            "min_interval_s": VIRTUAL_SCREEN_MIN_INTERVAL_S,
        }


__all__ = ["VirtualScreenReaderHud", "READ_INTENT_WORDS"]
