# -*- coding: utf-8 -*-
"""
具身自我认知 — 身体状态→感知 + 屏幕自视（Phase 8-耦合-闭环补齐 补丁模块）

用户思想（2026-08-02）：
  模型首先要感知自己是什么东西、自己的身体状态，才知道能不能行动、该做什么——
  这是认知感知反馈的第一步。当前运行环境是台笔记本电脑，模型需：
    ① 本体感觉（interoception）：感知硬件状态（CPU/内存/电池/温度/压力）
    ② 屏幕自视（self-vision）：通过视觉通路"照屏幕"，发现自己运行在什么环境
  没有这一步，就算装机器人身体也运行不了（模型没有"我是什么"的认知基础）。

补丁内容（单例 + L8 降级 + L13 激活报告）：
  1. collect_body_state()：psutil 采集硬件状态 → 归一化向量 + 文本描述
  2. capture_screen()：mss 捕获屏幕 → 压缩帧（32x32 展平，与视觉通路对齐）
  3. inject(perception)：body/screen/self_cognition 注入感知（不覆盖已有帧）
  4. self_description()：生成"我是 X，状态 Y，能不能动"自我认知文本

定位：dynamic.py run_information_flow 构建 _perception 时调用 inject，
感知融合（_perception_to_semantic 通用模态循环）自动把 body/screen 编码进语义。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger
from common.L4_0_engines.hardware.sensors.sensor.pool.fan_probe import (
    DEFAULT_FAN_NORM_MAX_RPM,
    load_interoception_cfg,
    fan_rpm,
)

logger = get_logger("embodied_self")

# 屏幕自视降频：每 N tick 才捕获一次（mss 抓屏开销大，L 流量/算力控制）
SCREEN_CAPTURE_EVERY_TICKS = 30
SCREEN_FEATURE = 32  # 屏幕帧压缩边长（32x32，与视觉编码规模对齐）


class EmbodiedSelfAwareness:
    """具身自我认知 — 身体状态→感知 + 屏幕自视"""

    _instance: Optional["EmbodiedSelfAwareness"] = None

    def __init__(self) -> None:
        self._tick = 0
        self._body: Dict[str, Any] = {"ok": False, "vector": None, "text": ""}
        self._screen: Dict[str, Any] = {"ok": False, "frame": None}
        self._identity = "笔记本电脑"
        self._activation: Dict[str, Any] = {"ok": False, "error": "未初始化"}
        # 呼吸（只读）采集开关：默认关（Rule E），关闭时 _body["fan"] 恒为 None（零回归）
        _intero = load_interoception_cfg()
        self._breathing_enabled = bool(_intero.get("enabled", False))
        self._fan_max_rpm = _intero.get("fan_norm_max_rpm", DEFAULT_FAN_NORM_MAX_RPM)
        self._init()

    @classmethod
    def get_instance(cls) -> "EmbodiedSelfAwareness":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """动态激活（L8）：psutil/mss 任一可用即激活（分别降级）"""
        self._collect_once()
        self._capture_once()
        ok = self._body.get("ok") or self._screen.get("ok")
        self._activation = {
            "ok": bool(ok),
            "error": None if ok else "psutil 与 mss 均不可用",
            "body": self._body.get("ok"),
            "screen": self._screen.get("ok"),
        }
        logger.info("具身自我认知激活: body=%s screen=%s",
                    self._body.get("ok"), self._screen.get("ok"))

    # ── 本体感觉（interoception）：硬件状态 → 向量 + 文本 ──

    def _collect_once(self) -> None:
        """硬件状态 → 归一化向量 + 状态文本（L8 降级）

        [P515 修复] Windows ctypes 直读内存（psutil 在 Job Object 下可触发
        静默退出，P490 实证）；CPU/电池/温度非进程/内存类，Windows 下保守 0。
        """
        try:
            import os
            if os.name == "nt":
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                cpu = 0.0
                mem = float(_st[2]) if _st else 0.0
            else:
                import psutil
                cpu = float(psutil.cpu_percent(interval=0.05))
                mem = float(psutil.virtual_memory().percent)
            bat_pct, charging = 100.0, True
            try:
                if os.name == "nt":
                    _b = _w32.battery_status()
                    if _b and _b[1] not in (0xFF, 128):
                        bat_pct = float(_b[2])
                        charging = bool(_b[0] == 1)
                else:
                    import psutil
                    bat = psutil.sensors_battery()
                    if bat is not None:
                        bat_pct = float(bat.percent)
                        charging = bool(bat.power_plugged)
            except Exception as e:
                logger.warning("_collect_once 执行失败: %s", e)
            temp = 0.0
            try:
                if os.name != "nt":
                    import psutil
                    for key in ("coretemp", "cpu_thermal", "acpitzero"):
                        if key in psutil.sensors_temperatures():
                            t = psutil.sensors_temperatures()[key]
                            if t:
                                temp = float(t[0].current)
                                break
            except Exception as e:
                logger.warning("_collect_once 执行失败: %s", e)
            stress = min(1.0, (cpu / 100.0) * 0.7 + (temp / 100.0) * 0.3)
            vec = np.array([
                cpu / 100.0, mem / 100.0, bat_pct / 100.0,
                temp / 100.0, stress,
            ], dtype=np.float32)
            health = ("良好" if stress < 0.5 else
                      "紧张" if stress < 0.8 else "过载")
            fan = None
            if self._breathing_enabled:
                try:
                    fan = fan_rpm()
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_collect_once 执行失败: %s", e)
                    fan = None
            state_txt = (f"我是{self._identity}：CPU {cpu:.0f}%，内存 {mem:.0f}%，"
                         f"电池 {bat_pct:.0f}%{'充电中' if charging else '放电中'}，"
                         f"温度 {temp:.0f}°C，状态{health}")
            if fan is not None:
                state_txt += f"，呼吸 {fan:.0f}rpm"
            self._body = {"ok": True, "vector": vec, "text": state_txt,
                          "cpu": cpu, "mem": mem, "battery": bat_pct,
                          "charging": charging, "temp": temp, "stress": stress,
                          "fan": fan}
        except Exception as e:  # noqa: BLE001 — L8
            self._body = {"ok": False, "vector": None,
                          "text": "", "error": str(e)[:80]}

    # ── 屏幕自视（self-vision）：屏幕帧 → 压缩特征 ──

    def _capture_once(self) -> None:
        """mss 捕获屏幕 → 32x32 灰度展平帧（L8 降级）"""
        try:
            import mss
            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                img = np.array(sct.grab(mon))  # BGRA
            if img.size == 0:
                raise ValueError("屏幕帧为空")
            gray = img[..., :3].mean(axis=-1).astype(np.float32)
            h, w = gray.shape
            step = max(1, h // SCREEN_FEATURE, w // SCREEN_FEATURE)
            small = gray[::step, ::step][:SCREEN_FEATURE, :SCREEN_FEATURE]
            if small.size < SCREEN_FEATURE * SCREEN_FEATURE:
                pad = np.zeros((SCREEN_FEATURE, SCREEN_FEATURE), dtype=np.float32)
                pad[:small.shape[0], :small.shape[1]] = small
                small = pad
            flat = small.ravel()[:SCREEN_FEATURE * SCREEN_FEATURE] / 255.0
            self._screen = {"ok": True, "frame": flat.astype(np.float32),
                            "shape": f"{h}x{w}", "captured_at": time.time()}
        except Exception as e:  # noqa: BLE001 — L8
            self._screen = {"ok": False, "frame": None, "error": str(e)[:80]}

    # ── 自我认知状态 ──

    def self_cognition(self) -> Dict[str, Any]:
        """推导"我是什么 → 我能不能动"认知状态"""
        b = self._body
        if not b.get("ok"):
            return {"identity": self._identity, "known": False,
                    "can_act": True, "health": "未知",
                    "description": f"我运行在一台{self._identity}上，身体状态未知。"}
        stress = float(b.get("stress", 0.0))
        # 行动能力：过热/低电量/高负载时受限（类比生物体疲惫）
        can_act = True
        limits = []
        if b.get("temp", 0) > 85:
            can_act, limits = False, ["过热"]
        elif b.get("battery", 100) < 15 and not b.get("charging"):
            can_act, limits = False, ["电量不足"]
        elif stress > 0.85:
            can_act, limits = False, ["高负载"]
        elif stress > 0.6:
            limits = ["高负载"]
        btxt = str(b.get("text", ""))
        # 去掉 body 文本里的"我是X："前缀，避免与身份句重复
        prefix = f"我是{self._identity}："
        if btxt.startswith(prefix):
            btxt = btxt[len(prefix):]
        desc = (f"我运行在一台{self._identity}上：{btxt}"
                + (f"。当前{'可以行动' if can_act else '行动受限：' + '、'.join(limits)}。"))
        return {"identity": self._identity, "known": True,
                "can_act": can_act, "health": b.get("health", "未知"),
                "limits": limits, "description": desc}

    # ── 注入感知 ──

    def inject(self, perception: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """把 body/screen/self_cognition 注入 perception（不覆盖已有帧）

        每 tick 刷新本体感觉；屏幕自视降频（SCREEN_CAPTURE_EVERY_TICKS）。
        """
        self._tick += 1
        if not isinstance(perception, dict):
            return {}
        self._collect_once()  # 每 tick 刷新身体状态（psutil 开销小）
        if self._tick % SCREEN_CAPTURE_EVERY_TICKS == 1:
            self._capture_once()  # 降频抓屏（开销大）
        if self._body.get("ok"):
            perception["body"] = self._body["vector"]
            perception["body_state"] = self._body["text"]
        if self._screen.get("ok"):
            perception["screen"] = self._screen["frame"]
        perception["self_cognition"] = self.self_cognition()
        return {
            "body": self._body.get("ok"),
            "screen": self._screen.get("ok"),
            "self_cognition": perception["self_cognition"],
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        cog = self.self_cognition()
        return {
            "module": "EmbodiedSelfAwareness (Phase 8-耦合-闭环补齐-具身自我认知)",
            "activation": self._activation,
            "tick": self._tick,
            "body": {k: self._body.get(k) for k in
                     ("ok", "cpu", "mem", "battery", "temp", "stress", "fan")},
            "screen": {"ok": self._screen.get("ok"),
                       "shape": self._screen.get("shape")},
            "self_cognition": cog,
        }


__all__ = ["EmbodiedSelfAwareness"]
