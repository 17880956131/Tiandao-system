# -*- coding: utf-8 -*-
"""
ActionRecorder + ActionReplayer — 借鉴 another/macro_engine.rs 宏录制回放模式

another 模式 (Rust):
  MacroEvent { Touch(归一化坐标) | Text | Key | Scroll | Wait }
  TimedEvent { timestamp_ms, event }
  MacroRecorder::record(event) → 自动时间插值
  play_events(events) → 时序精确还原

Tiandao 移植 (Python):
  TimedEvent → YoloEvent | ForceEvent | SpeechEvent | WaitEvent
  归一化坐标 [0.0..1.0] 保证跨分辨率兼容
  ActionRecorder.record(payload) → 自动计算相对时间戳
  ActionReplayer.play(session) → 按时间差 sleep + 坐标反归一化 + 调用实际模块
  JSON 持久化 (save/load list dir)

与 UnifiedPerceptionLoop 集成:
  recorder.record(perception=cognitive_state, action=action_plan, feedback=feedback_data)
  → 自动提取 YOLO detections + grip force + speech 作为事件序列
  → 保存为 macro.json 文件
  → replayer.play("grasp_apple") 回放完整操作序列
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from ._types import EventType, TimedEvent, ActionMacro


logger = logging.getLogger("ActionRecorder")


# ═══════════════════════════════════════════════════════════════
# ActionRecorder — 录制器 (对齐 another MacroRecorder)
# ═══════════════════════════════════════════════════════════════

class ActionRecorder(BaseModule):
    """动作录制器 — 借鉴 another MacroRecorder

    another: MacroRecorder { name, start_time, events }
             record(event) → 自动计算时间戳
             finish() → Macro

    天道具化:
      record(perception=, cognitive=, action=, feedback=)
      → 自动提取 YOLO / force / speech / cognitive 为事件
      → finish() 返回 ActionMacro
    """

    def __init__(self, name: str = "unnamed",
                  screen_width: int = 640, screen_height: int = 480):
        self.name = name
        self._start_time = time.time()
        self._events: List[TimedEvent] = []
        self._screen_w = screen_width
        self._screen_h = screen_height

    @property
    def elapsed_ms(self) -> float:
        return (time.time() - self._start_time) * 1000

    def record(self, event_type: EventType,
                payload: Dict[str, Any] = None):
        """录制单个事件 — 自动计算时间戳

        与 another 一致: 每次 record() 自动记录从 start_time 起的相对时间
        """
        self._events.append(TimedEvent(
            timestamp_ms=self.elapsed_ms,
            event_type=event_type,
            payload=payload or {},
        ))

    def record_yolo(self, detections: List[Dict[str, Any]],
                     frame_shape: Tuple[int, int, int] = (480, 640, 3)):
        """录制 YOLO 检测事件 — 归一化坐标

        another: 触摸坐标归一化到 [0.0..1.0]
        此处:   检测框中心归一化
        """
        norm_detections = []
        h, w = frame_shape[0], frame_shape[1]
        for d in detections:
            nd = dict(d)
            if "center" in nd and h > 0 and w > 0:
                nd["center_norm"] = [
                    round(nd["center"][0] / w, 4),
                    round(nd["center"][1] / h, 4),
                ]
            if "bbox" in nd and h > 0 and w > 0:
                nd["bbox_norm"] = [
                    round(nd["bbox"][0] / w, 4),
                    round(nd["bbox"][1] / h, 4),
                    round(nd["bbox"][2] / w, 4),
                    round(nd["bbox"][3] / h, 4),
                ]
            norm_detections.append(nd)

        self.record(EventType.YOLO_DETECT, {
            "detections": norm_detections,
            "frame_shape": list(frame_shape),
            "count": len(detections),
        })

    def record_force(self, force_N: float, phase: str = "",
                      friction_coeff: float = 0.0):
        self.record(EventType.GRIP_FORCE, {
            "force_N": round(force_N, 3),
            "phase": phase,
            "friction_coeff": round(friction_coeff, 4),
        })

    def record_speech(self, text: str, energy: float = 0.5):
        self.record(EventType.SPEECH, {
            "text": text,
            "energy": round(energy, 3),
        })

    def record_cognitive(self, energy: float, entropy: float,
                          attention: float, confidence: float,
                          active_concepts: List[str] = None):
        self.record(EventType.COGNITIVE_STATE, {
            "energy": round(energy, 3),
            "entropy": round(entropy, 3),
            "attention": round(attention, 3),
            "confidence": round(confidence, 3),
            "concepts": active_concepts or [],
        })

    def record_verification(self, passed: bool, score: float,
                             contradictions: List[str] = None):
        self.record(EventType.VERIFICATION, {
            "passed": passed,
            "score": round(score, 2),
            "contradictions": contradictions or [],
        })

    def record_correction(self, detail: Dict[str, Any]):
        self.record(EventType.CORRECTION, detail)

    def record_wait(self, ms: float = 100):
        self.record(EventType.WAIT, {"ms": ms})

    def record_cycle(self,
                      perception: Any = None,
                      cognitive: Any = None,
                      action: Any = None,
                      feedback: Any = None,
                      verification: Any = None):
        """从 UnifiedPerceptionLoop 的 LoopResult 录制一个完整循环

        自动提取: YOLO detections, force, speech, cognitive state, verification
        """
        # perception
        if perception and hasattr(perception, 'yolo_detections'):
            frame = getattr(perception, 'frame_shape', (480, 640, 3))
            self.record_yolo(perception.yolo_detections, frame)

        # cognitive
        if cognitive and hasattr(cognitive, 'energy'):
            self.record_cognitive(
                energy=cognitive.energy,
                entropy=cognitive.entropy,
                attention=cognitive.attention,
                confidence=cognitive.confidence,
                active_concepts=cognitive.active_concepts,
            )

        # action
        if action and hasattr(action, 'force_target') and action.force_target:
            self.record_force(action.force_target)
        if action and hasattr(action, 'speech') and action.speech:
            energy = cognitive.energy if cognitive else 0.5
            self.record_speech(action.speech, energy)

        # verification
        if verification and hasattr(verification, 'passed'):
            self.record_verification(
                verification.passed,
                verification.score,
                verification.contradictions,
            )

    def finish(self) -> ActionMacro:
        """完成录制 — 返回 ActionMacro"""
        return ActionMacro(
            name=self.name,
            events=list(self._events),
            screen_width=self._screen_w,
            screen_height=self._screen_h,
        )

    def save(self, filepath: str) -> str:
        macro = self.finish()
        return save_macro(macro, filepath)


# ═══════════════════════════════════════════════════════════════
# ActionReplayer — 回放器 (对齐 another play_events)
# ═══════════════════════════════════════════════════════════════

class ActionReplayer(BaseModule):
    """动作回放器 — 借鉴 another play_events

    another: play_events(events, socket, screen_w, screen_h)
             → 按时间差 sleep → 坐标反归一化 → 调用 control::inject_*
             → 支持 repeat 参数

    天道具化:
      player = ActionReplayer(callback_map={event_type: callable})
      player.play(macro, target_width, target_height)
      → 按时间差 sleep → 坐标反归一化 → 分发到对应回调
    """

    def __init__(self, callback_map: Dict[EventType, Any] = None):
        self._callbacks: Dict[EventType, Any] = callback_map or {}

    def register(self, event_type: EventType, callback):
        self._callbacks[event_type] = callback

    def play(self, macro: ActionMacro,
              target_width: int = None,
              target_height: int = None,
              speed: float = 1.0,
              repeat: int = 1) -> List[Dict[str, Any]]:
        """回放宏 — 时序精确还原

        Args:
          macro: 要回放的宏
          target_width/height: 反归一化的目标分辨率
          speed: 倍速 (1.0=原速, 2.0=双倍速)
          repeat: 重复次数
        """
        sw = target_width or macro.screen_width
        sh = target_height or macro.screen_height
        results: List[Dict[str, Any]] = []

        for r in range(repeat):
            prev_ts = 0.0
            for event in macro.events:
                # 计算时间差并等待
                delta_ms = (event.timestamp_ms - prev_ts) / speed
                if delta_ms > 0:
                    time.sleep(min(delta_ms / 1000, 1.0))
                prev_ts = event.timestamp_ms

                # 反归一化坐标
                payload = self._denormalize_payload(
                    event.event_type, dict(event.payload), sw, sh)

                # 分发到回调
                result = self._dispatch(event.event_type, payload)
                results.append({
                    "ts": event.timestamp_ms,
                    "type": event.event_type.value,
                    "ok": result.get("ok", False),
                    "detail": result,
                })

        return results

    def _denormalize_payload(self, event_type: EventType,
                              payload: Dict, sw: int, sh: int) -> Dict:
        """坐标反归一化 — 对齐 another 的坐标还原

        another: 录制时归一化 → 回放时反归一化到当前分辨率
        """
        out = dict(payload)

        if event_type == EventType.YOLO_DETECT:
            dets = out.get("detections", [])
            for d in dets:
                if "center_norm" in d:
                    d["center"] = [
                        d["center_norm"][0] * sw,
                        d["center_norm"][1] * sh,
                    ]
                if "bbox_norm" in d:
                    d["bbox"] = [
                        d["bbox_norm"][0] * sw,
                        d["bbox_norm"][1] * sh,
                        d["bbox_norm"][2] * sw,
                        d["bbox_norm"][3] * sh,
                    ]
            out["detections"] = dets

        return out

    def _dispatch(self, event_type: EventType,
                   payload: Dict) -> Dict[str, Any]:
        cb = self._callbacks.get(event_type)
        if cb is None:
            return {"ok": False, "reason": "no callback for %s" % event_type.value}

        try:
            result = cb(payload)
            return {"ok": True, "result": result}
        except Exception as e:
            return {"ok": False, "error": str(e)[:120]}


# ═══════════════════════════════════════════════════════════════
# JSON 持久化 — 对齐 another save_macro_file / load_macro_file
# ═══════════════════════════════════════════════════════════════

_DEFAULT_MACRO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))),
    "data", "macros")


def save_macro(macro: ActionMacro, filepath: str = None) -> str:
    if filepath is None:
        os.makedirs(_DEFAULT_MACRO_DIR, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_"
                             for c in macro.name)
        filepath = os.path.join(_DEFAULT_MACRO_DIR, safe_name + ".json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(macro.to_dict(), f, indent=2, ensure_ascii=False)
    logger.info("宏已保存: %s (%d events, %.0fms)",
                 filepath, macro.event_count, macro.duration_ms)
    return filepath


def load_macro(filepath: str) -> Optional[ActionMacro]:
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ActionMacro.from_dict(data)


def list_macros(macro_dir: str = None) -> List[Dict[str, Any]]:
    if macro_dir is None:
        macro_dir = _DEFAULT_MACRO_DIR
    if not os.path.exists(macro_dir):
        return []

    macros = []
    for fname in sorted(os.listdir(macro_dir)):
        if fname.endswith(".json"):
            path = os.path.join(macro_dir, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                macros.append({
                    "name": data.get("name", fname),
                    "file": fname,
                    "events": len(data.get("events", [])),
                    "created_at": data.get("created_at", 0),
                })
            except Exception:
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    return macros


def delete_macro(filepath: str) -> bool:
    if os.path.exists(filepath):
        os.remove(filepath)
        return True
    return False


# ═══════════════════════════════════════════════════════════════
# 预定义回调 — 可直接注入到 ActionReplayer
# ═══════════════════════════════════════════════════════════════

def make_default_callbacks(
        force_executor: Any = None,
        speech_output: Any = None,
) -> Dict[EventType, Any]:
    """创建默认回调映射 — 与现有模块集成

    使用者可将 force_executor/speech_output 替换为实际模块实例
    """
    callbacks: Dict[EventType, Any] = {}

    def _cb_yolo(payload: Dict) -> Dict:
        dets = payload.get("detections", [])
        return {"objects": len(dets), "first": dets[0] if dets else None}

    def _cb_force(payload: Dict) -> Dict:
        fn = payload.get("force_N", 0)
        if force_executor and hasattr(force_executor, "apply_force"):
            force_executor.apply_force(fn)
        return {"force_N": fn}

    def _cb_speech(payload: Dict) -> Dict:
        text = payload.get("text", "")
        if speech_output and callable(speech_output):
            speech_output(text)
        return {"text": text[:50]}

    def _cb_cognitive(payload: Dict) -> Dict:
        return {"energy": payload.get("energy", 0.5)}

    def _cb_verify(payload: Dict) -> Dict:
        return {"passed": payload.get("passed", False)}

    def _cb_default(payload: Dict) -> Dict:
        return {"logged": str(payload)[:80]}

    callbacks[EventType.YOLO_DETECT] = _cb_yolo
    callbacks[EventType.GRIP_FORCE] = _cb_force
    callbacks[EventType.SPEECH] = _cb_speech
    callbacks[EventType.COGNITIVE_STATE] = _cb_cognitive
    callbacks[EventType.VERIFICATION] = _cb_verify
    callbacks[EventType.WAIT] = _cb_default
    callbacks[EventType.CORRECTION] = _cb_default

    return callbacks


__all__ = [
    "ActionRecorder", "ActionReplayer", "ActionMacro", "TimedEvent",
    "EventType", "save_macro", "load_macro", "list_macros", "delete_macro",
    "make_default_callbacks",
]
