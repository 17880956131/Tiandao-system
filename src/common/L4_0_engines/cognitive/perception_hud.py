# -*- coding: utf-8 -*-
"""
感知转译 HUD 语义提示补丁模块 — Phase 8-耦合-HUD

用户核心思想（2026-08-02）：
  模型无法直接理解原始视频帧/音频——必须通过第三方转译（YOLO 物品识别 /
  STT 语音转写）提供语义提示，模型才能进行下一步理解。这些转译结果 =
  给模型第一视角的 HUD 提示面板（系统面板），是临时脚手架；
  随数据积累渐进退火（hint_ratio 婴儿期 0.8 → 成熟期 0），最终取消，
  让模型像人类婴儿一样，从原始感知数据中自己产生规律、学到意义。

职责：
  - P0-1 视觉 HUD：帧 → YOLO 检测 → 标签文本 → 语义向量
  - P0-2 音频 HUD：音频 → STT 转写（本地 whisper / 自研 STT / Google 在线；
    [规则R 2026-10-08] 全部不可用 = unavailable 关闭通道，无模拟转写）→ 语义向量
  - P0-3 提示强度退火：hint_ratio 随调用次数衰减（0.8 → 0）
  - L8 优雅降级：YOLO/STT 不可用 → 返回 None（原始感知路径不受影响，显式暴露）
  - L13 激活报告：转译器激活状态 + 退火进度

补丁方式（用户方法论）：
  - 本文件是补丁模块，HUD 转译逻辑全部在此
  - e2e_language_bridge.py 仅插 import + 调用接线（≤5 行）
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("perception_hud")

# HUD 默认配置
HUD_INITIAL_HINT_RATIO = 0.8   # 婴儿期提示强度（第三方语义占比）
HUD_DECAY_PER_CALL = 0.995     # 每次转译调用后的衰减系数
HUD_MIN_HINT_RATIO = 0.0       # 成熟期提示强度（退火至 0 = 取消）
HUD_TOPK_LABELS = 5            # 视觉 HUD 取 top-k 检测标签
HUD_CONF_THRESHOLD = 0.35      # 检测置信度阈值（低于则忽略）
# [P102] 真实环境如实：非红外摄像头暗帧无法辨认 → 亮度拦截，不编造
LOW_LIGHT_SEVERE = 10.0        # 灰度均值 <10：严重不足（接近全黑）
LOW_LIGHT_DIM = 35.0           # <35：偏暗（轮廓受限）；>=35：正常


def _frame_brightness(frame: Any) -> float:
    """帧平均灰度亮度（0-255）；无效帧返回 -1"""
    try:
        import numpy as _np
        arr = _np.asarray(frame, dtype=_np.float32)
        if arr.ndim == 2:
            return float(arr.mean())
        if arr.ndim == 3:
            return float(arr.mean(axis=2).mean())
        return -1.0
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_frame_brightness 执行失败: %s", e)
        return -1.0


class PerceptionHud:
    """感知转译 HUD — 第三方语义提示面板（临时脚手架，可退火取消）"""

    _instance: Optional["PerceptionHud"] = None

    def __init__(self) -> None:
        self._hint_ratio = HUD_INITIAL_HINT_RATIO
        self._hint_calls = 0
        self._yolo_chain: Any = None
        self._network: Any = None
        self._vs_reader: Any = None
        self._ocr: Any = None
        self._video_knowledge: Any = None
        # [P607 fail-closed] _camera_stream 仅在 _init_video()(enable_native=true) 内赋值；
        # 否则 translate() L449 `if self._camera_stream is not None` 抛 AttributeError，
        # 被 e2e 兜底吞成"HUD 语义融合失败"。构造期先置 None，降级路径安全跳过。
        self._camera_stream: Any = None
        self._verifier: Any = None  # [感知可信度门控] 三线验证适配器（懒加载，L8）
        self._att_gate: Any = None  # [帧注意力门控] 注意力门控+背景记忆（懒加载，L8）
        self._last_scene_hint: Any = None    # 忽略时沿用的上轮场景语义（不刷新不忘却）
        self._last_control_hint: Any = None  # 忽略时沿用的上轮操作界面语义
        self._activation: Dict[str, Dict[str, Any]] = {
            "yolo": {"ok": False, "error": "未初始化"},
            "stt": {"ok": False, "error": "未初始化"},
            "network": {"ok": False, "error": "未初始化"},
            "virtual_screen": {"ok": False, "error": "未初始化"},
            "ocr": {"ok": False, "error": "未初始化"},
            "video": {"ok": False, "error": "未初始化"},
        }
        # [P607 依赖分层] 六条原生链（YOLO/STT/network/virtual_screen/OCR/video）默认不
        # eager 构造——它们接触 ultralytics/cv2/tesseract/whisper 原生 DLL，装配期并发加载
        # → 0xc0000005/0xc06d007f。仅当 layering.enable_native=true（控制台显式开启外围层）
        # 时才在构造时激活；否则保持"未初始化"，消费方 translate 自动降级返回 None。
        _enable_native = False
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = ((load_yaml_config("component_registry") or {}).get("layering") or {})
            _enable_native = bool(_lay.get("enable_native", False))
        except Exception as e:  # noqa: BLE001 — 配置缺失按 false（不加载）
            logger.warning("__init__ 执行失败: %s", e)
            _enable_native = False
        if _enable_native:
            self._init_yolo()
            self._init_stt()
            self._init_network()
            self._init_virtual_screen()
            self._init_ocr()
            self._init_video()
        else:
            logger.info("[P607] PerceptionHud 六条原生链默认不加载(enable_native=false)")

    # ── 动态激活（L8） ──

    def _init_yolo(self) -> None:
        """懒加载 YOLO 检测链（失败降级，不 crash）"""
        try:
            from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
            self._yolo_chain = YOLOVisionChain(render=False)
            det = self._yolo_chain.detector
            # 激活判定：构造成功即可用（显式权重/ultralytics/fallback_cv 均为转译能力）
            # fallback_cv：传统 CV 检测也能产出标签，仍算视觉 HUD 可用
            if getattr(self._yolo_chain, "_yolo_model", None) is not None:
                # chain 直接走 ultralytics 模型，backend._model_type 仍为 none，需如实上报
                model_type = "ultralytics"
            else:
                model_type = getattr(det, "_model_type", "none")
            self._activation["yolo"] = {
                "ok": True, "error": None,
                "weight": getattr(self._yolo_chain, "_weight_name", "") or
                           (getattr(det, "model_path", "") or "fallback_cv"),
                "model_type": model_type,
            }
            logger.info("视觉 HUD 转译器已激活（YOLO %s, model_type=%s）",
                        self._activation["yolo"]["weight"], model_type)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._yolo_chain = None
            self._activation["yolo"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("视觉 HUD 转译器激活失败(降级原始帧): %s", e)

    def _init_stt(self) -> None:
        """检测 STT 可用性：[P79] 本地 whisper 优先；[P96] 自研 STT 次之；Google 在线兜底

        [规则R 2026-10-08] 全部不可用 = STT unavailable（音频 HUD 通道关闭），
        不提供模拟转写（无假装转写文本）。
        """
        try:
            # [P79] 本地 whisper（Ollama whisper-small，本地离线 L12）优先
            from common.L4_0_engines.cognitive.local_stt_bridge import (
                whisper_available)
            if whisper_available():
                self._activation["stt"] = {"ok": True, "error": None,
                                           "backend": "local_whisper"}
                logger.info("音频 HUD 转译器已激活（本地 whisper STT，离线）")
                return
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("本地 whisper 探测跳过: %s", str(e)[:80])
        try:
            # [P96] 自研 STT：音频→E2E bridge 感知生成（P80 反向识别推理化，零第三方）
            from common.L4_0_engines.cognitive.local_stt_bridge import (
                self_stt_available)
            if self_stt_available():
                self._activation["stt"] = {"ok": True, "error": None,
                                           "backend": "self_stt"}
                logger.info("音频 HUD 转译器已激活（自研 STT，P96 零第三方）")
                return
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("自研 STT 探测跳过: %s", str(e)[:80])
        try:
            import speech_recognition  # noqa: F401
            self._activation["stt"] = {"ok": True, "error": None,
                                       "backend": "google_online"}
            logger.info("音频 HUD 转译器已激活（Google STT 在线）")
        except Exception as e:  # noqa: BLE001
            self._activation["stt"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
                "backend": "none",
            }
            logger.warning(
                "音频 HUD 转译器激活失败（STT unavailable，音频 HUD 通道关闭，"
                "无模拟转写）: %s", e)

    def _init_network(self) -> None:
        """[Phase 8-耦合-联网] 联网知识 HUD 通道（系统侧服务 → 语义提示）"""
        try:
            from common.L4_0_engines.cognitive.network_hint import NetworkHintChannel
            self._network = NetworkHintChannel.get_instance()
            rep = self._network.get_activation_report()
            act = rep.get("activation", {})
            self._activation["network"] = dict(act)
            if act.get("ok"):
                logger.info("联网知识 HUD 通道已激活")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._network = None
            self._activation["network"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("联网知识 HUD 通道激活失败(降级无网络提示): %s", e)

    def _init_virtual_screen(self) -> None:
        """[Phase 8-耦合-HUD-虚拟屏] 虚拟屏阅读通道（意图驱动"看"）"""
        try:
            from common.L4_0_engines.cognitive.virtual_screen_hud import (
                VirtualScreenReaderHud,
            )
            self._vs_reader = VirtualScreenReaderHud.get_instance()
            rep = self._vs_reader.get_activation_report()
            act = rep.get("activation", {})
            self._activation["virtual_screen"] = dict(act)
            if act.get("ok"):
                logger.info("虚拟屏阅读 HUD 通道已激活")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._vs_reader = None
            self._activation["virtual_screen"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("虚拟屏阅读 HUD 通道激活失败(降级): %s", e)

    def _init_ocr(self) -> None:
        """[Phase 8-耦合-HUD-OCR] 文字阅读通道（电子书/屏幕文字）"""
        try:
            from common.L4_0_engines.cognitive.ocr_hud import OcrChannel
            self._ocr = OcrChannel.get_instance()
            rep = self._ocr.get_activation_report()
            act = rep.get("activation", {})
            self._activation["ocr"] = dict(act)
            if act.get("ok"):
                logger.info("OCR 文字阅读 HUD 通道已激活")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._ocr = None
            self._activation["ocr"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("OCR 文字阅读 HUD 通道激活失败(降级): %s", e)

    def _init_video(self) -> None:
        """[Phase 8-耦合-HUD-视频] 视频时序知识通道（帧序列 → 时序摘要）"""
        try:
            from common.L4_0_engines.cognitive.video_knowledge import (
                VideoKnowledgeChannel,
            )
            self._video_knowledge = VideoKnowledgeChannel.get_instance()
            rep = self._video_knowledge.get_activation_report()
            act = rep.get("activation", {})
            self._activation["video"] = dict(act)
            if act.get("ok"):
                logger.info("视频时序知识 HUD 通道已激活")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._video_knowledge = None
            self._activation["video"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("视频时序知识 HUD 通道激活失败(降级): %s", e)
        # [P83] 摄像头真实视频流 → 持续视频理解（后台采集线程；无摄像头如实降级）
        self._camera_stream = None
        try:
            from common.L4_0_engines.cognitive.camera_video_stream import (
                CameraVideoStream)
            self._camera_stream = CameraVideoStream.get_instance()
            if self._camera_stream is not None:
                rep = self._camera_stream.get_activation_report()
                self._activation["camera_video"] = dict(
                    rep.get("activation", {}))
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._camera_stream = None
            self._activation["camera_video"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("摄像头视频理解 HUD 通道激活失败(降级): %s", e)

    @classmethod
    def get_instance(cls) -> "PerceptionHud":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── P0-3 提示强度退火 ──

    @property
    def hint_ratio(self) -> float:
        """当前提示强度（婴儿期 0.8 → 成熟期 0）"""
        return self._hint_ratio

    def get_hint_ratio(self) -> float:
        return self._hint_ratio

    def decay(self) -> None:
        """退火一步：提示强度随数据积累衰减（每次转译调用）"""
        self._hint_calls += 1
        self._hint_ratio = max(
            HUD_MIN_HINT_RATIO, self._hint_ratio * HUD_DECAY_PER_CALL)

    def reset(self) -> None:
        """重置退火（新训练周期重新进入婴儿期）"""
        self._hint_ratio = HUD_INITIAL_HINT_RATIO
        self._hint_calls = 0

    # ── P0-1 视觉 HUD：帧 → YOLO → 标签 → 文本 ──

    def _detect_labels(self, frame: Any) -> Optional[str]:
        """帧 → YOLO 检测 → top-k 标签文本（逗号拼接）

        Returns:
            "person, chair, laptop" 或 None（无检测 / 不可用）
        """
        if self._yolo_chain is None or frame is None:
            return None
        try:
            if isinstance(frame, np.ndarray):
                img = frame
            else:
                img = np.asarray(frame, dtype=np.uint8)
            if img.size == 0 or img.ndim < 2:
                return None
            dets = self._yolo_chain.detect(img)
            if not dets:
                return None
            labels = []
            for d in dets[:HUD_TOPK_LABELS]:
                label = getattr(d, "label", "") or ""
                conf = getattr(d, "confidence", 0.0) or 0.0
                if label and conf >= HUD_CONF_THRESHOLD:
                    labels.append(label)
            return ", ".join(labels) if labels else None
        except Exception as e:  # noqa: BLE001 — 检测失败降级
            logger.debug("视觉 HUD 检测失败(降级): %s", e)
            return None

    # ── P0-2 音频 HUD：音频 → STT → 文本 ──

    def _stt_text(self, audio: Any, sample_rate: int = 16000) -> Optional[str]:
        """音频 → 语音转写文本

        [P79] 本地 whisper（Ollama whisper-small，本地离线 L12）优先；
        [P96] whisper 不可用时走自研 STT（音频→E2E bridge 感知生成，零第三方）；
        都不可用 → None（降级无 audio_hint，原始声学路径不受影响）。
        """
        if audio is None:
            return None
        if not self._activation["stt"].get("ok"):
            return None
        # [ASR 统一] 本地桥统一入口（faster-whisper → 自研 STT → Ollama 降级）
        if self._activation["stt"].get("backend") in ("local_whisper", "self_stt"):
            try:
                from common.L4_0_engines.cognitive.local_stt_bridge import (
                    local_stt_transcribe)
                return local_stt_transcribe(audio, sample_rate)
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("本地 STT 转写降级(无 audio_hint): %s", str(e)[:80])
                return None
        # 旧路径：Google 在线（仅当配置/环境回退到 google_online 时）
        try:
            import io
            import wave
            import speech_recognition as sr
            audio_f32 = np.asarray(audio, dtype=np.float32).ravel()
            peak = float(np.abs(audio_f32).max()) if audio_f32.size else 0.0
            if peak < 0.005:
                return None
            audio_i16 = (audio_f32 / max(peak, 1e-6) * 32767).astype(np.int16)
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_i16.tobytes())
            wav_buf.seek(0)
            recognizer = sr.Recognizer()
            with sr.AudioFile(wav_buf) as source:
                sr_audio = recognizer.record(source)
            text = recognizer.recognize_google(sr_audio, language='zh-CN')
            return text.strip() or None
        except Exception as e:  # noqa: BLE001 — [规则R] STT 失败 = unavailable（无模拟转写）
            logger.debug("音频 HUD STT 失败（unavailable，无 audio_hint，无模拟转写）: %s", str(e)[:80])
            return None

    # ── 统一入口：帧 → HUD 语义提示文本 ──

    def translate(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """把原始感知帧转译为 HUD 语义提示文本（叠加进 perception）

        Args:
            perception: 原始感知帧（vision/audio/touch）

        Returns:
            同字典 + _hud 字段：
              {"vision_hint": str|None, "audio_hint": str|None,
               "hint_ratio": float, "hud_active": bool}
        """
        # [P1004 递归环修复] STT 自调用场景标记：local_stt_bridge._self_stt_core
        # 调 generate_with_intent 时传 perception={"audio": ..., "_skip_hud": True}。
        # 此时音频已经在 STT 链路里了，HUD 再翻译一次会触发
        # translate → _stt_text → local_stt_transcribe → _self_stt_core →
        # generate_with_intent → translate 无限递归（7 边闭环，py-spy 实证）。
        # 见 local_stt_bridge.py:467 注释——删除此检查会导致 RecursionError 复发。
        if isinstance(perception, dict) and perception.get("_skip_hud"):
            return perception

        if not isinstance(perception, dict):
            perception = {"_hud": {"hint_ratio": self._hint_ratio,
                                   "hud_active": False}}
            return perception

        # [Phase 8-耦合-HUD-虚拟屏] 意图驱动"看"：命中"看视频/看屏幕/看电子书"
        # → 虚拟屏抓帧注入 vision → 下方 _detect_labels 转译（YOLO 场景标签）
        # 本地感知命中（抓到帧）时抑制联网（模型已在"看"，无需联网搜文本）
        vs_ok = False
        if self._vs_reader is not None:
            vs_meta = self._vs_reader.read_if_requested(perception)
            # 抓到帧 或 已有视觉帧（上一轮刚抓）均视为本地感知命中
            vs_ok = bool(vs_meta.get("ok")) or vs_meta.get("mode") == "already_has_vision"

        vision_hint = self._detect_labels(perception.get("vision"))
        # [P102] 真实环境如实：YOLO 无结果但帧存在且过暗 → 如实"光线不足"，
        # 不编造场景内容（非红外摄像头暗帧无法辨认）
        if vision_hint is None and perception.get("vision") is not None:
            _b = _frame_brightness(perception["vision"])
            if 0 <= _b < LOW_LIGHT_DIM:
                vision_hint = ("光线不足，视觉受限，无法辨认场景"
                               + ("（严重不足，接近全黑）" if _b < LOW_LIGHT_SEVERE
                                  else "（偏暗，细节受限）"))
        audio_hint = self._stt_text(perception.get("audio"))
        # [P106] DSP 语音分离器：多说话人混合 → 说话人数量摘要（鸡尾酒会前处理）。
        # L8：分离器默认关/失败 → audio_hint 保持 STT 结果零回归；检测到多说话人
        # 时在 STT 文本前附加分离摘要（"检测到 N 个说话人"），单说话人不附加。
        try:
            from common.L4_0_engines.cognitive.speech_separator import analyze
            _sep = analyze(perception.get("audio"))
            if _sep.get("ok") and (_sep.get("speaker_count") or 1) > 1:
                _sep_summary = _sep.get("summary")
                if _sep_summary:
                    audio_hint = (f"{_sep_summary}。"
                                  + (audio_hint or "多人同时说话，STT 可能受限"))
        except Exception as e:  # noqa: BLE001 — L8 分离器降级零回归
            logger.debug("translate 执行失败: %s", e)
        # [Phase 8-耦合-HUD-OCR] 文字阅读：画面/屏幕文字 → text_hint（看意图时才 OCR）
        text_hint = None
        if self._ocr is not None and perception.get("vision") is not None and vs_ok:
            text_hint = self._ocr.ocr(perception["vision"])
        # [2026-08-22 元素级 GUI] 坐标化元素提取：桌面/虚拟屏画面 → 文字+坐标
        # （variants/gui_element_ocr 补丁，image_to_data word 级 box；供全脑推理"定位点击"）
        elements_hint = None
        if perception.get("vision") is not None and vs_ok:
            try:
                from common.L4_0_engines.infra.desktop.variants.gui_element_ocr import (
                    extract_gui_elements)
                _els = extract_gui_elements(perception["vision"])[:8]
                if _els:
                    elements_hint = "；".join(
                        f"{e['text']}@{e['x']},{e['y']}" for e in _els)[:300]
            except Exception as e:  # noqa: BLE001 — L8 元素级 OCR 降级零回归
                logger.debug("translate 执行失败: %s", e)
        # [Phase 8-耦合-HUD-视频] 视频时序知识：视频文件 → 时序摘要 → video_hint
        video_hint = None
        if self._video_knowledge is not None:
            media = perception.get("_media_path")
            if media and str(media).lower().endswith(
                    (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v", ".ts")):
                video_hint = self._video_knowledge.summarize(media)
        # [P83] 摄像头实时视频理解：真实帧流 → 时序/意识空间摘要 → camera_hint
        camera_hint = None
        if self._camera_stream is not None:
            try:
                st = self._camera_stream.get_status()
                if st.get("ok"):
                    cam = st.get("camera") or {}
                    camera_hint = cam.get("summary")
            except Exception as e:  # noqa: BLE001 — L8 降级
                logger.debug("摄像头视频理解摘要失败(降级): %s", str(e)[:80])
        # [Phase 8-耦合-联网] 联网知识提示：查询意图（_input_text）→ 系统侧联网 → 提示文本
        network_hint = None
        if self._network is not None and not vs_ok:
            network_hint = self._network.query(
                perception.get("_input_text"), self._hint_ratio)
        # [P101] 办公物理环境全感知：具身体态 + 自我认知（EmbodiedSelfAwareness
        # 已产文本——body_state 如"CPU 32%，内存 58%，温度 45°C，状态良好"；
        # self_cognition 如"我运行在一台笔记本电脑上：…当前可以行动…"）
        body_hint = None
        if isinstance(perception.get("body_state"), str):
            body_hint = perception["body_state"]
        self_hint = None
        _sc = perception.get("self_cognition")
        if isinstance(_sc, dict) and isinstance(_sc.get("description"), str):
            self_hint = _sc["description"]
        # [手机硬件网关] 屏幕内容提示：GuiUnderstanding 提供的屏幕文本化描述
        # （手机屏幕 UI 树 → 文本 → 全脑感知语义；零 VLM，XML Kernel 路线）
        screen_hint = None
        _scr = perception.get("screen")
        if isinstance(_scr, str) and _scr.strip():
            screen_hint = _scr.strip()[:300]
        # [感知延伸 v1.1.0] 双画面通道：场景（scene）+ 操作界面（control）——
        # HUD 分屏给模型：左=场景画面（无人机/摄像头 RTSP），右=操作界面（手机录屏 APP UI）。
        # 各自独立转译（文本摘要直接采用 / 帧走视觉标签），合并注入全脑语义。
        scene_hint = None
        scene_attended = None
        _scene = perception.get("scene")
        if isinstance(_scene, str) and _scene.strip():
            scene_hint = _scene.strip()[:300]
            self._last_scene_hint = scene_hint
        elif _scene is not None:
            # [帧注意力门控 2026-08-21] 帧形态先判新颖度：novel → 转译 + 更新缓存；
            # 忽略（重复/静止）→ 沿用上轮语义（不刷新不浪费转译）+ 进背景记忆。
            try:
                if self._att_gate is None:
                    from common.L4_0_engines.cognitive.frame_attention_gate import (
                        FrameAttentionGate)
                    try:
                        self._att_gate = FrameAttentionGate.get_instance()
                    except Exception as _ge:  # noqa: BLE001 — L8 门控不可用
                        self._att_gate = False
                if self._att_gate:
                    _j = self._att_gate.judge(_scene, key="scene")
                    if _j.get("novel"):
                        scene_hint = self._detect_labels(_scene)
                        self._last_scene_hint = scene_hint
                        scene_attended = True
                    else:
                        scene_hint = self._last_scene_hint  # 忽略：沿用上轮语义
                        scene_attended = False
                        self._att_gate.store(_scene, key="scene",
                                             score=_j.get("score", 0.0))
                else:
                    scene_hint = self._detect_labels(_scene)
                    self._last_scene_hint = scene_hint
            except Exception as _se:  # noqa: BLE001 — L8 门控异常 → 直接转译零回归
                scene_hint = self._detect_labels(_scene)
                self._last_scene_hint = scene_hint
        control_hint = None
        control_attended = None
        _ctl = perception.get("control")
        if isinstance(_ctl, str) and _ctl.strip():
            control_hint = _ctl.strip()[:300]
            self._last_control_hint = control_hint
        elif _ctl is not None:
            try:
                if self._att_gate is None:
                    from common.L4_0_engines.cognitive.frame_attention_gate import (
                        FrameAttentionGate)
                    try:
                        self._att_gate = FrameAttentionGate.get_instance()
                    except Exception as _ge:  # noqa: BLE001 — L8
                        self._att_gate = False
                if self._att_gate:
                    _jc = self._att_gate.judge(_ctl, key="control")
                    if _jc.get("novel"):
                        control_hint = self._detect_labels(_ctl)
                        self._last_control_hint = control_hint
                        control_attended = True
                    else:
                        control_hint = self._last_control_hint
                        control_attended = False
                        self._att_gate.store(_ctl, key="control",
                                             score=_jc.get("score", 0.0))
                else:
                    control_hint = self._detect_labels(_ctl)
                    self._last_control_hint = control_hint
            except Exception as _ce:  # noqa: BLE001 — L8 门控异常 → 直接转译零回归
                control_hint = self._detect_labels(_ctl)
                self._last_control_hint = control_hint
        # [感知可信度门控 2026-08-21] 三线验证：双画面通道与感知一致性 → hud_trusted。
        # 消费方：决策层执行前检查 hud_trusted=False → 感知不可信不执行/重感知；
        # None（验证不可用）→ 放行原行为零回归。验证结果只作门控标记不入语义文本。
        verification = None
        hud_trusted = None
        try:
            if scene_hint or control_hint:
                if self._verifier is None:
                    from common.L4_0_engines.cognitive.perception_verifier import (
                        PerceptionVerifier)
                    try:
                        self._verifier = PerceptionVerifier(threshold=0.5)
                    except Exception as _ve:  # noqa: BLE001 — L8 验证器构建失败
                        self._verifier = False
                if self._verifier:
                    _scene_frame = None if isinstance(_scene, str) else _scene
                    verification = self._verifier.verify(
                        _scene_frame, scene_hint, control_hint)
                    hud_trusted = (verification.get("passed")
                                   if verification else None)
        except Exception as e:  # noqa: BLE001 — L8 验证门控不可用 → 零回归
            logger.warning("translate 执行失败: %s", e)
            verification = None
            hud_trusted = None
        self.decay()  # 每次转译调用退火一步

        perception["_hud"] = {
            "vision_hint": vision_hint,
            "audio_hint": audio_hint,
            "text_hint": text_hint,
            "elements_hint": elements_hint,  # [2026-08-22] 坐标化元素（文字+坐标）
            "video_hint": video_hint,
            "camera_hint": camera_hint,
            "network_hint": network_hint,
            "body_hint": body_hint,          # [P101] 体态/触觉（本体感知）
            "self_hint": self_hint,          # [P101] 自我认知（我是谁/能否行动）
            "screen_hint": screen_hint,      # [手机硬件网关] 手机屏幕内容（GUI 理解）
            "scene_hint": scene_hint,        # [感知延伸 v1.1.0] 场景画面通道（RTSP 场景）
            "control_hint": control_hint,    # [感知延伸 v1.1.0] 操作界面通道（APP UI 录屏）
            "verification": verification,    # [感知可信度门控] 三线验证结果（None=L8 放行）
            "hud_trusted": hud_trusted,      # [感知可信度门控] 感知可信标记（None=放行）
            "attended": {"scene": scene_attended,
                         "control": control_attended},  # [帧注意力门控] 注意标记
            "hint_ratio": self._hint_ratio,
            "hud_active": bool(self._hint_ratio > 0 and (  # 显式 bool（and 链短路会返回字符串真值）
                vision_hint or audio_hint or text_hint or elements_hint
                or video_hint
                or camera_hint or network_hint or body_hint or self_hint
                or screen_hint or scene_hint or control_hint)),
        }
        # [TFT-01] 感知条件化配对：缓存最近一次转译的感知摘要文本快照（轻量，
        # 非原始帧，L10 纪律）。供 RealtimeTrainingData 作条件化 context（P87
        # 感知条件化方向）——零额外 translate 调用、零递归风险；无缓存→None 降级。
        try:
            _hud = perception["_hud"]
            _hints = []
            for _k in ("vision_hint", "audio_hint", "text_hint", "elements_hint",
                       "video_hint",
                       "camera_hint", "network_hint", "body_hint", "self_hint",
                       "screen_hint", "scene_hint", "control_hint"):
                _v = _hud.get(_k)
                if isinstance(_v, str) and _v.strip():
                    _hints.append(_v.strip())
            self._last_hud_text = ("感知：" + "；".join(_hints)) if _hints else None
        except Exception as e:  # noqa: BLE001 — L8 缓存失败不影响转译结果
            logger.warning("translate 执行失败: %s", e)
            self._last_hud_text = None
        return perception

    def get_last_hud_text(self) -> Optional[str]:
        """[TFT-01] 最近一次转译的感知摘要文本（供感知条件化配对 context）"""
        return getattr(self, "_last_hud_text", None)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "PerceptionHud (Phase 8-耦合-HUD)",
            "hint_ratio": self._hint_ratio,
            "hint_calls": self._hint_calls,
            "yolo": self._activation["yolo"],
            "stt": self._activation["stt"],
            "network": self._activation["network"],
            "virtual_screen": self._activation["virtual_screen"],
            "ocr": self._activation["ocr"],
            "video": self._activation["video"],
            "camera_video": self._activation.get("camera_video", {}),
        }


__all__ = ["PerceptionHud", "HUD_INITIAL_HINT_RATIO", "HUD_DECAY_PER_CALL"]
