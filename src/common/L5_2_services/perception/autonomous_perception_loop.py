# -*- coding: utf-8 -*-
"""
自动感知主循环（魄侧）— [P558 续]

职责: 周期性采集视觉源（默认桌面截图，无需用户上传/摄像头），
      经 YOLO 检测 → 认知矩阵更新 → 概念流，打通"视觉数据 → 认知核心"链路。

数据流: 视觉源(桌面截图/摄像头) → VisualPerceptionAdapter.detect()
       → DetectedObject[] → CognitiveMatrixCore.update()（感知入态）
       → generate_concept_stream()（概念流）

配置驱动（规则 E/P363）：所有运行参数来自 configs/common/registries/
autonomous_perception.yaml（config_router 自动扫描注册短名），代码不硬编码。
装配失败/异常 → 降级不 crash（L8）；enabled=false 不启动（安全）。

复用（P326 前置检查已过，quick_reference.yaml 无同类"自动感知循环"组件）:
  - VisualPerceptionAdapter（YOLO 检测，L4_0_engines/cognitive/perception/adapters/visual.py）
  - CognitiveMatrixCore（认知矩阵，L4_1_models/matrix/core.py，P558 已实现概念流/解码）
  - capture_screen（桌面截图，L2_0_tools/vision/io.py）
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger("AutonomousPerceptionLoop")


class _PerceptionVectorEncoder:
    """感知向量编码器（'text' 编码器覆盖用）

    CognitiveMatrixCore.update() 内部走 encode(encoder_name='text')；
    注册表装配的 text 编码器是 embedding（期待 token 索引，类型不符）。
    本适配器把浮点感知向量（numpy/tensor）转 float32 展平——感知数据真实入态。
    """

    def encode(self, data: Any):
        import numpy as np
        import torch
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().float().flatten()
        return torch.from_numpy(
            np.asarray(data, dtype=np.float32)).float().flatten()

    def forward(self, data: Any):
        return self.encode(data)

# [P327] 配置路由优先；路由不可用时降级为直接路径（L8 自护）
_CONFIG_REL = "configs/common/registries/autonomous_perception.yaml"
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg

    _cfg_path = _get_cfg("common_registries_autonomous_perception", required=False) \
        or _get_cfg("autonomous_perception", required=False)
    _CONFIG_PATH = _cfg_path if _cfg_path else str(PROJECT_ROOT / _CONFIG_REL)
except Exception:  # noqa: BLE001 — L8 路由不可用保留降级路径
    _CONFIG_PATH = str(PROJECT_ROOT / _CONFIG_REL)


def _load_config() -> Dict[str, Any]:
    """读取 autonomous_perception 配置段（缺失/损坏 → 空 dict → 用缺省）"""
    try:
        if os.path.exists(_CONFIG_PATH):
            import yaml
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("autonomous_perception", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8 配置降级
        logger.warning("自动感知循环配置加载失败（用缺省）: %s", e)
    return {}


class AutonomousPerceptionLoop(BaseSingleton):
    """自动感知主循环（魄侧后台线程，单例）

    配置驱动参数（autonomous_perception.yaml）:
      enabled / interval_s / vision.source / vision.conf_threshold
      / vision.max_detections / vision.min_area_ratio / cognitive.write_matrix
      / cognitive.residual_weight / cognitive.concept_fallback / safety.*
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self._cfg: Dict[str, Any] = cfg
        self.ok = False
        self.failed_reason: Optional[str] = None

        self.enabled = bool(cfg.get("enabled", False))
        self.interval_s = max(1.0, float(cfg.get("interval_s", 5.0)))
        self.narrative = bool(cfg.get("narrative", True))

        vision_cfg = cfg.get("vision", {}) or {}
        self.vision_source = str(vision_cfg.get("source", "desktop_screenshot"))
        self.conf_threshold = float(vision_cfg.get("conf_threshold", 0.25))
        self.max_detections = max(1, int(vision_cfg.get("max_detections", 8)))
        self.min_area_ratio = float(vision_cfg.get("min_area_ratio", 0.005))
        self.grayscale_augment = bool(vision_cfg.get("grayscale_augment", False))

        cog_cfg = cfg.get("cognitive", {}) or {}
        self.write_matrix = bool(cog_cfg.get("write_matrix", True))
        self.residual_weight = float(cog_cfg.get("residual_weight", 0.3))
        self.concept_fallback = str(cog_cfg.get("concept_fallback", "未知"))

        aud_cfg = cfg.get("audio", {}) or {}
        self.audio_enabled = bool(aud_cfg.get("enabled", False))
        self.audio_duration_s = max(0.2, float(aud_cfg.get("duration_s", 1.0)))
        self.audio_sample_rate = int(aud_cfg.get("sample_rate", 16000))
        self.audio_channels = max(1, int(aud_cfg.get("channels", 1)))
        self.audio_rms_gate = float(aud_cfg.get("rms_gate", 0.005))

        safe_cfg = cfg.get("safety", {}) or {}
        self.max_tick_cpu_s = float(safe_cfg.get("max_tick_cpu_s", 0.5))
        self.log_detections = bool(safe_cfg.get("log_detections", True))
        self.errors_before_stop = max(1, int(safe_cfg.get("errors_before_stop", 10)))

        # 运行态
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._vision_adapter: Any = None
        self._cognitive_core: Any = None
        self._audio_interface: Any = None
        self._last_audio_features: Optional[Dict[str, float]] = None
        self._last_perception_event: Optional[Dict[str, Any]] = None
        self._event_lock = threading.Lock()
        self._tick_count = 0
        self._detection_count = 0
        self._concept_count = 0
        self._error_count = 0
        self._last_detections: List[Dict[str, Any]] = []
        self._last_concepts: List[str] = []
        self._started_at: Optional[float] = None
        self._last_tick_ms = 0.0

        if not self.enabled:
            self.failed_reason = "autonomous_perception.enabled=false（配置关闭）"
            logger.warning("自动感知循环未启用（enabled=false）")
            return

        # [P562-真流式] 感知→训练直连开关（默认开；训练侧感知批优先消费）
        self._feed_training = bool(cfg.get("feed_training", True))
        self._last_sensory_vec = None

        # 懒加载视觉适配器（YOLO）——权重缺失走无检测降级，不阻断循环
        # （detect 未加载返回空；权重解析复用 WeightRegistry，P326 复用机制）
        try:
            from common.L4_0_engines.cognitive.perception.adapters.visual import (
                VisualPerceptionAdapter,
            )
            self._vision_adapter = VisualPerceptionAdapter()
            loaded = False
            try:
                from common.L2_0_tools.modeling.weights.weight_registry import (
                    WeightRegistry,
                )
                _wr = WeightRegistry()
                _wr.load()
                _preferred = _wr.resolve_model("yolo")
                if _preferred and self._vision_adapter.load_model(_preferred):
                    loaded = True
            except Exception as _we:  # noqa: BLE001 — L8 注册表降级
                logger.debug("WeightRegistry 解析失败，回退默认路径: %s", str(_we)[:60])
            if not loaded:
                loaded = self._vision_adapter.load_model()
            if not loaded:
                # 检测权重缺失不再整体禁用循环：detect() 在未加载时已安全返回 []，
                # 视觉帧采集、音频、叙述、认知矩阵与事件发布照常运行（无检测诚实
                # 降级，detections 恒空，不伪造目标框）。
                logger.warning(
                    "自动感知循环: YOLO 权重未加载（yolov8n.pt 未找到），"
                    "进入无检测降级模式（detections 恒空，其余三模态照常）")
        except Exception as e:  # noqa: BLE001 — L8 装配降级
            self.failed_reason = f"视觉适配器装配失败: {e}"
            logger.warning("自动感知循环: %s", self.failed_reason)
            return

        # 懒加载认知矩阵（P558 已实现概念流/解码器；零参构造可成功）
        try:
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            self._cognitive_core = CognitiveMatrixCore()
            # [P558] 编解码器装配：
            # ⚠️ 不做 load_components_from_registry()——它 create_instance 会触发
            # SelfAssemblingModel.__init__ → _detect_hardware → WMI 摄像头探测
            # （subprocess 同步查询，无摄像头机器上实测挂起 45s+，P560 §5.5）。
            # 本实例独立装配：感知向量编码器覆盖 'text'（浮点向量入态）
            # + concept_decoder 注册为 'text' 解码器（概念流真实生成，词表内置）。
            # 与 phases.py/whole_brain_system_init.py 同款手动装配模式。
            self._cognitive_core.register_encoder(
                "text", _PerceptionVectorEncoder(), "text")
            _cd = getattr(self._cognitive_core, "concept_decoder", None)
            if _cd is not None and not (
                getattr(self._cognitive_core, "_decoders", {}) or {}
            ).get("text"):
                self._cognitive_core.register_decoder("text", _cd, "text")
        except Exception as e:  # noqa: BLE001 — L8 装配降级
            self.failed_reason = f"认知矩阵装配失败: {e}"
            logger.warning("自动感知循环: %s", self.failed_reason)
            return

        self.ok = True
        logger.info(
            "自动感知循环激活: source=%s interval=%.0fs conf=%.2f",
            self.vision_source, self.interval_s, self.conf_threshold,
        )

    # ── 运行控制 ────────────────────────────────────────────

    def start(self) -> Dict[str, Any]:
        """启动后台感知线程（幂等；未就绪/已运行 → 直接返回）"""
        if not self.ok:
            return {"ok": False, "reason": self.failed_reason or "循环不可用"}
        if self._thread is not None and self._thread.is_alive():
            return {"ok": True, "already_running": True}
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="autonomous_perception_loop")
        self._thread.start()
        self._started_at = time.time()
        logger.info("自动感知循环已启动（daemon 线程）")
        return {"ok": True, "started": True}

    def stop(self) -> Dict[str, Any]:
        """停止后台感知线程"""
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        logger.info("自动感知循环已停止")
        return {"ok": True, "stopped": True}

    # ── 主循环 ──────────────────────────────────────────────

    def _run(self) -> None:
        """后台感知主循环：按 interval_s 周期 tick"""
        while not self._stop_evt.is_set():
            # [P502-v10i] 装配等待：订阅装配完成前不 tick——
            # 订阅者 native（cv2/YOLO/audio）首次加载与感知 tick（YOLO 推理）
            # 并发 → 0xc06d007f DLL 序数错误（09:54/10:00 实测崩点）。感知循环
            # 等 SubscriptionManager._running=True（订阅全完成）后才 tick，
            # 消除订阅窗口的 native 并发。配置驱动 wait_for_subscriptions
            # （默认 true）；订阅管理器不可用 → 降级不阻塞感知（独立运行场景）。
            if self._cfg.get("wait_for_subscriptions", True):
                try:
                    from common.L4_0_engines.cognitive.perception.subscription import (
                        PerceptionSubscriptionManager)
                    _sm = PerceptionSubscriptionManager.get_instance()
                    if not getattr(_sm, "_running", False):
                        if self._stop_evt.wait(1.0):
                            break
                        continue
                except Exception as e:
                    logger.debug("_run 操作失败: %s", e)
            t0 = time.perf_counter()
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 — L8 循环自护
                self._error_count += 1
                logger.warning("感知 tick 错误#%d: %s", self._error_count, str(e)[:160])
            elapsed = time.perf_counter() - t0
            self._last_tick_ms = round(elapsed * 1000, 1)

            # 连续错误自停（防空转烧电）
            if self._error_count >= self.errors_before_stop:
                logger.warning(
                    "自动感知循环连续错误 %d 次，自停（errors_before_stop）",
                    self._error_count,
                )
                break

            # 预算控制：tick 超时 → 等待更长（防感知拖垮主线程）
            sleep_s = max(0.5, self.interval_s - elapsed)
            if self._stop_evt.wait(sleep_s):
                break

    def _tick(self) -> None:
        """一次感知周期：采集视觉 → YOLO 检测 → 认知矩阵更新 → 概念流"""
        self._tick_count += 1
        logger.debug("感知 tick#%d 开始 (source=%s)", self._tick_count, self.vision_source)

        frame = self._capture_vision()
        detections: List[Dict[str, Any]] = []
        if frame is None:
            # 视觉源不可用（黑帧/截图失败）不再阻断整轮：视觉降级为空，
            # 音频与文字仍自主采集并发布，保持闭环活着（避免单点卡死三模态）。
            logger.debug("感知 tick#%d: 视觉源不可用，视觉降级继续", self._tick_count)
        else:
            # YOLO 检测（verbose=False，不污染日志）
            objects = self._vision_adapter.detect(frame, conf_threshold=self.conf_threshold)
            # 面积过滤 + 置信度取前 N
            filtered = [
                o for o in objects if o.area_ratio >= self.min_area_ratio
            ][: self.max_detections]

            detections = [
                {
                    "class": o.class_name,
                    "confidence": o.confidence,
                    "bbox": o.bbox,
                    "center": o.center,
                    "area_ratio": o.area_ratio,
                }
                for o in filtered
            ]
            self._detection_count += len(detections)
            self._last_detections = detections

            if self.log_detections and detections:
                logger.info(
                    "自动感知 tick#%d: 检测到 %d 个对象: %s",
                    self._tick_count, len(detections),
                    ", ".join(f"{d['class']}({d['confidence']})" for d in detections[:5]),
                )

            # 写入认知矩阵（感知入态）
            if self.write_matrix and self._cognitive_core is not None:
                try:
                    # 检测统计 → 感知向量（概念热编码 + 置信度聚合）
                    sensory_vec = self._build_sensory_vector(detections)
                    self._last_sensory_vec = sensory_vec  # [P562-真流式] 供训练直连
                    self._cognitive_core.update(sensory_vec)
                except Exception as e:  # noqa: BLE001 — L8 矩阵写入降级
                    logger.debug("认知矩阵更新失败: %s", str(e)[:80])

            # 概念流（矩阵真实生成——P558 机制）
            self._refresh_concepts()

        # [P558续] dashboard 可观测性：状态发布到 server_runtime.json
        # （dashboard 已读该文件；不侵入 dashboard 源码）
        self._publish_runtime_status()

        # [P562-真流式] 感知数据直进训练数据源（配置门控 feed_training）
        self._feed_training_to_rtd()

        # 三模态自主探测：音频特征 + 文字叙述，统一组装事件（/ws/perception 消费）
        audio_features = self._capture_audio_features()
        self._last_audio_features = audio_features
        logger.debug(
            "感知 tick#%d: 音频采集=%s 检测数=%d",
            self._tick_count,
            "OK" if audio_features else "None",
            len(detections),
        )
        narrative = (
            self._build_narrative(detections, audio_features)
            if self.narrative else ""
        )
        self._publish_perception_event(detections, audio_features, narrative)
        logger.debug("感知 tick#%d: 事件已发布", self._tick_count)

    def _feed_training_to_rtd(self) -> None:
        """[P562-真流式] 感知 tick 检测向量直接进实时训练数据源（rtd）。

        检测感知向量（256D 概念热编码+置信度，真实语义）→ feed_output_feedback
        入队 → ServeTrainCoordinator._build_training_batch 感知批优先消费——
        训练消化最新感知，无攒批等待。配置门控 feed_training（默认 true）；
        无检测/rtd 不可用 → 显式跳过（不喂空向量、不伪造）。L8：注入失败不崩感知。
        """
        if not getattr(self, "_feed_training", True):
            return
        vec = getattr(self, "_last_sensory_vec", None)
        if vec is None or not self._last_detections:
            return
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import (
                RealtimeTrainingData,
            )
            rtd = RealtimeTrainingData.get_instance()
            if rtd is None:
                return
            concepts = ", ".join(
                d.get("class", "?") for d in self._last_detections[:8])
            rtd.feed_output_feedback(
                "vision", vec,
                meta={"text": "感知: " + concepts,
                      "source": "autonomous_perception",
                      "_kind": "perception"})
        except Exception as e:  # noqa: BLE001 — L8 训练源不可用不影响感知
            logger.debug("感知→训练注入失败: %s", str(e)[:80])

    # ── 视觉采集 ────────────────────────────────────────────

    def _capture_vision(self) -> Optional[Any]:
        """按配置的视觉源采集一帧（desktop_screenshot / camera）

        注意：detect() 期望 BGR 序（视觉适配器按 cv2 约定）；
        capture_screen 返回 RGB → 需转换。camera 走适配器自带路径。
        """
        if self.vision_source == "camera":
            try:
                return self._vision_adapter._capture_frame()
            except Exception as e:  # noqa: BLE001 — L8 降级
                logger.debug("摄像头采集失败: %s", str(e)[:80])
                return None

        # 默认/桌面截图
        try:
            from common.L2_0_tools.vision.io import capture_screen
            frame = capture_screen()
            if frame is None:
                return None
            # mss 返回 RGB → 转 BGR（YOLO 训练序）
            import cv2
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("桌面截图采集失败: %s", str(e)[:80])
            return None

    # ── 音频采集 ────────────────────────────────────────────

    def _get_audio_interface(self) -> Any:
        """懒加载 AudioInterface（无 sounddevice/设备时返回 None，不崩）"""
        if self._audio_interface is not None:
            return self._audio_interface
        try:
            from common.L0_0_adapters.hardware.audio import AudioInterface
            self._audio_interface = AudioInterface(
                sample_rate=self.audio_sample_rate,
                channels=self.audio_channels,
            )
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("音频接口装配失败: %s", str(e)[:80])
            self._audio_interface = None
        return self._audio_interface

    def _capture_audio_features(self) -> Optional[Dict[str, float]]:
        """同步录短块环境音 → 声学特征（rms/zcr/centroid/flatness）。

        无设备/录音失败/静音 → 返回 None（不伪造、不喂空）。
        """
        if not self.audio_enabled:
            return None
        try:
            import numpy as np
            ai = self._get_audio_interface()
            if ai is None:
                return None
            data = ai.record(self.audio_duration_s)
            if data is None:
                return None
            x = np.asarray(data, dtype=np.float32).flatten()
            if x.size == 0:
                return None
            rms = float(np.sqrt(np.mean(np.square(x))))
            if rms < self.audio_rms_gate:
                return None  # 静音，不生成声音事件
            zcr = float(np.mean(
                np.abs(np.diff(np.signbit(x).astype(np.int8)))))
            spec = np.abs(np.fft.rfft(x)) + 1e-9
            freqs = np.fft.rfftfreq(x.size, d=1.0 / self.audio_sample_rate)
            centroid = float((spec * freqs).sum() / spec.sum())
            geo = float(np.exp(np.mean(np.log(spec)))
                       / (float(np.mean(spec)) + 1e-9))
            return {
                "rms": rms,
                "zcr": zcr,
                "centroid": centroid,
                "flatness": float(min(max(geo, 0.0), 1.0)),
                "level": float(min(rms * 5.0, 1.0)),
            }
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("环境音采集失败: %s", str(e)[:80])
            return None

    # ── 文字叙述与三模态事件 ────────────────────────────────

    def _build_narrative(
        self,
        detections: List[Dict[str, Any]],
        audio_features: Optional[Dict[str, float]],
    ) -> str:
        """把视觉检测与环境音合成一句中文感知叙述（文字模态）"""
        if detections:
            names: List[str] = []
            for d in detections:
                nm = d.get("class", "?")
                if nm not in names:
                    names.append(nm)
            visual_part = "看到" + "、".join(names[:5])
        else:
            visual_part = "画面中没有识别到明显对象"
        audio_part = "听到环境声音" if audio_features else "周围较安静"
        return visual_part + "，" + audio_part + "。"

    def _publish_perception_event(
        self,
        detections: List[Dict[str, Any]],
        audio_features: Optional[Dict[str, float]],
        narrative: str,
    ) -> None:
        """统一组装三模态感知事件，供 /ws/perception 主动推送消费"""
        event = {
            "type": "perception",
            "ts": time.time(),
            "tick": self._tick_count,
            "vision": {"detections": detections, "count": len(detections)},
            "audio": audio_features,
            "text": narrative,
        }
        with self._event_lock:
            self._last_perception_event = event

    def get_last_event(self) -> Optional[Dict[str, Any]]:
        """读取最新三模态感知事件（WS 线程安全调用）"""
        with self._event_lock:
            return dict(self._last_perception_event) if self._last_perception_event else None

    # ── 认知通道 ────────────────────────────────────────────

    def _build_sensory_vector(self, detections: List[Dict[str, Any]]) -> Any:
        """检测结果 → 感知向量（概念热编码 + 置信度聚合）

        256 维（对齐 CognitiveMatrixCore.entity_dim）：
          [0:80]   概念索引热编码（常见 COCO 类别槽位）
          [80:84]  置信度统计（max/mean/top3 mean/检测数）
          [84:256] 零填充
        """
        import numpy as np

        vec = np.zeros(256, dtype=np.float32)
        if not detections:
            return vec

        # 概念槽位：用 class 名 hash 落到 0-79（确定性，非随机）
        for d in detections:
            idx = (abs(hash(d["class"])) % 80)
            vec[idx] = max(vec[idx], float(d["confidence"]))

        confs = [float(d["confidence"]) for d in detections]
        vec[80] = max(confs)
        vec[81] = float(np.mean(confs))
        vec[82] = float(np.mean(sorted(confs, reverse=True)[:3]))
        vec[83] = float(len(confs))
        return vec

    def _refresh_concepts(self) -> None:
        """从认知矩阵生成概念流（P558 机制：真实前向生成）

        generate_concept_stream 返回 dict（text/world_model_active/...）：
        概念流文本在 stream['text']。
        """
        if self._cognitive_core is None:
            return
        try:
            stream = self._cognitive_core.generate_concept_stream(max_len=8)
            if isinstance(stream, dict):
                text = stream.get("text", "") or ""
                chars = list(text)
                self._last_concepts = chars[:8]
                self._concept_count += len(chars)
        except Exception as e:  # noqa: BLE001 — L8 概念流降级
            logger.debug("概念流生成失败: %s", str(e)[:80])

    def _publish_runtime_status(self) -> None:
        """[P558续] dashboard 可观测性：状态发布到 server_runtime.json

        复用 dashboard_runtime 的 read/路径函数（纯标准库，无路由上下文）；
        写入 autonomous_perception 子键——dashboard 已读该文件（跨进程），
        桌面端无需改 dashboard 源码即可观察感知循环。L8：写失败不崩。
        """
        try:
            from common.L5_2_services.api.stream.server.dashboard_runtime import (
                read_runtime_status,
                runtime_status_path,
            )
            path = runtime_status_path()
            if not path:
                return
            import json
            import os
            import time
            os.makedirs(os.path.dirname(path), exist_ok=True)
            existing = read_runtime_status()
            existing["autonomous_perception"] = {
                "ok": self.ok,
                "enabled": self.enabled,
                "source": self.vision_source,
                "interval_s": self.interval_s,
                "ticks": self._tick_count,
                "detections_total": self._detection_count,
                "concepts_generated": self._concept_count,
                "errors": self._error_count,
                "last_tick_ms": self._last_tick_ms,
                "last_detections": [
                    {"class": d.get("class"), "confidence": d.get("confidence")}
                    for d in self._last_detections[:5]
                ],
                "last_concepts": self._last_concepts[:8],
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, indent=2)
        except Exception as e:  # noqa: BLE001 — L8 发布降级
            logger.debug("感知状态发布失败: %s", str(e)[:80])

    # ── 状态/统计 ───────────────────────────────────────────

    def get_state(self) -> Dict[str, Any]:
        """当前循环状态（可观测性：dashboard/日志）"""
        return {
            "ok": self.ok,
            "enabled": self.enabled,
            "source": self.vision_source,
            "interval_s": self.interval_s,
            "ticks": self._tick_count,
            "detections_total": self._detection_count,
            "concepts_generated": self._concept_count,
            "errors": self._error_count,
            "last_tick_ms": self._last_tick_ms,
            "last_detections": self._last_detections[:5],
            "last_concepts": self._last_concepts[:8],
            "started_at": self._started_at,
            "failed_reason": self.failed_reason,
        }
