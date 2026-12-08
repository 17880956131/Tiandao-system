"""
感知数据桥 — 将摄像头/虚拟屏数据持续注入学习模型

核心职责:
  1. 定时截取虚拟屏画布 → 提取 256D 特征向量 → 注入意识矩阵
  2. 认知闭环 drift/verdict → 自动触发 learn_orchestrator 修正学习
  3. 摄像头帧 → YOLO检测 → embodied_learn_loop → KG注入

运行模式:
  - 后台线程，每隔 DATA_INTERVAL_S 秒执行一次
  - 挂载到 stream_server 的 STATE 和 _get_system_singleton()

订阅方式:
  - 配置驱动（推荐）：通过 perception_subscription_manager 管理订阅
  - 降级模式：直接从 UnifiedSensorPool 获取数据（向后兼容）
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
import traceback
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L3_0_base.base.module.system_registry import get_system
from common.L1_0_definitions.constants.path_constants import config_get

_logger = get_logger("perception_bridge")

# [告警去重] 意识矩阵未就绪：首次 ERROR 带累计次数，稳态每 N 次降频一条 WARNING，
# 恢复就绪打一条 INFO；抑制每感知 tick 重复 WARNING 噪音。模块内局部常量，不走配置。
_CS_MISS_LOG_EVERY = 300


class PerceptionBridge(BaseModule):
    def __init__(self):
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._interval_s = config_get('training', 'perception_bridge_interval_s', default=5.0)
        self._stats: Dict[str, Any] = {
            "frames_processed": 0,
            "canvas_snapshots": 0,
            "drift_events": 0,
            "learn_cycles": 0,
            "last_activity": "",
            # 新增：注入状态追踪
            "last_inject_time": 0,
            "last_inject_success": False,
            "injection_count": 0,
            "injection_fail_count": 0,
            "multimodal_injections": 0,
        }
        self._last_screen_hash: str = ""
        # [告警去重] 意识矩阵未就绪状态机：prev 就绪标记 + 累计未就绪注入计数
        self._cs_ready_prev: bool = True
        self._cs_miss_count: int = 0

    def start(self, state: Dict = None, interval_s: float = None, use_config_manager: bool = True):
        """
        启动感知数据桥

        Args:
            state: 系统状态字典（可选，向后兼容）
            interval_s: 感知分析间隔
            use_config_manager: 是否使用配置管理器（推荐True）
        """
        if self._running:
            return
        if interval_s is not None:
            self._interval_s = interval_s
        self._running = True

        # 配置驱动的订阅方式（推荐）
        if use_config_manager:
            try:
                from common.L4_0_engines.cognitive.perception.subscription import get_subscription_manager
                mgr = get_subscription_manager()
                if mgr._running:
                    status = mgr.get_subscriber_status("perception_bridge")
                    if status and status.get("state") == "active":
                        _logger.info("[Bridge] ✅ 已通过订阅管理器激活")
                    else:
                        _logger.warning("[Bridge] ⚠️ 订阅管理器中 perception_bridge 未就绪")
                else:
                    # [2026-10-08 时序自适应] 订阅管理器未运行 → 主动初始化订阅管道
                    # （与 camera_eye P493 同款；bootstrap 幂等，重复调用被模块级
                    # _bridge_initialized 拦截）。不单纯降级——订阅是感知数据链路
                    # 的正规通道，未初始化=真实功能缺失，先尝试拉起再降级。
                    try:
                        from common.L5_2_services.perception.subscription.bridge import (
                            bootstrap_subscriptions,
                        )
                        _rep = bootstrap_subscriptions()
                        if _rep.get("initialized"):
                            _logger.info("[Bridge] ✅ 订阅管理器已自适应初始化")
                            _mgr2 = get_subscription_manager()
                            _st = _mgr2.get_subscriber_status("perception_bridge")
                            if _st and _st.get("state") == "active":
                                _logger.info("[Bridge] ✅ 已通过订阅管理器激活（自适应初始化）")
                            else:
                                _logger.warning(
                                    "[Bridge] ⚠️ 订阅管道已初始化但 perception_bridge 未活跃")
                        else:
                            _logger.warning(
                                "[Bridge] 订阅管道初始化失败: %s，使用降级模式",
                                _rep.get("error", _rep))
                    except Exception as _e:
                        _logger.warning("[Bridge] 自适应初始化订阅失败: %s，使用降级模式", _e)
            except Exception as e:
                _logger.warning("[Bridge] 配置管理器订阅检查失败: %s", e)

        def _loop():
            _logger.info("[Bridge] 感知数据桥启动 (间隔 %.1fs)", self._interval_s)
            while self._running:
                try:
                    # 兼容两种模式：传入state或从管理器获取
                    current_state = state
                    if current_state is None:
                        sys = get_system()
                        if sys:
                            current_state = getattr(sys, '_perception_state', {})
                    self._tick(current_state or {})
                except Exception as e:
                    _logger.debug("[Bridge] tick error: %s", e)
                time.sleep(self._interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True, name="perception-bridge")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        _logger.info("[Bridge] 感知数据桥已停止 | 帧:%d 画布:%d drift:%d 学习:%d",
                    self._stats["frames_processed"],
                    self._stats["canvas_snapshots"],
                    self._stats["drift_events"],
                    self._stats["learn_cycles"])

    # ═════════════════════════════════════════════════

    def _tick(self, state: Dict):
        vs = state.get("virtual_screen")
        loop = state.get("cognitive_loop")

        # 1. 虚拟屏画布 → 256D → 意识矩阵注入
        if vs is not None:
            try:
                canvas = vs.snapshot()
                feature = self._canvas_to_feature(canvas)
                self._inject_into_consciousness(feature, label="virtual_screen")
                self._stats["canvas_snapshots"] += 1
                self._stats["last_activity"] = "canvas→consciousness"
            except Exception as e:
                _logger.debug("[perception-bridge] canvas snapshot失败: %s", e)

        # 2. 多模态感知: 从 UnifiedSensorPool 订阅多 topic (camera/audio/touch)
        try:
            multimodal_feat = self._collect_multimodal_from_pool()
            if multimodal_feat is not None:
                self._inject_into_consciousness(multimodal_feat, label="multimodal_pool")
                self._stats["multimodal_pushes"] = self._stats.get("multimodal_pushes", 0) + 1
                self._stats["last_activity"] = "multimodal→consciousness"
        except Exception as e:
            _logger.debug("[perception-bridge] 多模态聚合失败: %s", e)

        # 3. 认知闭环 drift 监控 → 触学习修正
        if loop is not None:
            try:
                if hasattr(loop, '_loop_count') and loop._loop_count > 0:
                    drift = self._get_last_drift(loop)
                    if drift is not None and drift > 0.15:
                        self._stats["drift_events"] += 1
                        self._stats["last_activity"] = f"drift={drift:.3f}→learn"
                        self._trigger_correction_learn(state, loop)
            except Exception as e:
                _logger.debug("[perception-bridge] drift检查失败: %s", e)

        # 4. 需求涌现: 意识状态 → DemandEngine → 自然语言目标
        try:
            sys = _get_cached_system()
            if sys and sys.learn_orchestrator and self._stats.get("canvas_snapshots", 0) % 3 == 0:
                new_goals = sys.learn_orchestrator.run_emerge_demands()
                if new_goals:
                    self._stats["demand_emerge_count"] = self._stats.get("demand_emerge_count", 0) + len(new_goals)
                    self._stats["last_emerged_goal"] = new_goals[0][:80]
        except Exception as e:
            _logger.debug("[perception-bridge] demand涌现失败: %s", e)

    def _collect_multimodal_from_pool(self) -> Optional[np.ndarray]:
        """从 UnifiedSensorPool 订阅多个 topic 并聚合为 256D 多模态特征"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            pool = UnifiedSensorPool.get_instance()
        except Exception as e:
            _logger.warning("_collect_multimodal_from_pool 执行失败: %s", e)
            return None

        modal_features = []

        # camera/rgb → 64D
        try:
            sf = pool.get_latest("camera/rgb")
            if sf is not None and sf.data is not None:
                frame = np.asarray(sf.data)
                if frame.dtype == np.float32 and sf.preprocessing_done:
                    frame = (frame * 255).astype(np.uint8)
                if frame.ndim == 3 and frame.shape[-1] in (3, 4):
                    # [2026-10-08 视觉语义化] 优先 VisionEncoder(CNN) 语义特征
                    # （与 camera_eye 主路径同款），替代纯像素降采样占位。
                    feat = self._camera_semantic_feature(frame)
                    if feat is None:
                        # 语义编码不可用 → 像素降采样（显式标注 fallback）
                        h, w = frame.shape[:2]
                        step_h, step_w = max(1, h // 8), max(1, w // 8)
                        small = frame[::step_h, ::step_w, ...][:8, :8, ...].reshape(-1) / 255.0
                        feat = np.zeros(64, dtype=np.float32)
                        feat[:min(small.size, 64)] = small[:64]
                        _logger.debug("[bridge-camera] 语义编码不可用，回退像素降采样")
                    modal_features.append(feat)
                else:
                    # 非图像帧（如 1D 传感数组）→ 直接降采样
                    arr = frame.reshape(-1)
                    feat = np.zeros(64, dtype=np.float32)
                    feat[:min(arr.size, 64)] = arr[:64]
                    modal_features.append(feat)
        except Exception as e:
            _logger.debug("[bridge-camera]: %s", e)

        # audio/raw → 64D
        try:
            sf = pool.get_latest("audio/raw")
            if sf is not None and sf.data is not None:
                audio = np.asarray(sf.data, dtype=np.float32).flatten()
                if audio.size > 0:
                    idx = np.linspace(0, audio.size - 1, 64, dtype=int)
                    feat = audio[idx]
                    max_amp = np.max(np.abs(feat)) + 1e-8
                    feat = feat / max_amp
                    modal_features.append(feat.astype(np.float32))
        except Exception as e:
            _logger.debug("[bridge-audio]: %s", e)

        # touch/coord + touch/pressure → 64D
        try:
            combined = np.zeros(64, dtype=np.float32)
            coord_sf = pool.get_latest("touch/coord")
            pressure_sf = pool.get_latest("touch/pressure")
            got_touch = False
            if coord_sf is not None and coord_sf.data is not None:
                arr = np.asarray(coord_sf.data, dtype=np.float32).flatten()
                combined[:min(arr.size, 8)] = arr[:8]
                got_touch = True
            if pressure_sf is not None and pressure_sf.data is not None:
                arr = np.asarray(pressure_sf.data, dtype=np.float32).flatten()
                combined[8:min(64, 8 + arr.size)] = arr[:56]
                got_touch = True
            if got_touch:
                modal_features.append(combined)
        except Exception as e:
            _logger.debug("[bridge-touch]: %s", e)

        # screen/capture → 64D
        try:
            sf = pool.get_latest("screen/capture")
            if sf is not None and sf.data is not None:
                arr = np.asarray(sf.data, dtype=np.float32).reshape(-1)
                feat = np.zeros(64, dtype=np.float32)
                n = min(arr.size, 64)
                feat[:n] = arr[:n] / 255.0
                modal_features.append(feat)
        except Exception as e:
            _logger.debug("[bridge-screen]: %s", e)

        # 没有任何数据 → 跳过
        if not modal_features:
            return None

        # 归一化每个模态并拼接
        normed = []
        for v in modal_features:
            m, s = float(np.mean(v)), float(np.std(v)) + 1e-8
            normed.append((v - m) / s)

        combined = np.concatenate(normed).astype(np.float32)
        if combined.size >= 256:
            return combined[:256]
        return np.pad(combined, (0, 256 - combined.size)).astype(np.float32)

    # ═════════════════════════════════════════════════

    def _camera_semantic_feature(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """[2026-10-08 视觉语义化] VisionEncoder(CNN L425) 提取语义特征 → 64D

        与 camera_eye._try_vision_encoder 同款机制：真实 CNN 编码（非像素占位）。
        失败返回 None（调用方显式回退像素降采样并标注）。
        """
        try:
            from common.L4_1_models.sensory.vision_encoder import VisionEncoder
            if not hasattr(self, '_vision_enc'):
                # [2026-10-08 修正] VisionEncoder 无 _warm_model 方法（幽灵方法）——
                # 旧调用抛 AttributeError 被 except 吞 → 语义特征从未生效（能运行
                # 无效果=假）。extract_features 可直接使用，无需预热。
                self._vision_enc = VisionEncoder()
            import cv2
            f = cv2.resize(frame, (224, 224))
            result = self._vision_enc.extract_features(f)
            vf = result.get("visual_features")
            if vf is None:
                return None
            arr = np.asarray(vf, dtype=np.float32).flatten()
            feat = np.zeros(64, dtype=np.float32)
            feat[:min(arr.size, 64)] = arr[:64]
            return feat.astype(np.float32)
        except Exception as e:
            _logger.debug("_camera_semantic_feature 执行失败: %s", e)
            return None

    def _canvas_to_feature(self, canvas: np.ndarray) -> np.ndarray:
        h, w = canvas.shape[:2]
        if h < 16 or w < 16:
            return np.random.randn(256).astype(np.float32) * 0.05

        small = canvas[::max(1, h // 16), ::max(1, w // 16), :]
        small = small[:16, :16, :]
        flat = small.astype(np.float32).reshape(-1)
        if flat.shape[0] < 256:
            flat = np.pad(flat, (0, 256 - flat.shape[0]), mode='constant')
        else:
            flat = flat[:256]
        flat = flat / 255.0
        return flat

    def _inject_into_consciousness(self, feature: np.ndarray, label: str = "screen_frame"):
        """
        将感知特征注入意识矩阵

        增强版：详细的日志追踪和状态反馈
        """
        inject_success = False
        error_msg = ""

        try:
            sys = _get_cached_system()
            if sys is None:
                error_msg = "系统单例未获取"
                _logger.debug("[perception-bridge] 系统未就绪, 感知数据暂存")
            elif sys.learn_orchestrator is None:
                error_msg = "learn_orchestrator 未初始化"
                _logger.debug("[perception-bridge] learn_orchestrator 未就绪")
            else:
                orch = sys.learn_orchestrator

                # [P871-6] P477 兜底对齐：learn_orchestrator.bootstrap() 未被装配调用
                # → _consciousness=None（注入断最后一步）。感知注入时按需初始化
                # 认知意识矩阵（audio.py L503-511 同款），装配失败仍走未就绪告警。
                if getattr(orch, "_consciousness", None) is None and hasattr(orch, "_bootstrap_consciousness"):
                    try:
                        orch._bootstrap_consciousness(getattr(orch, "_data_dir", ""))
                    except Exception as e:
                        _logger.debug("[Bridge] 意识矩阵按需装配失败: %s", e)

                if orch._consciousness is not None:
                    # 提取注意力
                    attn = orch._extract_attention_from_model() if hasattr(orch, '_extract_attention_from_model') else None
                    stability = orch._get_verification_stability() if hasattr(orch, '_get_verification_stability') else 0.5

                    # 获取 Hilbert 桥接器稳定性因子
                    hilbert_sf = stability
                    # [2026-10-08 稳定性来源诚实化] 日志恒显 0.500 的根因是
                    # feed 异常/未就绪被 except 吞后回落默认 0.5——默认值冒充真实
                    # 指标（规则 R：能运行无效果=假）。显式标注来源：hilbert 有效
                    # vs 默认，feed 失败原因 debug 保留可查。
                    stab_src = "default"
                    if hasattr(orch, '_hilbert_bridge') and orch._hilbert_bridge is not None:
                        try:
                            hib_result = orch._hilbert_bridge.feed(feature, concept_label=label)
                            if hib_result is not None and hasattr(hib_result, "stability_factor"):
                                hilbert_sf = float(hib_result.stability_factor)
                                stab_src = "hilbert"
                        except Exception as e:
                            _logger.debug("[Bridge] Hilbert 桥接失败(稳定性用默认): %s", e)

                    # 更新意识矩阵
                    orch._consciousness.update(
                        feature,
                        attention=attn,
                        residual=True,
                        residual_weight=hilbert_sf * 0.25
                    )

                    # [告警去重] 从未就绪恢复为就绪 → 打一条恢复日志并清零累计计数
                    if not self._cs_ready_prev:
                        _logger.info(
                            "[Bridge] ✅ 意识矩阵恢复就绪（此前累计未就绪 %d 次）",
                            self._cs_miss_count,
                        )
                        self._cs_miss_count = 0
                    self._cs_ready_prev = True

                    self._stats["frames_processed"] += 1
                    self._stats["last_inject_time"] = time.time()
                    inject_success = True

                    _logger.info(
                        "[Bridge] ✅ 意识注入成功 | 来源:%s 特征维度:%d 稳定性:%.3f(%s)",
                        label, feature.shape[-1] if hasattr(feature, 'shape') else len(feature), hilbert_sf, stab_src
                    )

                    # 通知订阅管理器
                    try:
                        from common.L4_0_engines.cognitive.perception.subscription import get_subscription_manager
                        mgr = get_subscription_manager()
                        mgr.record_injection("perception_bridge", True)
                        mgr.record_message("perception_bridge")
                    except Exception as e:
                        _logger.warning("_inject_into_consciousness 执行失败: %s", e)

                else:
                    # [告警去重] orch._consciousness is None：首次 ERROR 带累计次数，
                    # 稳态每 _CS_MISS_LOG_EVERY 次降频一条 WARNING，恢复时打 INFO。
                    error_msg = "意识矩阵未初始化"
                    self._cs_miss_count += 1
                    if self._cs_ready_prev:
                        self._cs_ready_prev = False
                        _logger.error(
                            "[Bridge] ❌ 意识矩阵未就绪（累计 #%d）— 根因见 [learn] "
                            "认知意识矩阵装配失败 ERROR 日志（未装配/装配失败）",
                            self._cs_miss_count,
                        )
                    elif self._cs_miss_count % _CS_MISS_LOG_EVERY == 1:
                        _logger.warning(
                            "[Bridge] ⚠️ 意识矩阵仍未就绪（累计 #%d，重复告警已抑制）",
                            self._cs_miss_count,
                        )

        except Exception as e:
            error_msg = f"意识注入异常: {e}"
            _logger.error("[Bridge] ❌ %s\n%s", error_msg, traceback.format_exc())

        # 更新注入状态
        if inject_success:
            self._stats["injection_count"] = self._stats.get("injection_count", 0) + 1
            self._stats["last_inject_success"] = True
        else:
            self._stats["injection_fail_count"] = self._stats.get("injection_fail_count", 0) + 1
            self._stats["last_inject_success"] = False
            self._stats["last_inject_error"] = error_msg

        # 多模态注入计数
        if "multimodal" in label:
            self._stats["multimodal_injections"] = self._stats.get("multimodal_injections", 0) + 1

    def _get_last_drift(self, loop) -> Optional[float]:
        try:
            if hasattr(loop, '_drift_history') and len(loop._drift_history) > 0:
                return float(loop._drift_history[-1])
        except Exception as e:
            _logger.warning("_get_last_drift 执行失败: %s", e)
        return None

    def _trigger_correction_learn(self, state: Dict, loop):
        drift = self._get_last_drift(loop) or 0
        sys = _get_cached_system()
        if sys is None or sys.learn_orchestrator is None:
            return

        canvas = None
        vs = state.get("virtual_screen")
        if vs is not None:
            try:
                canvas = vs.snapshot()
            except Exception as e:
                _logger.warning("_trigger_correction_learn 执行失败: %s", e)

        feature = self._canvas_to_feature(canvas) if canvas is not None else np.random.randn(256).astype(np.float32) * 0.05

        try:
            goal = f"认知修正_drift={drift:.3f}"
            orch = sys.learn_orchestrator
            attn = orch._extract_attention_from_model() if hasattr(orch, '_extract_attention_from_model') else None
            stability = orch._get_verification_stability() if hasattr(orch, '_get_verification_stability') else 0.5

            if hasattr(orch, '_hilbert_bridge') and orch._hilbert_bridge is not None:
                try:
                    hib_result = orch._hilbert_bridge.feed(feature, concept_label="drift_correction")
                    hilbert_sf = hib_result.stability_factor
                except Exception as e:
                    _logger.warning("_trigger_correction_learn 执行失败: %s", e)
                    hilbert_sf = stability
            else:
                hilbert_sf = stability

            orch._consciousness.update(feature, attention=attn,
                                       residual=True, residual_weight=hilbert_sf * 0.25)
            trace = orch.run_learn_cycle(
                goal=goal,
                source_type="verify",
                sensory_input=feature,
            )
            self._stats["learn_cycles"] += 1
            _logger.info("[Bridge] drift=%.3f → 学习修正完成 | 概念=%d 三元组=%d",
                        drift, trace.total_concepts_learned, trace.total_triples_injected)
        except Exception as e:
            _logger.debug("[Bridge] 修正学习跳过: %s", e)


_system_cache = None


def _get_cached_system():
    global _system_cache
    if _system_cache is not None:
        return _system_cache
    _system_cache = get_system()
    return _system_cache


PERCEPTION_BRIDGE = PerceptionBridge()
