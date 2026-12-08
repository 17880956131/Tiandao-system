# -*- coding: utf-8 -*-
"""
系统确保 Mixin — 从 whole_brain_system_init.py 拆分

模块说明: TiandaoSystem 启动后置检查（18 个 _ensure_system_* 方法 + 通用单例批量装配）。
基类来源: WholeBrainSystemInitMixin（原 whole_brain_system_init.py）
拆分日期: 2026-10-08
"""
from __future__ import annotations

import logging
import os

_logger = logging.getLogger(__name__)


class EnsureSystemsMixin:
    """系统确保 Mixin（18 个 _ensure_system_* 方法，启动后置检查）"""

    def _ensure_system_language_core(self):
        """[P558] 系统顶层语言核心装配（概念流解码器，供时间同步器等穿透命中）。

        自建 CognitiveMatrixCore（零参，weight_hot_switch 先例）+ 注册概念流解码器
        → self.core。幂等（已存在跳过）；失败降级（不阻断初始化——
        感知循环 _ensure_temporal_sync 有自建兜底）。
        """
        if getattr(self, "core", None) is not None:
            return
        try:
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            _core = CognitiveMatrixCore()
            if (getattr(_core, "concept_decoder", None) is not None
                    and not getattr(_core, "_decoders", {})):
                _core.register_decoder("text", _core.concept_decoder, "text")
            self.core = _core
            self._logger.info("[P558] 系统语言核心已装配（概念流解码器）")
        except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
            self._logger.warning("[P558] 系统语言核心装配跳过: %s", str(e)[:60])

    def _ensure_system_audio_core(self):
        """[P558] 系统音频核心装配（TTS 合成 + ASR 识别，供时间同步器音频闭环穿透命中）。

        RealTTS（Windows SAPI 引擎，轻量）→ self.tts_engine；RealASR（faster_whisper，
        本地模型已就绪，whisper_available=True，构造约 12s）→ self.asr_engine。
        各自幂等；失败降级（不阻断初始化——同步器对应参数 None 自动跳过）。
        视觉编码器（lightweight 无权重依赖，16K 参数）登记 tick 消费路径后装配。
        """
        if getattr(self, "tts_engine", None) is None:
            try:
                from common.L4_1_models.integrations.real_asr_tts_loop import RealTTS
                self.tts_engine = RealTTS()
                self._logger.info("[P558] 系统 TTS 引擎已装配（SAPI）")
            except Exception as e:  # noqa: BLE001 — L8 音频装配失败不阻断初始化
                self._logger.warning("[P558] 系统 TTS 引擎装配跳过: %s", str(e)[:60])
        if getattr(self, "asr_engine", None) is None:
            try:
                from common.L4_1_models.integrations.real_asr_tts_loop import RealASR
                self.asr_engine = RealASR()
                self._logger.info("[P558] 系统 ASR 引擎已装配（whisper 本地）")
            except Exception as e:  # noqa: BLE001 — L8 音频装配失败不阻断初始化
                self._logger.warning("[P558] 系统 ASR 引擎装配跳过: %s", str(e)[:60])
        if getattr(self, "audio_encoder", None) is None:
            try:
                from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
                a = AudioEncoder(enable_ser=False)
                # [P558] 听觉编码器训练权重加载（重建自监督产物 audio_encoder.pt）
                try:
                    from common.L5_0_core.path_canon import path_canon
                    import torch
                    wpath = path_canon.canonicalize("data/weights/audio_encoder.pt")
                    ckpt = torch.load(wpath, map_location="cpu")
                    if ckpt and "encoder" in ckpt:
                        a.load_state_dict(ckpt["encoder"])
                        self._logger.info("[P558] 听觉编码器训练权重已加载")
                    else:
                        self._logger.info("[P558] 权重文件无 encoder 键（随机初始化）")
                except FileNotFoundError:
                    self._logger.info("[P558] 听觉权重缺失（随机初始化，待训练）")
                except Exception as e:  # noqa: BLE001 — L8 权重加载失败降级随机
                    self._logger.warning("[P558] 听觉权重加载跳过: %s", str(e)[:60])
                self.audio_encoder = a
                self._logger.info("[P558] 系统听觉编码器已装配（mel 80→256）")
            except Exception as e:  # noqa: BLE001 — L8 音频装配失败不阻断初始化
                self._logger.warning("[P558] 系统听觉编码器装配跳过: %s", str(e)[:60])

    def _ensure_system_vision_core(self):
        """[P558] 系统视觉核心装配（心理图像编码器，供时间同步器视觉区域穿透命中）。

        VisionEncoderL425（lightweight 分支，16K 参数，CPU 推理——不占 GPU
        预算，0.0s 构造，无预训练权重依赖）→ self.vision_encoder。幂等；
        失败降级（不阻断初始化——同步器视觉区域走 latent 插值兜底）。
        """
        if getattr(self, "vision_encoder", None) is not None:
            return
        try:
            from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
            # [P563 5.15] enable_decoder=True：构建 input_projection+decoder 重建头，
            # 否则 encode_flat 返回零特征、train_step 抛 ValueError（视觉训练空转）。
            # 设备走 DeviceRoleResolver（role=whole_brain.vision_encoder，preferred
            # xpu→cuda→cpu），不再显式写死 xpu：CPU/无 XPU 环境自动降级 cpu，
            # 不再绕过设备抽象。
            v = VisionEncoderL425(device=None, enable_decoder=True)
            # [P558] 训练权重加载（重建自监督产物 data/weights/vision_l425.pt）
            try:
                from common.L5_0_core.path_canon import path_canon
                import torch
                wpath = path_canon.canonicalize("data/weights/vision_l425.pt")
                ckpt = torch.load(wpath, map_location="cpu")
                if ckpt and "model" in ckpt:
                    v.initialize()
                    # [P563 5.15] strict=False：旧权重无 decoder/input_projection 键，
                    # 保留 encoder 部分、重建头随机初始化（如实标注）。
                    v.model.load_state_dict(ckpt["model"], strict=False)
                    self._logger.info("[P558] 视觉编码器训练权重已加载（strict=False，重建头随机初始化）")
                else:
                    self._logger.info("[P558] 权重文件无 model 键（随机初始化）")
            except FileNotFoundError:
                self._logger.info("[P558] 训练权重缺失（随机初始化，待训练）")
            except Exception as e:  # noqa: BLE001 — L8 权重加载失败降级随机
                self._logger.warning("[P558] 视觉权重加载跳过: %s", str(e)[:60])
            self.vision_encoder = v
            self._logger.info("[P558] 系统视觉编码器已装配（device=%s）", v.device)
        except Exception as e:  # noqa: BLE001 — L8 视觉装配失败不阻断初始化
            self._logger.warning("[P558] 系统视觉编码器装配跳过: %s", str(e)[:60])

    def _ensure_system_heartbeat(self):
        """[P561] 认知心跳装配：HeartbeatEngine（意识脉冲/健康状态）。

        pulse 记录认知心跳（状态文件持久化）；感知循环消费。
        幂等+异常降级不阻断。
        """
        if getattr(self, "heartbeat_engine", None) is None:
            try:
                from common.L4_0_engines.infra.heartbeat.engine import (
                    HeartbeatEngine,
                )
                self.heartbeat_engine = HeartbeatEngine()
                self._logger.info("[P561] 系统认知心跳已装配（HeartbeatEngine）")
            except Exception as e:  # noqa: BLE001 — L8 心跳装配失败不阻断初始化
                self._logger.warning("[P561] 认知心跳装配跳过: %s", str(e)[:60])

    def _ensure_system_wifi_encoder(self):
        """[P561] WiFi CSI 感知装配：WiFiCsiComponent（VAE 编码器）。

        权重 data/weights/wifi_csi_encoder.pt（合成数据训练，真实 CSI 可续训）；
        缺失降级随机初始化。幂等+异常降级不阻断。
        """
        if getattr(self, "wifi_encoder", None) is None:
            try:
                from common.L4_1_models.sensory.wifi_csi import (
                    WiFiCsiComponent,
                )
                comp = WiFiCsiComponent(input_dim=64, latent_dim=128)
                try:
                    import torch
                    ckpt = torch.load(
                        os.path.join(
                            os.path.dirname(__file__), "..", "..", "..", "..",
                            "data", "weights", "wifi_csi_encoder.pt"),
                        map_location="cpu", weights_only=True)
                    comp.load_state_dict(ckpt["encoder"])
                    self._logger.info("[P561] WiFi CSI 编码器权重已加载（合成数据训练）")
                except Exception as e:  # noqa: BLE001 — 权重缺失降级随机初始化
                    self._logger.warning("[P561] WiFi CSI 权重未加载（降级随机）: %s", str(e)[:60])
                self.wifi_encoder = comp
                self._logger.info("[P561] 系统 WiFi CSI 感知已装配（WiFiCsiComponent）")
            except Exception as e:  # noqa: BLE001 — L8 WiFi 装配失败不阻断初始化
                self._logger.warning("[P561] WiFi CSI 感知装配跳过: %s", str(e)[:60])

    def _ensure_system_touch_encoder(self):
        """[P563] 触觉脉冲编码器装配：TouchSpikeTrain（IF 模型）。

        数据源：笔记本触摸板真实光标轨迹（tick 采集，GetCursorPos 原生）；
        权重 data/weights/touch_spike.pt（缺失降级随机初始化，可续训）。
        幂等+异常降级不阻断初始化。
        """
        if getattr(self, "touch_encoder", None) is None:
            try:
                from common.L4_1_models.sensory.spike_encoding import TouchSpikeTrain
                comp = TouchSpikeTrain(dim=32, steps=8)
                try:
                    import torch
                    ckpt = torch.load(
                        os.path.join(
                            os.path.dirname(__file__), "..", "..", "..", "..",
                            "data", "weights", "touch_spike.pt"),
                        map_location="cpu", weights_only=True)
                    comp.load_state_dict(ckpt["model"])
                    self._logger.info("[P563] 触觉编码器权重已加载")
                except Exception as e:  # noqa: BLE001 — 权重缺失降级随机初始化
                    self._logger.debug("[P563] 触觉权重未加载（降级随机）: %s", str(e)[:60])
                self.touch_encoder = comp
                self._logger.info("[P563] 系统触觉编码器已装配（TouchSpikeTrain）")
            except Exception as e:  # noqa: BLE001 — L8 触觉装配失败不阻断初始化
                self._logger.warning("[P563] 触觉装配跳过: %s", str(e)[:60])

    def _ensure_system_body_self_ref(self):
        """[P561] 本体感装配：BodySelfRef 体态自指增强层（P70 旁路）。

        sem' = sem + bypass_weight * proj(body_vec)——本体感向量增强认知语义；
        数据源由感知循环反馈（motor_feedback→proprioception_vec）供给。
        幂等+异常降级不阻断。
        """
        if getattr(self, "body_self_ref", None) is None:
            try:
                from common.L4_0_engines.cognitive.body_self_ref_patch import (
                    BodySelfRef,
                    load_body_self_ref_cfg,
                )
                cfg = load_body_self_ref_cfg() or {}
                d_model = int(cfg.get("d_model", 128))
                body_dim = int(cfg.get("body_dim", 64))
                self.body_self_ref = BodySelfRef(
                    d_model=d_model,
                    body_dim=body_dim,
                    bypass_weight=float(cfg.get("bypass_weight", 1.0)),
                )
                self._logger.info(
                    "[P561] 系统本体感增强层已装配（BodySelfRef d_model=%d body_dim=%d）",
                    d_model, body_dim)
            except Exception as e:  # noqa: BLE001 — L8 本体感装配失败不阻断初始化
                self._logger.warning("[P561] 本体感增强层装配跳过: %s", str(e)[:60])

    def _ensure_system_hardware_aware_encoder(self):
        """[P561] 硬件感知编码器装配：HardwareAwareEncoder。

        按硬件能力生成编码执行方案（设备/精度/批大小/降级路径）；
        探测 cuda/xpu/npu/cpu 依次（L2 capabilities 为空壳时自探测）；
        幂等+异常降级不阻断。
        """
        if getattr(self, "hardware_aware_encoder", None) is None:
            try:
                from common.L4_0_engines.hardware.encode.aware import (
                    HardwareAwareEncoder,
                )
                self.hardware_aware_encoder = HardwareAwareEncoder()
                _plan = self.hardware_aware_encoder.get_plan()
                self.encode_plan = _plan
                self._logger.info(
                    "[P561] 硬件感知编码器已装配（device=%s precision=%s max_batch=%s）",
                    _plan.get("device"), _plan.get("precision"), _plan.get("max_batch"))
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 硬件感知编码器装配跳过: %s", str(e)[:60])

    def _ensure_system_encoder_alignment(self):
        """[P561] 多模态编码器对齐层装配：EncoderAlignmentLayer。

        视觉脉冲（SpikeTrain）与听觉（AudioEncoder）投影到同一 align_dim 空间，
        跨模态一致性对比（alignment_loss）；权重随机初始化（对齐训练数据未就绪，
        后续成对多模态数据接入可训）。幂等+异常降级不阻断。
        """
        if getattr(self, "encoder_alignment", None) is None:
            try:
                from common.L4_1_models.sensory.encoder_alignment import (
                    EncoderAlignmentLayer,
                )
                self.encoder_alignment = EncoderAlignmentLayer(
                    spike_dim=64, cnn_dim=256, align_dim=128)
                self._logger.info("[P561] 系统多模态编码器对齐层已装配（EncoderAlignmentLayer）")
            except Exception as e:  # noqa: BLE001 — L8 对齐层装配失败不阻断初始化
                self._logger.warning("[P561] 编码器对齐层装配跳过: %s", str(e)[:60])

    def _ensure_system_action_core(self):
        """[P561] 行动执行核心装配：ActionRegistry 单例（真实动作执行器）。

        tap/swipe/type/back/home/launch/wait 默认动作注册；幂等+异常降级不阻断。
        感知循环 _phase_speak_and_act 经此执行 ActionPlan（安全动作子集）。
        """
        if getattr(self, "action_registry", None) is None:
            try:
                from common.L0_0_adapters.hardware.action_executor import (
                    ActionRegistry,
                )
                self.action_registry = ActionRegistry()
                self._logger.info("[P561] 系统行动执行核心已装配（ActionRegistry 单例）")
            except Exception as e:  # noqa: BLE001 — L8 行动装配失败不阻断初始化
                self._logger.warning("[P561] 行动执行核心装配跳过: %s", str(e)[:60])

    def _ensure_system_training_quota(self):
        """[P561] 训练配额装配：TrainingQuota 单例登记（系统级可见性）。

        统一计算图/训练-服务协调器已消费（check 步数/时长上限+超限阻断）；
        此处系统级登记统一生命周期与装配状态。幂等+异常降级不阻断。
        """
        if getattr(self, "training_quota", None) is None:
            try:
                from common.L4_0_engines.cognitive.training_quota import (
                    TrainingQuota,
                )
                self.training_quota = TrainingQuota.get_instance()
                self._logger.info("[P561] 训练配额已装配（TrainingQuota 单例登记）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 训练配额装配跳过: %s", str(e)[:60])

    def _ensure_system_consumption_audit(self):
        """[P561] 消费审计装配：ConsumptionAudit 单例登记。

        认知循环后端已消费（hit 审计调用）；系统级登记统一生命周期与装配状态。
        幂等+异常降级不阻断。
        """
        if getattr(self, "consumption_audit", None) is None:
            try:
                from common.L4_0_engines.cognitive.consumption_audit import (
                    ConsumptionAudit,
                )
                self.consumption_audit = ConsumptionAudit.get_instance()
                self._logger.info("[P561] 消费审计已装配（ConsumptionAudit 单例登记）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 消费审计装配跳过: %s", str(e)[:60])

    def _ensure_system_brainstem_regulator(self):
        """[P561] 脑干调节器装配：BrainstemRegulator 单例登记。

        意识决策网关已消费（脑干本能/生存调节）；系统级登记统一生命周期。
        幂等+异常降级不阻断。
        """
        if getattr(self, "brainstem_regulator", None) is None:
            try:
                from common.L4_0_engines.cognitive.brainstem import (
                    BrainstemRegulator,
                )
                self.brainstem_regulator = BrainstemRegulator.get_instance()
                self._logger.info("[P561] 脑干调节器已装配（BrainstemRegulator）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 脑干调节器装配跳过: %s", str(e)[:60])

    def _ensure_system_action_loopback(self):
        """[P561] 行动回路装配：ActionLoopback 单例登记。

        行动执行反馈回路（执行结果回流认知）；action_registry 已消费。
        幂等+异常降级不阻断。
        """
        if getattr(self, "action_loopback", None) is None:
            try:
                from common.L4_0_engines.cognitive.action_loopback import (
                    ActionLoopback,
                )
                self.action_loopback = ActionLoopback.get_instance()
                self._logger.info("[P561] 行动回路已装配（ActionLoopback）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 行动回路装配跳过: %s", str(e)[:60])

    def _ensure_system_acoustic_loopback(self):
        """[P561] 声学回路装配：AcousticLoopback 单例登记。

        听觉反馈回路（TTS 输出回环为感知输入）；听觉管线已消费。
        幂等+异常降级不阻断。
        """
        if getattr(self, "acoustic_loopback", None) is None:
            try:
                from common.L4_0_engines.cognitive.acoustic_loopback import (
                    AcousticLoopback,
                )
                self.acoustic_loopback = AcousticLoopback.get_instance()
                self._logger.info("[P561] 声学回路已装配（AcousticLoopback）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 声学回路装配跳过: %s", str(e)[:60])

    def _ensure_system_degradation_monitor(self):
        """[P561] 退化监控装配：DegradationMonitor 单例登记。

        认知循环后端已消费（组件退化检测）；系统级登记统一生命周期。
        幂等+异常降级不阻断。
        """
        if getattr(self, "degradation_monitor", None) is None:
            try:
                from common.L4_0_engines.cognitive.degradation_monitor import (
                    DegradationMonitor,
                )
                self.degradation_monitor = DegradationMonitor.get_instance()
                self._logger.info("[P561] 退化监控已装配（DegradationMonitor）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 退化监控装配跳过: %s", str(e)[:60])

    def _ensure_system_consciousness_evolution(self):
        """[P561] 意识进化平滑器装配：ConsciousnessEvolutionSmoother 单例登记。

        意识上传管线已消费（进化平滑）；系统级登记统一生命周期。
        幂等+异常降级不阻断。
        """
        if getattr(self, "consciousness_evolution", None) is None:
            try:
                from common.L4_0_engines.cognitive.consciousness_evolution import (
                    ConsciousnessEvolutionSmoother,
                )
                self.consciousness_evolution = (
                    ConsciousnessEvolutionSmoother.get_instance())
                self._logger.info("[P561] 意识进化平滑器已装配（ConsciousnessEvolutionSmoother）")
            except Exception as e:  # noqa: BLE001 — L8 装配失败不阻断初始化
                self._logger.warning("[P561] 意识进化平滑器装配跳过: %s", str(e)[:60])

    def _ensure_system_singleton_batch(self, specs: dict) -> None:
        """[P561] 通用单例批量装配：system_singletons 段配置驱动。

        段结构：{attr: {module_path, class_name, priority, enabled, description,
        startup_tier, isolation}}。统一 import + get_instance 登记；幂等+异常降级。

        [P607 依赖分层] 读顶层 layering 总闸 + 每条 startup_tier 分流：
          core(L0)     = import + get_instance() eager（现状，不许崩）
          service(L1)  = register_service 工厂，不实例化（首次 get_service 激活）
          optional(L2) = 默认跳过（enable_native=true 才 register 工厂）
        layering.enabled=false → 全部按 core 跑（零回归）。
        """
        import importlib
        # [P607] 读分层总闸（失败 → 全部按 core，零回归）
        layering_cfg: dict = {}
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            layering_cfg = (
                (load_yaml_config("component_registry") or {}).get("layering") or {})
        except Exception:  # noqa: BLE001 — 配置缺失 → 现状 eager
            layering_cfg = {}
        layering_enabled = bool(layering_cfg.get("enabled", False))
        enable_native = bool(layering_cfg.get("enable_native", False))
        # [P1001] 资源档位：可用内存不足时进一步裁 L1/L2（原实现只有静态分层）
        _tier: dict = {}
        try:
            from common.L5_0_core.memory_governance import resolve_assembly_tier
            _tier = resolve_assembly_tier()
        except Exception:  # noqa: BLE001 — 档位不可用 → 按静态分层（零回归）
            _tier = {}
        _allow_service = bool(_tier.get("allow_service", True))
        _allow_optional = bool(_tier.get("allow_optional", True))
        # [P1004] 按需强制放开名单：档位不允许 optional 时，仍放行被诊断证明必需的单层。
        #   依据：2026-11-06 22:14 首判 standard 跳过 camera_video_stream/unified_sensor_pool/
        #   perception_hud → 摄像头无真实帧、STT/HUD 半装配。整档放开 full 代价过大，故按名单放开。
        _force_include: set = set()
        try:
            from common.L5_0_core.memory_governance import get_force_include_layers
            _force_include = set(get_force_include_layers())
        except Exception:  # noqa: BLE001 — 名单不可用 → 维持原档位裁剪（零回归）
            _force_include = set()
        if getattr(self, "_degraded_services", None) is None:
            self._degraded_services: list = []

        def _factory(_spec: dict):
            def _do():
                _m = importlib.import_module(_spec["module_path"])
                _cls = getattr(_m, _spec["class_name"])
                return _cls.get_instance()
            return _do

        for _name, _spec in sorted(
                specs.items(), key=lambda kv: kv[1].get("priority", 999)):
            if not _spec.get("enabled", True):
                continue
            if getattr(self, _name, None) is not None:
                continue
            tier = _spec.get("startup_tier", "core") if layering_enabled else "core"

            # ── L1 服务层：只注册工厂，不实例化（首次 get_service 激活）──
            if tier == "service":
                if not _allow_service:
                    self._degraded_services.append({
                        "name": _name, "layer": "L1",
                        "reason": "资源档位 %s 不允许 service 层" % _tier.get("tier")})
                    self._logger.info(
                        "[P1001] 资源档位 %s → 跳过 L1 服务: %s",
                        _tier.get("tier"), _name)
                    continue
                try:
                    from common.L3_0_base.base.service.service_locator import (
                        register_service)
                    register_service(_name, _factory(_spec))
                    setattr(self, _name, None)  # 占位：消费方判空降级，防 AttributeError
                    self._logger.info("[P607][L1] 服务注册工厂(不实例化): %s", _name)
                except Exception as e:  # noqa: BLE001 — 注册失败不阻断
                    self._logger.warning(
                        "[P607][L1] 服务注册失败 %s: %s", _name, str(e)[:60])
                continue

            # ── L2 外围层：默认不注册；enable_native=true 且资源档位允许才注册 ──
            if tier == "optional":
                if (not _allow_optional) and _name not in _force_include:
                    self._degraded_services.append({
                        "name": _name, "layer": "L2",
                        "reason": "资源档位 %s 不允许 optional 层" % _tier.get("tier")})
                    self._logger.info(
                        "[P1001] 资源档位 %s → 跳过 L2 原生层: %s",
                        _tier.get("tier"), _name)
                    continue
                if (not _allow_optional) and _name in _force_include:
                    # [P1004] 档位不允许但按需放开：留痕，便于事后核对"为什么这层装了"
                    self._logger.info(
                        "[P1004] 按需放开 L2 原生层（档位=%s 不允 optional）: %s",
                        _tier.get("tier"), _name)
                if not enable_native:
                    self._degraded_services.append({
                        "name": _name, "layer": "L2",
                        "reason": "enable_native=false 未进启动链"})
                    self._logger.info("[P607][L2] 外围原生层默认不加载: %s", _name)
                    continue
                try:
                    from common.L3_0_base.base.service.service_locator import (
                        register_service)
                    register_service(_name, _factory(_spec))
                    setattr(self, _name, None)
                    self._logger.info(
                        "[P607][L2] 原生模块注册工厂(enable_native): %s", _name)
                except Exception as e:  # noqa: BLE001
                    self._logger.warning(
                        "[P607][L2] 原生注册失败 %s: %s", _name, str(e)[:60])
                continue

            # ── L0 核心层：现状 eager import + get_instance + 1 次重试 ──
            try:
                _m = importlib.import_module(_spec["module_path"])
                _cls = getattr(_m, _spec["class_name"])
                setattr(self, _name, _cls.get_instance())
                self._logger.info(
                    "[P561] 单例装配: %s（%s）", _name, _spec["class_name"])
            except Exception as e:  # noqa: BLE001 — 偶发冷加载失败重试 1 次
                try:
                    importlib.invalidate_caches()
                    _m = importlib.import_module(_spec["module_path"])
                    _cls = getattr(_m, _spec["class_name"])
                    setattr(self, _name, _cls.get_instance())
                    self._logger.info(
                        "[P561] 单例装配（重试成功）: %s（%s）",
                        _name, _spec["class_name"])
                except Exception as e2:  # noqa: BLE001 — 重试仍失败不阻断
                    self._logger.warning(
                        "[P561] 单例装配跳过 %s（重试后仍失败）: %s",
                        _name, str(e2)[:60])

    def _ensure_system_omni_encoder(self):
        """[P558] 统一感知编码器装配：OmniModalEncoder 绑定已训单独编码器。

        统一入口 encode_vision/encode_audio 优先走已训编码器真实前向；
        18 模态轻量投影层仅作未绑定/未训模态回退。幂等+异常降级不阻断。
        """
        if getattr(self, "omni_encoder", None) is None:
            try:
                from common.L3_0_base.omni.modal.encoder import (
                    OmniConfig,
                    OmniModalEncoder,
                )
                cfg = OmniConfig(vision=True, audio=True, haptic=True,
                                 thermal=True, proprioception=True)
                o = OmniModalEncoder(config=cfg)
                if getattr(self, "vision_encoder", None) is not None:
                    o.bind_system_encoder("vision_encoder", self.vision_encoder)
                if getattr(self, "audio_encoder", None) is not None:
                    o.bind_system_encoder("audio_encoder", self.audio_encoder)
                self.omni_encoder = o
                self._logger.info("[P558] 统一感知编码器已装配（视觉/听觉走已训编码器）")
            except Exception as e:  # noqa: BLE001 — L8 统一编码器装配失败不阻断初始化
                self._logger.warning("[P558] 统一感知编码器装配跳过: %s", str(e)[:60])
