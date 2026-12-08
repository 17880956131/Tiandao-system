# -*- coding: utf-8 -*-
"""
Post-init Mixin — 从 whole_brain_system_init.py 拆分

模块说明: TiandaoSystem 运行后初始化（配置驱动装配+训练调度+资源计量）+ P74 激活报告。
基类来源: WholeBrainSystemInitMixin（原 whole_brain_system_init.py）
拆分日期: 2026-10-08
"""
from __future__ import annotations

import logging
import time
from common.L1_0_definitions.strict_init import handle_init_error
from common.L5_1_system.initializer.initializers import SystemInitializers

_logger = logging.getLogger(__name__)


class PostInitMixin:
    """Post-init Mixin（运行后初始化+P74 激活报告）"""

    def _run_post_init(self):
        """Phase 2 后处理钩子：配置驱动装配（system_core 段）+ 默认全装降级。

        [P561] 配置化：读 component_registry.yaml system_core 段，按 priority
        调用 assembly_method（enabled 过滤）；配置缺失/加载失败 → 默认全装
        降级（不阻断启动）。
        """
        cfg = None
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            raw = load_yaml_config("component_registry") or {}
            cfg = (raw.get("system_core") or {}) if isinstance(raw, dict) else None
        except Exception:  # noqa: BLE001 — 配置缺失降级默认全装
            cfg = None
        if isinstance(cfg, dict) and cfg:
            # 配置驱动装配：按 priority 排序，enabled 过滤
            for _name, _spec in sorted(
                    cfg.items(), key=lambda kv: kv[1].get("priority", 999)):
                if not _spec.get("enabled", True):
                    self._logger.info("[P561] 装配跳过（配置 disabled）: %s", _name)
                    continue
                _m = _spec.get("assembly_method")
                if _m and hasattr(self, _m):
                    try:
                        getattr(self, _m)()
                    except Exception as e:  # noqa: BLE001 — 单组件装配失败不阻断
                        self._logger.warning("[P561] 配置装配失败 %s: %s", _m, str(e)[:60])
            # [P563] 触觉兜底：配置分支若缺触觉装配项则补装（此前仅默认降级分支调
            # _ensure_system_touch_encoder，配置驱动分支缺失 → TouchSpikeTrain 从不装配）
            if (getattr(self, "touch_encoder", None) is None
                    and hasattr(self, "_ensure_system_touch_encoder")):
                try:
                    self._ensure_system_touch_encoder()
                except Exception as _te:  # noqa: BLE001
                    handle_init_error("post_init_mixin", _te, logger=self._logger)
                    self._logger.warning("[P563] 触觉兜底装配失败: %s", str(_te)[:60])
        else:
            # 默认全装降级（配置缺失/加载失败不阻断启动）
            self._ensure_system_language_core()
            self._ensure_system_audio_core()
            self._ensure_system_vision_core()
            self._ensure_system_omni_encoder()
            self._ensure_system_action_core()
            self._ensure_system_heartbeat()
            self._ensure_system_wifi_encoder()
            self._ensure_system_touch_encoder()
            self._ensure_system_body_self_ref()
            self._ensure_system_encoder_alignment()
            self._ensure_system_hardware_aware_encoder()
        # system_singletons：通用单例批量装配（配置驱动）
        try:
            _sing = (raw.get("system_singletons") or {}) if isinstance(raw, dict) else None
        except Exception:  # noqa: BLE001 — 配置缺失降级
            _sing = None
        if isinstance(_sing, dict) and _sing:
            self._ensure_system_singleton_batch(_sing)
        self._validate_config_loop()
        self._ensure_transformer_extended()
        self._wire_brain_fluid()

        if self.learn_orchestrator and hasattr(self.learn_orchestrator, "start_auto_train"):
            self.learn_orchestrator.start_auto_train(interval_s=5.0)

        # [P563] 神经训练循环挂载（数据驱动：真实数据入缓冲才训，节能）
        try:
            if hasattr(self, "_start_neural_train_scheduler"):
                self._start_neural_train_scheduler()
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.warning("[P563] 神经训练调度挂载降级: %s", str(e)[:80])

        self._start_distillation_scheduler()
        self._start_log_refinery_scheduler()
        self._start_consumer_wiring_scan()
        self._run_initial_module_scan()

        # [P561-感知真实数据] 摄像头服务随系统启动（此前仅 dashboard 请求时才 start）。
        # 视觉训练 tick（training_step_mixin L192）依赖 CAMERA_EYE._running=True
        # 才拉真实帧进 DataBuffer——不启动则视觉训练永远合成数据回退。
        # 3 个摄像头实测可用；失败仅降级（不阻断启动）。
        # [P607 依赖分层] 摄像头 CAMERA_EYE 归 L2 外围层：仅 layering.enable_native=true
        # 时才随系统启动 start（cv2/DSHOW 原生，装配期开摄像头 → 0xc0000374 堆损坏治理）。
        # 默认 enable_native=false：不随启动开摄像头，视觉训练回退合成数据（L8 降级）。
        _cam_native = False
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = ((load_yaml_config("component_registry") or {}).get("layering") or {})
            _cam_native = bool(_lay.get("enable_native", False))
        except Exception:  # noqa: BLE001 — 配置缺失按 false
            _cam_native = False
        if _cam_native:
            try:
                from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
                if CAMERA_EYE is not None and not getattr(CAMERA_EYE, '_running', False):
                    CAMERA_EYE.start(interval_s=2.0, use_config_manager=True)
                    self._logger.info("[P561] 摄像头服务已随系统启动（视觉真实数据源）")
            except Exception as _cam_e:  # noqa: BLE001
                handle_init_error("post_init_mixin", _cam_e, logger=self._logger)
                self._logger.warning("[P561] 摄像头启动降级: %s", str(_cam_e)[:60])
        else:
            self._logger.info("[P607] 摄像头 CAMERA_EYE 不随启动开启(enable_native=false)")

        # [P502-v10i] 多摄像头分屏渲染（模型第一视角——识别/理解分屏显示；L8 失败降级）
        try:
            from common.L1_0_definitions.constants.path_constants import (
                config_get as _cfg_get)
            _mcv_cfg = _cfg_get('camera', 'multi_camera_view', default=None) or {}
            if _mcv_cfg.get("enabled", False):
                from common.L4_0_engines.vision.sources.multi_camera_view import (
                    MultiCameraView)
                self._multi_camera_view = MultiCameraView(
                    interval_s=float(_mcv_cfg.get("interval_s", 2.0)),
                    enable_detection=bool(_mcv_cfg.get("enable_detection", True)),
                )
                self._multi_camera_view.start()
                self._logger.info("[P502] 多摄像头分屏渲染已启动（模型第一视角）")
        except Exception as _mcv_e:  # noqa: BLE001
            handle_init_error("post_init_mixin", _mcv_e, logger=self._logger)
            self._logger.warning("[P502] 分屏渲染启动降级: %s", str(_mcv_e)[:60])

        SystemInitializers.run_integration_validation(self._logger)

        try:
            from common.L4_0_engines.infra.module_collection.module_registry.health.reporter \
                import get_health_reporter
            from common.L4_0_engines.cognitive.healing.self.healing.engine import get_self_healing
            hr = get_health_reporter()
            healer = get_self_healing()
            hr.bind_healing(healer)
            self._health_reporter = hr
            self._self_healing = healer
            self._logger.info("[PostInit] 健康上报+自修复引擎已绑定")
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.debug("健康上报器初始化跳过")

        try:
            from common.L4_0_engines.infra.health.boot_health import run_boot_health
            self._boot_health = run_boot_health(self._logger, system=self)
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.debug("启动健康检查跳过")

        self._auto_wire_components()

        # ── 运行时自检验证器 (v7.0) ──
        try:
            from common.L4_0_engines.infra.validation.runtime.self.validator import get_validator
            self._self_validator = get_validator()
            self._logger.info("[PostInit] 运行时双轨自检验证器已就绪")
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._self_validator = None
            self._logger.debug("自检验证器跳过")

        try:
            from common.L2_0_tools.training.fragmentation.guard import TrainingFragmentationGuard
            guard = TrainingFragmentationGuard.get_instance()
            rogues = guard.scan_system(self, root_name="TiandaoSystem")
            if rogues:
                self._logger.debug("[Guard] %d个训练孤岛已中和", len(rogues))
            else:
                self._logger.info("[Guard] 无训练孤岛")
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.debug("训练碎片化防护跳过")

        self._execute_bridges()

        # [P48-R9] 持续自主决策循环（魄侧）配置驱动启动：enabled=true 才装配/启动，
        # L8 魂接口不可用 → 停用不 crash（AutonomousLoop 内部降级处理）
        try:
            from systems.whole_brain_system.L5_1_system.autonomous_loop import AutonomousLoop
            self._autonomous_loop = AutonomousLoop.get_instance()
            if getattr(self._autonomous_loop, "ok", False):
                self._autonomous_loop.start()
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.warning("[自主循环] 启动降级(跳过): %s", str(e)[:80])
            self._autonomous_loop = None

        # [P46-A1] 训练-服务协作调度器（魄侧）配置驱动启动：
        # enabled=true 才装配/启动（一边服务一边训练一边学习）；
        # 后台线程空闲窗口调 run_unified_step（A2 运行时驱动点）→ 世代落盘 →
        # 累计步数触发权重热切换（generation 源 blend 叠加加载，P46-B4）。
        # L8：任一环节不可用 → 停用不 crash（协调器内部降级处理）。
        try:
            from systems.whole_brain_system.L5_1_system.serve_train_coordinator import (
                ServeTrainCoordinator,
            )
            self._serve_train_coordinator = ServeTrainCoordinator.get_instance()
            if getattr(self._serve_train_coordinator, "ok", False):
                res = self._serve_train_coordinator.start()
                self._logger.info("[训练-服务协调器] 已启动: %s", res)
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.warning("[训练-服务协调器] 启动降级(跳过): %s", str(e)[:80])
            self._serve_train_coordinator = None

        # [P875] UTS 自动注册后移：必须在 ServeTrainCoordinator 启动之后执行——
        # 注册目标改为协调器的 UnifiedTrainingOrchestrator（register-capable，P874 真训练链）；
        # 原 uts._seorch（SelfEvolvingOrchestrator）从不被装配且无 register() 方法，
        # 导致 [UTS] 编排器未就绪（_seorch=None）自动注册跳过、全脑组件注册被阻断。
        self._auto_register_to_unified_training()

        # [P500] 记忆联通协调器（引擎层）配置驱动启动：
        # enabled=true 才装配/启动（跨进程记忆状态同步：版本协商/同步/冲突裁决）；
        # 通信承载复用系统层 AgentCommunicationAdapter（UDP/队列，L8 降级内存内）。
        # L8：任一环节不可用 → 停用不 crash（协调器内部降级处理）。
        try:
            from common.L4_0_engines.infra.memory_link.memory_link_coordinator import (
                MemoryLinkCoordinator,
            )
            self._memory_link = MemoryLinkCoordinator.get_instance()
            if getattr(self._memory_link, "ok", False):
                # 注册记忆源（认知权重世代 + 最新 checkpoint，取版本号）
                _core = getattr(self, "_core", None) or getattr(
                    getattr(self, "brain_soul", None), "_core", None)
                if _core is not None:
                    try:
                        _stack = getattr(_core, "cognitive_stack", None)
                        if _stack is not None and hasattr(_stack, "_current_gen"):
                            self._memory_link.register_memory_source(
                                "cognitive_stack",
                                (lambda s=_stack: getattr(s, "_current_gen", 0)),
                            )
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("post_init_mixin", e, logger=self._logger)
                        self._logger.debug("[记忆联通] 记忆源登记跳过")
                _ml_res = self._memory_link.start()
                self._logger.info("[记忆联通] 协调器已启动: %s", _ml_res)
            else:
                self._logger.debug("[记忆联通] 协调器未启用: %s",
                                   getattr(self._memory_link, "failed_reason", "?"))
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.warning("[记忆联通] 启动降级(跳过): %s", str(e)[:80])
            self._memory_link = None

        # [P74] 资源消耗计量旁路激活（L8：失败降级不中断，失败原因入激活报告）
        # 配置自读 configs/model/cognitive/resource_meter.yaml（5GB 防断网护栏），惰性单例预热
        try:
            from common.L4_0_engines.cognitive.resource_meter import ResourceMeter
            self.resource_meter = ResourceMeter.get_instance()
            _rm_ar = self.resource_meter.get_activation_report()
            if _rm_ar.get("ok"):
                self._logger.info("[资源计量] ResourceMeter 已激活 (护栏=%s, 日限额=%sMB)",
                                  _rm_ar.get("network_gate_enabled"),
                                  _rm_ar.get("traffic_mb_day"))
            else:
                self._logger.warning("[资源计量] ResourceMeter 激活失败: %s",
                                     _rm_ar.get("failed_reason", "未知"))
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.warning("[资源计量] 激活降级(跳过): %s", str(e)[:80])
            self.resource_meter = None

        try:
            from common.L4_0_engines.pipelines.infra.adapters import attach_pipeline_adapters
            attached = attach_pipeline_adapters(self)
            if attached > 0:
                self._logger.info("[Adapter] %d个管道适配器已挂载", attached)
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.debug("管道适配器跳过")

        try:
            from common.L4_0_engines.pipelines.infra.validator import attach_pipeline_validator
            self._pipeline_validator = attach_pipeline_validator(self)
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._pipeline_validator = None

        try:
            if self.tiandao_core_model is not None and self.physical_trainer is not None:
                self.physical_trainer.set_core_model(self.tiandao_core_model)
                self._logger.info("[训练闭环] 主模型已注入 PhysicalDataTrainer")
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self._logger.warning("[训练闭环] 注入失败: %s", str(e)[:80])

        # ── 自演化系统接入 (Godel Agent + 生成式视觉 → 主系统) ──
        try:
            from common.L5_2_services.orchestrators.self.evolving.orchestrator \
                import SelfEvolvingOrchestrator
            from common.L4_0_engines.research.godel import GodelAgent
            from common.L4_1_models.vision.generative.vision.encoder import GenerativeVisionEncoder

            # 创建自演化编排器（从 seed 加载或新建）
            self.self_evol_orch = SelfEvolvingOrchestrator(load_existing=False)
            bootstrap_r = self.self_evol_orch.bootstrap(from_seed=int(time.time()) % 10000)
            self._logger.info(
                "[自演化] SelfEvolvingOrchestrator 就绪: Hilbert=%s Bridge=%s Vision=%s Godel=%s",
                self.self_evol_orch.H is not None,
                self.self_evol_orch.bridge is not None,
                self.self_evol_orch.vision_model is not None,
                self.self_evol_orch.godel is not None,
            )
            self._logger.info(
                "[自演化] GodelAgent 状态: cycles=%d utility=%.1f",
                self.self_evol_orch.godel.cycles_completed if self.self_evol_orch.godel else 0,
                self.self_evol_orch.godel.updater._compute_utility()
                if self.self_evol_orch.godel else 0,
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("post_init_mixin", e, logger=self._logger)
            self.self_evol_orch = None
            self._logger.warning("[自演化] 接入失败: %s", str(e)[:100])

        self._logger.info("=" * 60)
        self._logger.info("    天道系统初始化完成 (Phase1+Phase2)")
        self._logger.info("=" * 60)

    def get_p74_activation_report(self):
        """P74 资源计量激活报告（L13：ok/失败原因/调用统计/限额/护栏状态）

        未激活时返回降级结构（含失败原因），保证主系统激活报告可审计。
        """
        rm = getattr(self, "resource_meter", None)
        if rm is None:
            return {
                "module": "ResourceMeter (P74 资源消耗计量)",
                "ok": False,
                "enabled": False,
                "failed_reason": "未激活（启动旁路未装配或激活失败）",
                "call_stats": {},
            }
        return rm.get_activation_report()
