# -*- coding: utf-8 -*-
"""P196 移动端系统编排器 — MobileSystemOrchestrator

手机具身系统的统一装配/启动入口。
机制同步：参照桌面IntegrationOrchestrator的构建流程
（硬件画像→自适应配置→模块装配→服务注册→状态报告），
实现轻量化（只装配移动端必需组件，事件驱动低功耗）。

装配链（P196）：
  OSAL(MobileOSAdapter) → 硬件探测(capabilities) → 自适应配置
  → MobileBodyAPI(身体) → CognitiveScheduler(调度) → 具身引擎(认知)
  → MobileCommClient(通讯)

资源约束：手机<桌面，所有组件延迟实例化（用到才建），
调度器低功耗模式驱动传感器开关（省电）。

创建：2026-09-07
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.os_abstraction.base import (
    AdaptiveConfig, HardwareInfo, OSAbstractionLayer,
)
from common.L3_0_base.hardware.capabilities import (
    HardwareCapability, scan_hardware,
)

from .body_states import CognitiveMode, SensorState, WorldState
from .cognitive_scheduler import CognitiveScheduler, SensorEvent
from .mobile_comm_client import MobileCommClient, MobileCommConfig, MobileTask
from .mobile_body_api import MobileBodyAPI, PCMockMobileBody

_logger = get_logger("mobile_system")


@dataclass
class MobileSystemConfig:
    """移动端系统装配配置（可配置文件覆盖）"""
    run_mode: str = "mobile"          # 运行模式（对应AdaptiveConfig）
    mock_body: bool = True            # PC开发用模拟身体
    enable_comm: bool = False         # 是否启用通讯客户端（连桌面主机）
    comm_host: str = "127.0.0.1"
    comm_instance_name: str = "mobile_embodied"
    auto_start: bool = False          # build后自动启动
    device: str = "cpu"               # 引擎设备（手机NPU/GPU）
    d_model_override: int = 0         # 0=用自适应配置
    enable_engine: bool = True        # 是否装配具身引擎（torch依赖，
                                      # 无torch环境自动降级为False）


class MobileSystemOrchestrator:
    """移动端系统编排器（轻量版IntegrationOrchestrator）"""

    def __init__(self, config: Optional[MobileSystemConfig] = None):
        self.cfg = config or MobileSystemConfig()
        self._services: Dict[str, Any] = {}
        self._built = False
        self._started = False
        self._last_event_time: float = 0.0

        # 组件（延迟装配）
        self.osal: Optional[OSAbstractionLayer] = None
        self.hardware: Optional[HardwareCapability] = None
        self.hw_info: Optional[HardwareInfo] = None
        self.adaptive_config: Optional[AdaptiveConfig] = None
        self.body: Optional[PCMockMobileBody] = None
        self.scheduler: Optional[CognitiveScheduler] = None
        self.engine: Optional[Any] = None
        self.comm: Optional[MobileCommClient] = None

    # ═══════════════════════════════════════════════════════════
    # 装配（参照桌面build_system流程，轻量）
    # ═══════════════════════════════════════════════════════════

    def build(self) -> "MobileSystemOrchestrator":
        """装配移动端系统：OSAL→硬件→配置→身体→调度→引擎→通讯"""
        _logger.info("[P196] 移动端系统装配开始 (mode=%s)",
                     self.cfg.run_mode)
        # 1. OSAL（移动端适配器）
        self._init_osal()
        # 2. 硬件探测（含移动端电池/传感器）
        self._scan_hardware()
        # 3. 自适应配置
        self._gen_adaptive_config()
        # 4. 身体（传感器采集+动作执行）
        self._init_body()
        # 5. 认知调度器（事件驱动低功耗）
        self._init_scheduler()
        # 6. 具身认知引擎
        self._init_engine()
        # 7. 通讯客户端（可选）
        self._init_comm()

        self._built = True
        _logger.info("[P196] 移动端系统装配完成: %d 服务",
                     len(self._services))
        if self.cfg.auto_start:
            self.start()
        return self

    def _init_osal(self) -> None:
        from common.L3_0_base.os_abstraction.factory import (
            get_mobile_os_adapter)
        self.osal = get_mobile_os_adapter(mock_sensors=True)
        self.register_service("osal", self.osal)

    def _scan_hardware(self) -> None:
        self.hw_info = self.osal.scan_hardware()
        self.hardware = scan_hardware(force_rescan=True)
        self.register_service("hardware", self.hardware)

    def _gen_adaptive_config(self) -> None:
        self.adaptive_config = self.osal.generate_adaptive_config(
            self.hw_info)
        if self.cfg.d_model_override > 0:
            self.adaptive_config.d_model = self.cfg.d_model_override
        self.adaptive_config.primary_device = self.cfg.device
        _logger.info("[P196] 自适应配置: mode=%s d_model=%d device=%s "
                     "context=%d",
                     self.adaptive_config.run_mode,
                     self.adaptive_config.d_model,
                     self.adaptive_config.primary_device,
                     self.adaptive_config.max_context_length)

    def _init_body(self) -> None:
        if self.cfg.mock_body:
            self.body = PCMockMobileBody()
        else:
            # Android真实身体（未来平台适配，接口已抽象）
            self.body = self._build_android_body()
        self.register_service("body", self.body)

    @staticmethod
    def _build_android_body() -> MobileBodyAPI:
        """Android真实身体（预留：需android模块和Accessibility权限）"""
        raise NotImplementedError(
            "Android真实身体待平台适配，请使用mock_body=True开发")

    def _init_scheduler(self) -> None:
        self.scheduler = CognitiveScheduler(
            on_mode_change=self._on_mode_change)
        self.register_service("scheduler", self.scheduler)

    def _init_engine(self) -> None:
        """具身认知引擎（torch依赖，缺失时优雅降级为系统侧模式）

        手机资源<桌面，引擎侧重推理；无torch环境（Termux）时跳过引擎，
        保留系统侧（OSAL/硬件/配置/身体/调度/通讯）完整运行。
        """
        if not self.cfg.enable_engine:
            _logger.warning("[P196] enable_engine=False，跳过引擎装配")
            return
        try:
            from .embodied_cognitive_engine import EmbodiedCognitiveEngine
        except ImportError as exc:
            _logger.warning("[P196] 引擎依赖缺失(%s)，降级为系统侧模式",
                            exc)
            self.cfg.enable_engine = False
            return
        d_model = self.adaptive_config.d_model
        self.engine = EmbodiedCognitiveEngine(
            d_model=d_model, mode="light", device=self.cfg.device)
        self.register_service("engine", self.engine)
        # 身体/引擎接线：身体采集的世界状态喂给引擎
        if self.body is not None:
            self.body.register_world_consumer(self._on_world_state)

    def _init_comm(self) -> None:
        if not self.cfg.enable_comm:
            return
        comm_cfg = MobileCommConfig(
            instance_name=self.cfg.comm_instance_name,
            capabilities=["camera", "microphone", "speaker",
                          "touchscreen", "imu", "battery", "network"])
        self.comm = MobileCommClient(comm_cfg, host=self.cfg.comm_host)
        self.comm.register_task_handler(self._handle_comm_task)
        self.register_service("comm", self.comm)

    # ═══════════════════════════════════════════════════════════
    # 服务注册（轻量版，参照桌面register_service）
    # ═══════════════════════════════════════════════════════════

    def register_service(self, name: str, service: Any) -> None:
        self._services[name] = service
        _logger.debug("[P196] 服务注册: %s (%s)", name,
                      type(service).__name__)

    def get_service(self, name: str) -> Optional[Any]:
        return self._services.get(name)

    def get_services(self) -> List[str]:
        return sorted(self._services.keys())

    # ═══════════════════════════════════════════════════════════
    # 事件驱动（对接认知调度器，低功耗）
    # ═══════════════════════════════════════════════════════════

    def on_sensor_event(self, event: SensorEvent,
                        world_state: WorldState,
                        event_data: Optional[Dict[str, Any]] = None
                        ) -> Dict[str, Any]:
        """传感器事件入口：交给调度器评估模式，引擎处理感知"""
        result: Dict[str, Any] = {"event": event.value,
                                  "handled": False}
        if self.scheduler is not None:
            sched_result = self.scheduler.on_sensor_event(
                event, world_state, event_data)
            result.update(sched_result)
            result["handled"] = True
        if self.engine is not None and result.get("process"):
            self._engine_consume(world_state)
        self._last_event_time = time.time()
        return result

    def _on_world_state(self, ws: WorldState) -> None:
        """身体世界状态回调（感知→认知）"""
        if self.engine is not None:
            self._engine_consume(ws)

    def _engine_consume(self, ws: WorldState) -> None:
        """引擎消费世界状态（推理+学习）"""
        try:
            self.engine.consume_world_state(ws)
        except Exception as exc:
            _logger.debug("引擎消费世界状态失败: %s", exc)

    def _on_mode_change(self, old_mode: CognitiveMode,
                        new_mode: CognitiveMode) -> None:
        """认知模式切换回调：调整组件资源（省电核心）"""
        _logger.info("[P196] 认知模式切换: %s → %s",
                     old_mode.value, new_mode.value)
        if self.scheduler is None:
            return
        cfg = self.scheduler.current_config
        # 身体传感器门控（低功耗模式关摄像头/降采样）
        if self.body is not None:
            self.body.set_sensor_gate(
                camera=cfg.camera_enabled,
                microphone=cfg.microphone_enabled,
                imu=cfg.imu_enabled,
                gps=cfg.gps_enabled)
        # 引擎推理精度（低功耗int8/正常fp16）
        if self.engine is not None:
            self.engine.set_inference_precision(
                bits=cfg.quantization_bits)

    # ═══════════════════════════════════════════════════════════
    # 通讯任务处理
    # ═══════════════════════════════════════════════════════════

    def _handle_comm_task(self, task: MobileTask) -> Dict[str, Any]:
        """处理桌面主机下发任务（事件驱动）"""
        _logger.info("[P196] 通讯任务: %s (%s)", task.task_id,
                     task.task_type)
        if task.task_type == "collect":
            # 采集传感器数据回传
            ws = self.capture_world_state()
            return {"world_state": self._world_state_summary(ws)}
        if task.task_type == "infer":
            # 引擎推理
            if self.engine is not None:
                return {"inferred": True,
                        "status": self._engine_status()}
            return {"error": "engine not built"}
        if task.task_type == "report":
            return {"status": self.get_status()}
        return {"error": "unknown task_type: %s" % task.task_type}

    # ═══════════════════════════════════════════════════════════
    # 感知与状态
    # ═══════════════════════════════════════════════════════════

    def capture_world_state(self) -> WorldState:
        """从身体采集当前世界状态"""
        if self.body is None:
            return WorldState()
        return self.body.capture_world_state()

    @staticmethod
    def _world_state_summary(ws: WorldState) -> Dict[str, Any]:
        """世界状态摘要（通讯上报用，省流量）"""
        s = ws.sensor
        return {
            "camera": (len(s.camera_frame) > 0
                       if hasattr(s, "camera_frame") else False),
            "audio": (len(getattr(s, "microphone_audio", b"")) > 0),
            "touchscreen": getattr(s, "touchscreen", False),
            "device": {
                "battery": getattr(ws.device, "battery_percent", -1.0),
                "charging": getattr(ws.device, "is_charging", False),
            },
        }

    def _engine_status(self) -> Dict[str, Any]:
        if self.engine is None:
            return {}
        try:
            return {
                "params": self.engine.get_param_count(),
                "mode": getattr(self.engine, "mode", "light"),
                "device": getattr(self.engine, "device", "cpu"),
            }
        except Exception:
            return {}

    def get_status(self) -> Dict[str, Any]:
        """系统状态报告（参照桌面get_status，轻量）"""
        status: Dict[str, Any] = {
            "built": self._built,
            "started": self._started,
            "services": self.get_services(),
            "timestamp": time.time(),
        }
        if self.hardware is not None:
            status["hardware"] = {
                "ram_gb": self.hardware.ram_gb,
                "mobile": self.hardware.mobile_available,
                "battery_percent": self.hardware.mobile_battery_percent,
                "power_mode": self.hardware.mobile_power_mode,
                "temperature_c": self.hardware.mobile_temperature_c,
                "backend": self.hardware.selected_backend,
            }
        if self.adaptive_config is not None:
            status["adaptive"] = {
                "mode": self.adaptive_config.run_mode,
                "d_model": self.adaptive_config.d_model,
                "layers": self.adaptive_config.transformer_layers,
                "device": self.adaptive_config.primary_device,
                "training": self.adaptive_config.enable_training,
            }
        if self.scheduler is not None:
            status["cognitive_mode"] = self.scheduler.current_mode.value
        if self.engine is not None:
            status["engine"] = self._engine_status()
        if self.comm is not None:
            status["comm"] = {"instance_id": self.comm.cfg.instance_id,
                              "running": self.comm._running}
        return status

    # ═══════════════════════════════════════════════════════════
    # 启动/停止
    # ═══════════════════════════════════════════════════════════

    def start(self) -> None:
        """启动移动端系统（通讯后台循环）"""
        if not self._built:
            raise RuntimeError("MobileSystem not built, call build() first")
        if self._started:
            return
        if self.comm is not None:
            if self.hardware is not None:
                self.comm.start(
                    cpu_provider=lambda: 0.1,
                    battery_provider=lambda: (
                        self.hardware.mobile_battery_percent
                        if self.hardware.mobile_battery_percent >= 0
                        else -1.0),
                    temperature_provider=lambda: (
                        self.hardware.mobile_temperature_c))
        self._started = True
        _logger.info("[P196] 移动端系统已启动")

    def stop(self) -> None:
        """停止移动端系统"""
        if self.comm is not None:
            self.comm.stop()
        self._started = False
        _logger.info("[P196] 移动端系统已停止")
