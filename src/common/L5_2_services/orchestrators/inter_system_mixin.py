# -*- coding: utf-8 -*-
"""
天道系统 — 系统间通讯 Mixin
================================================
InterSystemCommunicationMixin: IntegrationOrchestrator 的系统间通讯扩展

提取自 integration_orchestrator.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L5_2_services/orchestrators/integration_orchestrator.py 行 106-261
"""
import logging

logger = logging.getLogger(__name__)


class InterSystemCommunicationMixin:
    """系统间通讯 Mixin

    负责：
    - 初始化系统间通讯机制（能力声明 + 服务发现 + 任务协商）
    - 查询通讯状态
    - 手动启用/停用系统间通讯
    """

    def _init_inter_system_communication(self):
        """[P144] 初始化系统间通讯机制

        在核心服务层启动系统间通讯：
        1. 从核心scan_hardware获取OSAL增强的硬件信息
        2. 构建能力声明
        3. 启动服务发现（本地注册表 + UDP广播）
        4. 初始化任务协商器和任务执行器

        L8：任何失败都静默降级，不影响核心系统启动。
        """
        self._inter_system_enabled = False
        self._inter_system_capability = None
        self._inter_system_discovery = None
        self._inter_system_udp_discovery = None
        self._inter_system_negotiator = None
        self._inter_system_task_executor = None
        self._inter_system_init_error = None  # [P3修复] 记录初始化失败原因

        try:
            from common.L3_0_base.hardware.capabilities import scan_hardware
            from common.L3_0_base.inter_system_communication import (
                CapabilityDeclaration, ServiceDiscovery, ServiceRegistry,
                TaskNegotiator, RealTaskExecutor,
            )
            from common.L3_0_base.inter_system_communication.udp_discovery import UDPDiscovery

            # 1. 从核心scan_hardware获取硬件信息
            hw_cap = scan_hardware()

            # 2. 构建能力声明
            decl = CapabilityDeclaration(instance_name="tiandao-core")
            capability = decl.initialize_from_osal()

            # 用核心scan_hardware的信息增强能力声明
            if hw_cap.cpu:
                capability.cpu_cores = hw_cap.cpu.get("logical_cores", capability.cpu_cores)
            if hw_cap.ram_gb:
                capability.memory_gb = hw_cap.ram_gb
            if hw_cap.xpu_available and hw_cap.xpu_device_names:
                capability.devices = list(set(capability.devices + ["gpu"]))
                capability.gpu_memory_mb = max(capability.gpu_memory_mb, 0)
            if hw_cap.npu_available:
                capability.devices = list(set(capability.devices + ["npu"]))
            if hw_cap.camera_available:
                if "camera" not in capability.sensors:
                    capability.sensors.append("camera")

            self._inter_system_capability = capability

            # 3. 启动服务发现（本地注册表）
            registry = ServiceRegistry()
            self._inter_system_discovery = ServiceDiscovery(capability, registry)
            self._inter_system_discovery.start(heartbeat_interval=10)

            # 4. 启动UDP广播发现（局域网自动发现）
            try:
                self._inter_system_udp_discovery = UDPDiscovery(
                    port=50000, broadcast_interval=10, timeout=30
                )
                self._inter_system_udp_discovery.start(capability)
            except Exception as e:
                logger.debug("[P144] UDP广播发现启动失败(降级): %s", e)

            # 5. 初始化任务协商器
            self._inter_system_negotiator = TaskNegotiator(
                self._inter_system_discovery
            )

            # 6. 初始化任务执行器（真实训练适配器）
            self._inter_system_task_executor = RealTaskExecutor(
                training_config={"d_model": capability.d_model}
            )

            self._inter_system_enabled = True
            logger.info(
                "[P144] 系统间通讯初始化完成: instance=%s, devices=%s, d_model=%d",
                capability.instance_id, capability.devices, capability.d_model,
            )
        except Exception as e:
            # [P3修复] 显式告警 + 记录失败原因，不再静默降级
            self._inter_system_init_error = str(e)
            logger.warning("[P144] 系统间通讯初始化失败(降级): %s", e)
            logger.warning("[P144] 可调用 enable_inter_system_communication() 手动重试")
            self._inter_system_enabled = False

    def get_inter_system_status(self) -> dict:
        """[P144] 获取系统间通讯状态"""
        return {
            "enabled": self._inter_system_enabled,
            "init_error": self._inter_system_init_error,
            "capability": self._inter_system_capability.to_dict() if self._inter_system_capability else None,
            "discovered_instances": (
                self._inter_system_discovery.get_registry().get_summary()
                if self._inter_system_discovery else None
            ),
            "udp_discovered": (
                self._inter_system_udp_discovery.get_discovered_count()
                if self._inter_system_udp_discovery else 0
            ),
        }

    def get_inter_system_negotiator(self):
        """[P144] 获取任务协商器"""
        return self._inter_system_negotiator

    def get_inter_system_task_executor(self):
        """[P144] 获取任务执行器"""
        return self._inter_system_task_executor

    def enable_inter_system_communication(self) -> bool:
        """[P3修复] 手动启动/重启系统间通讯

        当初始化因 L8 降级而失败时，可调用此方法手动重试。
        会先停止已有组件，再重新初始化。

        Returns:
            bool: 启动成功返回 True，失败返回 False
        """
        # 先停止已有组件
        try:
            if self._inter_system_udp_discovery:
                self._inter_system_udp_discovery.stop()
        except Exception as e:
            logger.debug("enable_inter_system_communication 操作失败: %s", e)
        try:
            if self._inter_system_discovery:
                self._inter_system_discovery.stop()
        except Exception as e:
            logger.debug("enable_inter_system_communication 操作失败: %s", e)

        # 重新初始化
        self._init_inter_system_communication()
        if self._inter_system_enabled:
            logger.info("[P144] 系统间通讯手动启动成功")
        else:
            logger.warning("[P144] 系统间通讯手动启动失败: %s",
                           self._inter_system_init_error)
        return self._inter_system_enabled

    def disable_inter_system_communication(self) -> None:
        """[P3修复] 手动停止系统间通讯"""
        try:
            if self._inter_system_udp_discovery:
                self._inter_system_udp_discovery.stop()
        except Exception as e:
            logger.debug("disable_inter_system_communication 操作失败: %s", e)
        try:
            if self._inter_system_discovery:
                self._inter_system_discovery.stop()
        except Exception as e:
            logger.debug("disable_inter_system_communication 操作失败: %s", e)
        self._inter_system_enabled = False
        self._inter_system_init_error = "manually_disabled"
        logger.info("[P144] 系统间通讯已手动停止")
