# -*- coding: utf-8 -*-
"""
系统间通讯协商机制（Inter-System Communication & Negotiation）

P144: 天道系统实例之间、天道系统与传统操作系统之间、天道系统与外部服务之间的
通讯协商机制。

核心概念：
1. 能力声明（Capability Declaration）：每个实例启动时声明自己的能力
2. 服务发现（Service Discovery）：实例之间互相发现
3. 任务协商（Task Negotiation）：多实例协同工作时的任务分配
4. 冲突解决（Conflict Resolution）：资源竞争时的协商机制

通讯层级：
L5: 应用层通讯（语义协商）— 意图理解、任务分配、能力声明
L4: 服务层通讯（协议协商）— REST/gRPC/WebSocket、服务发现
L3: 传输层通讯（连接管理）— TCP/UDP/HTTP、连接池
L2: 数据层通讯（格式协商）— JSON/MessagePack、序列化
L1: 物理层通讯（硬件抽象）— OSAL统一接口
"""
from .capability import CapabilityDeclaration, SystemCapability
from .discovery import ServiceDiscovery, ServiceRegistry
from .negotiation import TaskNegotiator, NegotiationResult, TaskRequest, TaskBid, TaskStatus
from .conflict import ConflictResolver, ConflictResolution, ConflictType, ResolutionStrategy
from .http_discovery import DiscoveryServer, DiscoveryClient
from .task_executor import TaskExecutor, TaskExecutionContext, ExecutionStatus
from .real_task_executor import RealTaskExecutor
from .agent_communication import AgentCommunicationAdapter
# [P144 帧投递断链修复] L2 数据层 + L3 传输层（新增，向后兼容）
from .frame import Frame, FrameType, FrameCodec, StreamFramer, FrameDecodeError
from .tcp_transport import TcpFrameNode, build_task_frame, parse_task_frame

__all__ = [
    "CapabilityDeclaration", "SystemCapability",
    "ServiceDiscovery", "ServiceRegistry",
    "TaskNegotiator", "NegotiationResult", "TaskRequest", "TaskBid", "TaskStatus",
    "ConflictResolver", "ConflictResolution", "ConflictType", "ResolutionStrategy",
    "DiscoveryServer", "DiscoveryClient",
    "TaskExecutor", "TaskExecutionContext", "ExecutionStatus",
    "RealTaskExecutor",
    "AgentCommunicationAdapter",
    # [P144 帧投递] 新增导出
    "Frame", "FrameType", "FrameCodec", "StreamFramer", "FrameDecodeError",
    "TcpFrameNode", "build_task_frame", "parse_task_frame",
]
