"""薄壳: distributed.compute（补丁37 转正 — 协议层落地，正本见 protocol.py）"""
from common.L4_0_engines.infra.distributed.compute.protocol import (
    MessageProtocol,
    TaskType,
    ComputeTask,
    ComputeResult,
    ComputeDispatcher,
)

__all__ = [
    "MessageProtocol", "TaskType", "ComputeTask",
    "ComputeResult", "ComputeDispatcher",
]

from common.L3_0_base.compute.worker import L3BaseComputeWorker

# 兼容别名：infra/distributed/__init__.py 以 ComputeWorker 导入（P37 修复丢失的导出名）
ComputeWorker = L3BaseComputeWorker  # noqa: F401

# P37 生产接线：DistributedComputeOrchestrator 从 pass 存根转正（正本见 orchestrator.py）
from common.L4_0_engines.infra.distributed.compute.orchestrator import (
    DistributedComputeOrchestrator,
)
