from __future__ import annotations
r"""SensoryMixin — re-export 桥接壳（向后兼容）

原实现已下沉到 L2：
  common.L2_0_tools.training.learn.orchestrator.sensory

保留本文件仅为向下兼容。新代码请直接 import L2 路径。
"""

from common.L2_0_tools.training.learn.orchestrator.sensory import SensoryMixin  # noqa: F401 — re-export

__all__ = ["SensoryMixin"]
