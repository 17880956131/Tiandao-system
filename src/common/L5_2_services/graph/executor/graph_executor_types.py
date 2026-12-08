"""stub: graph_executor_types — 图执行器类型定义"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


from common.L1_0_definitions.types.knowledge_graph.executor_types import PrecisionLevel


from common.L1_0_definitions.types.knowledge_graph.executor_types import ComputeNode


from common.L1_0_definitions.types.knowledge_graph.executor_types import FreeBlock


from common.L1_0_definitions.types.knowledge_graph.executor_types import MemoryBlock


from common.L1_0_definitions.types.knowledge_graph.executor_types import PrecisionProfile


__all__ = ["ComputeNode", "FreeBlock", "MemoryBlock", "PrecisionProfile", "PrecisionLevel"]
