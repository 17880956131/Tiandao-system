"""STC 组件类型定义 — L1 定义层版本"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class STCComponent:
    name: str
    type: str
    status: str
    metadata: Dict[str, Any]
