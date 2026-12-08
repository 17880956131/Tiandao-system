"""虚拟屏类型定义 — L1 定义层版本"""

from dataclasses import dataclass, field
from typing import Dict, Any


class ScreenPixel:
    r: int = 0
    g: int = 0
    b: int = 0
    a: int = 255


# [P0-D 规则修复] 原为普通类+类型注解（无 __init__），
# DrawCommand(action_type=..., params=...) 构造必抛 TypeError——
# processor.py 生产路径 execute_cycle 会崩。改为 dataclass 保持属性兼容。
@dataclass
class DrawCommand:
    action_type: str = "tap"
    params: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0
    sequence_id: int = 0
