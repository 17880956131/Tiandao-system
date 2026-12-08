"""hardware.encode — 从 aware 重导出（避免重复定义）"""
from .aware import HardwareAwareEncoder

# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class HardwareEncoder: pass

__all__ = ["HardwareEncoder", "HardwareAwareEncoder"]
