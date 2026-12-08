"""
STC标准化接口定义
"""

from common.L1_0_definitions.types.stc.standards.interface_definition import InterfaceDefinition
from common.L1_0_definitions.types.stc.standards.protocol_specification import ProtocolSpecification
from .compatibility_adapter import CompatibilityAdapter

__all__ = [
    'InterfaceDefinition',
    'ProtocolSpecification',
    'CompatibilityAdapter'
]
