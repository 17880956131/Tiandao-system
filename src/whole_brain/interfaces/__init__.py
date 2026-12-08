"""whole_brain.interfaces — 标准接口（魂与魄的边界）"""

from whole_brain.interfaces.soul import SoulInterface
from whole_brain.interfaces.state import SoulState, SoulWeights
from whole_brain.interfaces.brain_soul import BrainSoul

__all__ = ["SoulInterface", "SoulState", "SoulWeights", "BrainSoul"]
