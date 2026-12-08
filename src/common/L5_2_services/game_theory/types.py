"""游戏理论类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.game_theory.game_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.game_theory.game_types import GameModel

__all__ = ["GameModel"]
