"""
whole_brain.interfaces.soul — 魂的标准接口

魄（tiandao）通过这个接口与魂（whole_brain）交互。
魂不直接碰硬件，通过这个接口接收魄传来的参数。
"""

from typing import Any, Dict, Optional
from abc import ABC, abstractmethod


class SoulInterface(ABC):
    """魂的标准接口 — 魄通过这个接口与魂交互"""

    @abstractmethod
    def awaken(self, hw_profile: Any, resource_quota: Any, config: dict) -> bool:
        """唤醒 — 魄加载魂时调用，魂根据参数动态组装"""
        ...

    @abstractmethod
    def think(self, perception: Any) -> Any:
        """思考 — 接收感知，产生思维"""
        ...

    @abstractmethod
    def speak(self, text: str) -> Dict[str, Any]:
        """发声 — 语音输出接口（与魄侧 TTS 对齐：魂侧必须有输出通道，
        否则"模型想说话但没嘴" → 两端断线）。实现应委托系统侧 TTS
        （AcousticLoopback/SAPI5），L8：不可用返回 {ok:False} 不 crash。
        """
        ...

    @abstractmethod
    def learn(self, experience: Any) -> None:
        """学习 — 从经验中成长"""
        ...

    @abstractmethod
    def sleep(self) -> None:
        """休眠 — 记忆巩固"""
        ...

    @abstractmethod
    def get_state(self) -> "SoulState":
        """获取状态快照 — 魄用来保存checkpoint"""
        ...

    @abstractmethod
    def set_state(self, state: "SoulState") -> None:
        """恢复状态 — 魄从checkpoint恢复"""
        ...

    @abstractmethod
    def get_weights(self) -> "SoulWeights":
        """获取权重 — 魄用来保存训练结果"""
        ...

    @abstractmethod
    def set_weights(self, weights: "SoulWeights") -> None:
        """加载权重 — 魄从checkpoint加载"""
        ...

    @abstractmethod
    def shutdown(self) -> None:
        """关闭 — 魄销毁魂之前调用"""
        ...
