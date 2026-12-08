# -*- coding: utf-8 -*-
"""
CognitiveModelInterface — 认知模型抽象接口（模型无关的系统层契约）

设计目标（P142）：
  破解"系统层匹配LLM、全脑模型未完成无法对接"的鸡生蛋困境。
  系统层只依赖此接口，不依赖具体模型实现（BrainSoul / LLM / 混合模型）。
  任何实现此接口的模型都可以被系统层无缝替换。

接口契约：
  - 输入: 感知帧字典(vision/audio/touch) + 文本指令 + 历史状态
  - 输出: 动作字典(text/speech/action) + 内部状态 + 元信息(置信度/注意力)
  - 生命周期: initialize → think(循环) → learn → shutdown

与现有代码的关系：
  - BrainSoul.think(perception) 已匹配此接口的 think 方法签名
  - SystemOrchestrator._brain_soul.think(percept) 可直接替换为接口调用
  - LLM适配器包装Ollama/API调用，实现相同接口
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class CognitiveModelInterface(ABC):
    """认知模型抽象基类 — 系统层与模型层之间的稳定契约

    实现此接口的模型可以被系统层无缝替换：
    - BrainSoulAdapter: 包装全脑模型（WB-CCM）
    - LLMAdapter: 包装传统语言模型（Ollama/API）
    - HybridAdapter: 混合模型（LLM做语言+全脑做感知）
    """

    # ── 生命周期 ──

    @abstractmethod
    def initialize(self, config: Optional[Dict[str, Any]] = None) -> bool:
        """初始化模型（加载权重、配置、硬件）

        Args:
            config: 覆盖默认配置的参数字典

        Returns:
            True=初始化成功, False=失败
        """
        ...

    @abstractmethod
    def is_ready(self) -> bool:
        """模型是否已就绪可进行推理"""
        ...

    # ── 核心推理 ──

    @abstractmethod
    def think(self, perception: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """一次认知推理（系统层每tick调用）

        Args:
            perception: 感知帧字典，标准格式：
                {
                    "text": str,           # 文本指令/对话输入
                    "vision": np.ndarray,  # 视觉帧 (H,W,3) uint8，可选
                    "audio": np.ndarray,   # 音频帧 (N,) float32，可选
                    "touch": np.ndarray,   # 触觉帧，可选
                    "context": Dict,       # 上下文/历史状态，可选
                }

        Returns:
            动作输出字典，标准格式：
                {
                    "text": str,              # 文本回复
                    "speech": str,            # 待TTS的语音文本（可选）
                    "action": Dict,           # 动作指令（可选）
                    "confidence": float,      # 整体置信度 0-1
                    "attention": Dict,        # 注意力分布（可选）
                    "state": Dict,            # 内部状态快照（可选）
                    "error": str,             # 错误信息（失败时）
                }
        """
        ...

    # ── 学习/训练 ──

    @abstractmethod
    def learn(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """一次学习/训练更新

        Args:
            data: 训练数据，格式由具体实现定义
                {
                    "input": Any,
                    "target": Any,
                    "reward": float,  # 强化学习信号（可选）
                }

        Returns:
            {"loss": float, "updated": bool} 或 {"error": str}
        """
        ...

    # ── 状态管理 ──

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """获取模型当前内部状态（用于持久化/快照）"""
        ...

    @abstractmethod
    def set_state(self, state: Dict[str, Any]) -> bool:
        """恢复模型内部状态（从快照加载）"""
        ...

    @abstractmethod
    def shutdown(self) -> None:
        """关闭模型，释放资源"""
        ...

    # ── 元信息 ──

    @abstractmethod
    def get_capabilities(self) -> Dict[str, Any]:
        """获取模型能力声明（系统层据此决定调度策略）

        Returns:
            {
                "model_type": str,       # "whole_brain" / "llm" / "hybrid"
                "supports_vision": bool,
                "supports_audio": bool,
                "supports_touch": bool,
                "supports_online_learning": bool,
                "max_context_length": int,
                "estimated_latency_ms": float,
            }
        """
        ...


class CognitiveModelRegistry:
    """认知模型注册表 — 系统层通过此注册表获取模型实例，不直接import具体类

    用法：
        # 启动时注册
        CognitiveModelRegistry.register("brain", BrainSoulAdapter())
        CognitiveModelRegistry.register("llm", LLMAdapter())

        # 系统层使用
        model = CognitiveModelRegistry.get("brain")  # 或 "llm"
        result = model.think(perception)

        # 运行时切换（热替换）
        CognitiveModelRegistry.set_active("llm")
    """

    _models: Dict[str, CognitiveModelInterface] = {}
    _active: Optional[str] = None

    @classmethod
    def register(cls, name: str, model: CognitiveModelInterface) -> None:
        """注册一个认知模型实例"""
        cls._models[name] = model
        if cls._active is None:
            cls._active = name

    @classmethod
    def get(cls, name: Optional[str] = None) -> Optional[CognitiveModelInterface]:
        """获取指定模型，未指定则返回当前活跃模型"""
        if name is None:
            name = cls._active
        return cls._models.get(name)

    @classmethod
    def set_active(cls, name: str) -> bool:
        """切换当前活跃模型（热替换）"""
        if name in cls._models:
            cls._active = name
            return True
        return False

    @classmethod
    def list_models(cls) -> Dict[str, Dict[str, Any]]:
        """列出所有已注册模型及其能力"""
        return {
            name: model.get_capabilities()
            for name, model in cls._models.items()
        }

    @classmethod
    def clear(cls) -> None:
        """清空注册表（仅用于测试）"""
        cls._models.clear()
        cls._active = None
