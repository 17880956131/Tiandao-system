# -*- coding: utf-8 -*-
"""
统一模型接口基类

整合两套 IModel 接口定义：
1. core/model_management/model_interface.py - PyTorch风格（forward/train/eval/to/state_dict）
2. models/base/model_interface.py - 服务风格（initialize/process/get_status/shutdown）

所有神经网络类都应同时继承 IModel 和 nn.Module，
通过统一的接口规范实现模型的可替换性和动态组合。

使用方式：
  class MyModel(nn.Module, IModel):
      def __init__(self):
          nn.Module.__init__(self)
          IModel.__init__(self)  # 提供 _initialized, _config, logger

      def forward(self, x):
          return x

      def initialize(self, config=None) -> bool:
          self._initialized = True
          return True

      def process(self, input_data):
          return self.forward(input_data)

      def get_status(self) -> dict:
          return {"initialized": self._initialized}

      def shutdown(self) -> bool:
          return True
"""

import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import logging


class IModel(ABC):
    """
    统一模型接口 — 整合 PyTorch 风格 + 服务风格

    PyTorch 风格方法：
      forward, train, eval, to, state_dict, load_state_dict, parameters

    服务风格方法：
      initialize, process, get_status, shutdown, is_initialized, set_config, get_config

    所有方法提供默认实现（返回空值），子类只需覆盖需要的方法。
    """

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._initialized = False
        self._config: Dict[str, Any] = {}
        self._is_training = False
        self._device = None

    # === PyTorch 风格方法 ===

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any:
        """前向传播 — 子类必须实现"""
        ...

    def train(self, mode: bool = True) -> 'IModel':
        """设置训练模式"""
        self._is_training = mode
        return self

    def eval(self) -> 'IModel':
        """设置评估模式"""
        self._is_training = False
        return self

    def to(self, device) -> 'IModel':
        """移动到指定设备"""
        self._device = device
        return self

    @property
    def device(self) -> Optional[str]:
        """获取当前设备"""
        return self._device

    def state_dict(self) -> Dict[str, Any]:
        """获取模型状态"""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True):
        """加载模型状态"""
        pass

    def parameters(self) -> List[Any]:
        """获取模型参数"""
        return []

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "name": self.__class__.__name__,
            "config": self._config,
            "initialized": self._initialized,
            "training": self._is_training,
            "device": str(self._device) if self._device else None,
        }

    # === 服务风格方法 ===

    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """初始化模型 — 子类应覆盖"""
        self._initialized = True
        if config:
            self._config.update(config)
        return True

    @abstractmethod
    def process(self, input_data: Any) -> Any:
        """处理输入数据 — 子类必须实现"""
        ...

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """获取模型状态 — 子类必须实现"""
        ...

    @abstractmethod
    def shutdown(self) -> bool:
        """关闭模型 — 子类必须实现"""
        ...

    def is_initialized(self) -> bool:
        """检查模型是否已初始化"""
        return self._initialized

    def set_config(self, config: Dict[str, Any]):
        """设置模型配置"""
        self._config.update(config)

    def get_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return self._config.copy()


# === 领域特定接口 ===

class IWorldModel(IModel):
    """[DEPRECATED #69 2026-12-01] 世界模型协议标记（遗留 ABC）。

    概念归一化后，世界模型唯一权威具体基类为
    :class:`common.L3_0_base.base.world.model.BaseWorldModel`，其已提供
    ``predict / get_status / simulate / get_prediction_horizon`` 世界模型协议面。
    本类保留为纯接口协议（不提供任何实现），仅供既有外部后端 / 工厂做
    ``isinstance`` 路由与类型检查；新代码应直接继承 ``BaseWorldModel``，不要再
    从本类派生。子类化本类时发出 ``DeprecationWarning``。

    说明：本协议继承自通用 :class:`IModel`，其 ``forward/process/shutdown``
    等服务风格方法属于通用模型接口，不在 #69 WorldModel 归一化范围内；
    本类不构成与 ``BaseWorldModel`` 平行的具体可继承基类。
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        warnings.warn(
            "IWorldModel is deprecated; subclass the authoritative "
            "BaseWorldModel (common.L3_0_base.base.world.model) instead of "
            "inheriting this legacy protocol marker.",
            DeprecationWarning,
            stacklevel=2,
        )

    @abstractmethod
    def predict(self, state: Any, action: Any) -> Any:
        """预测未来状态"""

    @abstractmethod
    def simulate(self, initial_state: Any, actions: list) -> Any:
        """模拟一系列动作"""

    @abstractmethod
    def get_prediction_horizon(self) -> int:
        """获取预测时间范围"""


class ICognitiveModel(IModel):
    """认知模型接口"""

    @abstractmethod
    def learn(self, data: Any) -> Any:
        """学习新知识"""

    @abstractmethod
    def reason(self, query: Any) -> Any:
        """进行推理"""

    @abstractmethod
    def recall(self, key: Any) -> Any:
        """回忆相关信息"""


class INeuralModel(IModel):
    """神经网络模型接口"""

    @abstractmethod
    def train_model(self, X: Any, y: Any, epochs: int = 100) -> Dict[str, Any]:
        """训练模型"""

    @abstractmethod
    def evaluate(self, X: Any, y: Any) -> Dict[str, Any]:
        """评估模型"""

    @abstractmethod
    def save_model(self, filepath: str) -> bool:
        """保存模型"""

    @abstractmethod
    def load_model(self, filepath: str) -> bool:
        """加载模型"""


class ISpikingNeuralNetwork(IModel):
    """脉冲神经网络接口"""

    @abstractmethod
    def spike(self, input_data: Any) -> Any:
        """处理脉冲输入"""

    @abstractmethod
    def learn_stdp(self, pre_spikes: Any, post_spikes: Any) -> Any:
        """使用STDP学习规则"""

    @abstractmethod
    def get_spike_rates(self) -> Dict[str, Any]:
        """获取脉冲率"""


class ITransformerModel(IModel):
    """Transformer模型接口"""

    @abstractmethod
    def generate(self, prompt: str, max_length: int = 100) -> str:
        """生成文本"""

    @abstractmethod
    def encode(self, text: str) -> Any:
        """编码文本"""

    @abstractmethod
    def decode(self, embeddings: Any) -> str:
        """解码嵌入"""


class IVisionModel(IModel):
    """视觉模型接口"""

    @abstractmethod
    def detect_objects(self, image: Any) -> Any:
        """检测图像中的对象"""

    @abstractmethod
    def classify_image(self, image: Any) -> Any:
        """分类图像"""

    @abstractmethod
    def segment_image(self, image: Any) -> Any:
        """图像分割"""


class IAudioModel(IModel):
    """音频模型接口"""

    @abstractmethod
    def transcribe(self, audio: Any) -> str:
        """转录音频"""

    @abstractmethod
    def recognize_speech(self, audio: Any) -> Any:
        """语音识别"""

    @abstractmethod
    def synthesize_speech(self, text: str) -> Any:
        """语音合成"""


class IMemoryModel(IModel):
    """记忆模型接口"""

    @abstractmethod
    def store(self, key: Any, value: Any) -> bool:
        """存储记忆"""

    @abstractmethod
    def retrieve(self, key: Any) -> Any:
        """检索记忆"""

    @abstractmethod
    def forget(self, key: Any) -> bool:
        """遗忘记忆"""

    @abstractmethod
    def get_memory_size(self) -> int:
        """获取记忆大小"""


class IKnowledgeGraph(IModel):
    """知识图谱接口"""

    @abstractmethod
    def add_entity(self, entity: str, attributes: Dict[str, Any]) -> bool:
        """添加实体"""

    @abstractmethod
    def add_relation(self, source: str, relation: str, target: str) -> bool:
        """添加关系"""

    @abstractmethod
    def query(self, query: str) -> Any:
        """查询知识图谱"""

    @abstractmethod
    def get_entity_count(self) -> int:
        """获取实体数量"""


__all__ = [
    'IModel',
    'IWorldModel',
    'ICognitiveModel',
    'INeuralModel',
    'ISpikingNeuralNetwork',
    'ITransformerModel',
    'IVisionModel',
    'IAudioModel',
    'IMemoryModel',
    'IKnowledgeGraph',
]
