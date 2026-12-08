"""LIF 神经元模块 — 重导出外观层（已废弃，保留向后兼容）。

本文件不包含任何实际实现，仅从 `components/` 子包重导出以下符号：
  - LIF 神经元相关类（来自 components.lif_neurons / numpy_snn / numba_snn / npu_vla）
  - 学习系统类（来自 components.learning_systems）
  - 生命周期管理类（来自 components.neuron_lifecycle / integrated_systems）
  - 细胞网格（来自 components.cellular_grid）

新代码请直接从 `common.L4_1_models.snn.components` 导入。
本文件保留是因为 snn 包内多个模块（spiking_rnn / spiking_cnn / snn_processor /
integrated_snn / brain_fluid_orchestrator）以及外部调用方仍依赖此路径。
"""
from .component_set import (
    LIFNeuronArray,
    AdaptiveLIFNeuron,
    LIFNeuron,
    LIFLayer,
    NumPyLIFNeuron,
    NumPyLIFLayer,
    NumPySNN,
    NumPyTemporalFusionSNN,
    NumbaAcceleratedSNN,
    NPUSNNWrapper,
    HybridVLASystem,
    get_hardware_info,
    _HAS_NUMBA,
    _HAS_NPU,
    CellularGrid,
    cellular_to_spike_train,
    Experience,
    STDPLearning,
    MetaLearningController,
    ExperienceReplayBuffer,
    MemorySystem,
    RealTimeLearningSystem,
    NeuronState,
    NeuronMetadata,
    Synapse,
    NeuronLifecycleManager,
    LifecycleAwareCellularGrid,
    LifecycleAwareSNN,
    LearningEnabledHybridVLA,
)

__all__ = [
    'LIFNeuronArray', 'AdaptiveLIFNeuron', 'LIFNeuron', 'LIFLayer',
    'NumPyLIFNeuron', 'NumPyLIFLayer', 'NumPySNN', 'NumPyTemporalFusionSNN',
    'NumbaAcceleratedSNN', 'NPUSNNWrapper', 'HybridVLASystem',
    'get_hardware_info', '_HAS_NUMBA', '_HAS_NPU',
    'CellularGrid', 'cellular_to_spike_train',
    'Experience', 'STDPLearning', 'MetaLearningController',
    'MemorySystem', 'RealTimeLearningSystem', 'ExperienceReplayBuffer',
    'NeuronState', 'NeuronMetadata', 'Synapse', 'NeuronLifecycleManager',
    'LifecycleAwareCellularGrid', 'LifecycleAwareSNN',
    'LearningEnabledHybridVLA',
]
