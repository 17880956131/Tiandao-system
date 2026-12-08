# -*- coding: utf-8 -*-
"""SNN模块 - 脉冲神经网络

金字塔沉积结构（v3.2.0 重构）：
  snn/
  ├── processor.py          ← SNN 统一入口（根目录保留）
  ├── resource_snn.py       ← 资源监控（根目录保留）
  ├── lif_neuron.py         ← LIF神经元重导出（根目录保留，有外部引用）
  ├── architectures/        ← 网络架构变体
  │   ├── spiking_cnn.py
  │   └── spiking_rnn.py
  ├── spike/                ← 脉冲处理
  │   ├── pulse_encoder.py
  │   ├── spike_processing.py
  │   ├── spike_recorder.py
  │   └── spike_scheduler.py
  └── learning/             ← 学习规则
      ├── synaptic_plasticity.py
      └── trainer.py
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .lif_neuron import (
        LIFNeuronArray, AdaptiveLIFNeuron, LIFNeuron, LIFLayer,
        NumPyLIFNeuron, NumPyLIFLayer, NumPySNN, NumPyTemporalFusionSNN,
        NumbaAcceleratedSNN, NPUSNNWrapper, HybridVLASystem, get_hardware_info,
        Experience, STDPLearning, MetaLearningController, MemorySystem,
        RealTimeLearningSystem, LearningEnabledHybridVLA
    )
    from .spike.processing import SpikeEncoder, SpikeDecoder, STDP, STP, SpikeProcessing
    from .processor import SNNProcessor
    from .architectures.spiking_cnn import SpikingConv2d, SpikingMaxPool2d, SpikingCNN
    from .architectures.spiking_rnn import SpikingRNN, SpikingLSTM
    from .learning.trainer import SNNTrainer, SimpleClassificationDataset, create_simple_classification_dataloaders
    from .resource import GlobalResourceMonitor, EnergyConsumptionCalculator, AdaptiveScalingEngine, EfficiencyOptimizer, ResourceSNN
    from .spike.recorder import SpikeTimingRecorder, AdaptiveParamController
    from .spike.scheduler import GlobalSpikeScheduler
    from .learning.synaptic_plasticity import SynapticPlasticityController, STDPLearning
    from .spike.pulse_encoder import PulseEncoder

__all__ = [
    "LIFNeuronArray", "AdaptiveLIFNeuron", "LIFNeuron", "LIFLayer",
    "NumPyLIFNeuron", "NumPyLIFLayer", "NumPySNN", "NumPyTemporalFusionSNN",
    "NumbaAcceleratedSNN", "NPUSNNWrapper", "HybridVLASystem", "get_hardware_info",
    "Experience", "STDPLearning", "MetaLearningController", "MemorySystem",
    "RealTimeLearningSystem", "LearningEnabledHybridVLA",
    "CellularGrid", "cellular_to_spike_train",
    "SpikeEncoder", "SpikeDecoder", "STDP", "STP", "SpikeProcessing",
    "SNNProcessor",
    "SpikingConv2d", "SpikingMaxPool2d", "SpikingCNN",
    "SpikingRNN", "SpikingLSTM",
    "SNNTrainer", "SimpleClassificationDataset", "create_simple_classification_dataloaders",
    "GlobalResourceMonitor", "EnergyConsumptionCalculator",
    "AdaptiveScalingEngine", "EfficiencyOptimizer", "ResourceSNN",
    "SpikeTimingRecorder", "AdaptiveParamController",
    "GlobalSpikeScheduler", "SynapticPlasticityController", "STDPLearning",
    "PulseEncoder",
    # 生命周期管理类
    "NeuronState", "NeuronMetadata", "Synapse", "NeuronLifecycleManager",
    "LifecycleAwareCellularGrid", "LifecycleAwareSNN",
    # [2026-08-01 P0-1] 替代梯度核心
    "SurrogateSpikeFn", "SurrogateLIF", "surrogate_spike_apply", "get_surrogate_gradient",
]


def __getattr__(name):
    if name in __all__:
        import importlib
        mapping = {
            "LIFNeuronArray": "lif_neuron", "AdaptiveLIFNeuron": "lif_neuron",
            "LIFNeuron": "lif_neuron", "LIFLayer": "lif_neuron",
            "NumPyLIFNeuron": "lif_neuron", "NumPyLIFLayer": "lif_neuron",
            "NumPySNN": "lif_neuron", "NumPyTemporalFusionSNN": "lif_neuron",
            "NumbaAcceleratedSNN": "lif_neuron", "NPUSNNWrapper": "lif_neuron",
            "HybridVLASystem": "lif_neuron", "get_hardware_info": "lif_neuron",
            "Experience": "lif_neuron", "STDPLearning": "lif_neuron",
            "MetaLearningController": "lif_neuron", "MemorySystem": "lif_neuron",
            "RealTimeLearningSystem": "lif_neuron", "LearningEnabledHybridVLA": "lif_neuron",
            "CellularGrid": "lif_neuron", "cellular_to_spike_train": "lif_neuron",
            "NeuronState": "lif_neuron", "NeuronMetadata": "lif_neuron",
            "Synapse": "lif_neuron", "NeuronLifecycleManager": "lif_neuron",
            "LifecycleAwareCellularGrid": "lif_neuron", "LifecycleAwareSNN": "lif_neuron",
            "SpikeEncoder": "spike.processing", "SpikeDecoder": "spike.processing",
            "STDP": "spike.processing", "STP": "spike.processing",
            "SpikeProcessing": "spike.processing",
            "SNNProcessor": "processor",
            "SpikingConv2d": "architectures.spiking_cnn",
            "SpikingMaxPool2d": "architectures.spiking_cnn",
            "SpikingCNN": "architectures.spiking_cnn",
            "SpikingRNN": "architectures.spiking_rnn", "SpikingLSTM": "architectures.spiking_rnn",
            "SNNTrainer": "learning.trainer",
            "SimpleClassificationDataset": "learning.trainer",
            "create_simple_classification_dataloaders": "learning.trainer",
            "GlobalResourceMonitor": "resource", "EnergyConsumptionCalculator": "resource",
            "AdaptiveScalingEngine": "resource", "EfficiencyOptimizer": "resource", "ResourceSNN": "resource",
            "SpikeTimingRecorder": "spike.recorder", "AdaptiveParamController": "spike.recorder",
            "GlobalSpikeScheduler": "spike.scheduler",
            "SynapticPlasticityController": "learning.synaptic_plasticity",
            "PulseEncoder": "spike.pulse_encoder",
            # [2026-08-01 P0-1] 替代梯度核心
            "SurrogateSpikeFn": "surrogate_gradient",
            "SurrogateLIF": "surrogate_gradient",
            "surrogate_spike_apply": "surrogate_gradient",
            "get_surrogate_gradient": "surrogate_gradient",
        }
        mod_name = mapping.get(name, name.lower().replace(" ", "_"))
        mod = importlib.import_module(f".{mod_name}", __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
