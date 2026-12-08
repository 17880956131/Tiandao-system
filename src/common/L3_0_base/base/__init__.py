"""L3_0_base.base 包 — 基类定义（PEP 562 惰性加载）。

设计变更（规则W/P866）：原实现在此处顶层贪婪导入 60+ 子模块，任何
`from common.L3_0_base.base import X` 都会执行全部子模块初始化，经
autoregressive 等模块顶层 `import torch` 强制加载约 280MB，即使调用方
只需要纯标准库的轻量类。现改为模块级 __getattr__ 按需导入：
  - `from common.L3_0_base.base import X` 写法完全兼容；
  - 仅在真正访问某符号时才导入其所在子模块，无关重模块不再驻留。
"""
from __future__ import annotations

import importlib

_P = "common.L3_0_base.base."

# 导出名 → 所在子模块路径
_LAZY = {
    "BaseAgent": _P + "agent.agent",
    "BaseAttention": _P + "attention.attention",
    "AutoregressiveGeneratorMixin": _P + "autoregressive.autoregressive",
    "BindMixin": _P + "bind.bind",
    "BaseBusinessSystem": _P + "business.system",
    "BaseCerebellumController": _P + "cerebellum.controller",
    "BaseCognitiveAxis": _P + "cognitive.axis",
    "BaseCognitiveModule": _P + "cognitive.module",
    "ModuleComposer": _P + "composer.composer",
    "ConsciousnessField": _P + "consciousness.field",
    "ConsciousnessModulatedMixin": _P + "consciousness.modulated",
    "ConsciousnessProver": _P + "consciousness.proof",
    "BaseDecoder": _P + "decoder.decoder",
    "DecoderContractMixin": _P + "decoder.decoder",
    "normalize_decoder_output": _P + "decoder.decoder",
    "BaseEncoderL329": _P + "encoder.encoder",
    "L3BaseEnsemble": _P + "ensemble.ensemble",
    "BaseEntityManager": _P + "entity.manager",
    "BaseMemorySystem": _P + "entity.memory_system",
    "BaseExecutor": _P + "executor.executor",
    "BaseComponent": _P + "feature.base_component",
    "BaseFeature": _P + "feature.base_feature",
    "BaseSkillOrchestrator": _P + "feature.base_orchestrator",
    "BaseExtractor": _P + "feature.extraction_base",
    "BaseComponentRegistry": _P + "feature.registry",
    "FeatureTopology": _P + "feature.topology",
    "ModuleHealthReporter": _P + "health.tracker",
    "HilbertStabilityController": _P + "hilbert.stability",
    "BaseKnowledgeGraph": _P + "knowledge.graph",
    "BaseLearningSystem": _P + "learning.learning",
    "BaseLearningRule": _P + "learning.rule",
    "BaseLifecycleManager": _P + "lifecycle.lifecycle",
    "ModuleMixin": _P + "mixin.mixin",
    "BaseModelEnsemble": _P + "model.ensemble",
    "IModel": _P + "model.interface",
    "L3BaseSelfModel": _P + "model.self_model",
    "BaseMonitor": _P + "monitor.monitor",
    "BaseModule": _P + "module.module",
    "BaseNeuralLayer": _P + "neural.layer",
    "BaseNeuron": _P + "neuron.neuron",
    "BaseOptimizer": _P + "optimizer.optimizer",
    "L3BasePerception": _P + "perception.perception",
    "AlgorithmPlugin": _P + "plugin.plugin",
    "BaseBranchPredictor": _P + "predictor.base",
    "BaseReasoner": _P + "reasoner.reasoner",
    "BaseRetriever": _P + "retriever.retriever",
    "BaseScheduler": _P + "scheduler.scheduler",
    "BaseSecurityModule": _P + "security.module",
    "SensoryCodecMixin": _P + "sensory.codec",
    "SensorAdapter": _P + "sensory.sensor_adapter",
    "BaseServiceRegistry": _P + "service.registry",
    "BaseSingleton": _P + "singleton.singleton",
    "BaseSleepSystem": _P + "sleep.system",
    "BaseLIFNeuron": _P + "snn.lif_neuron",
    "BasePlasticityRule": _P + "snn.plasticity_rule",
    "BaseSpikingNeuralNetwork": _P + "snn.snn",
    "BaseSparseAttention": _P + "sparse.attention",
    "BaseStage": _P + "stage.stage",
    "BaseStatefulMixin": _P + "stateful.mixin",
    "SystemState": _P + "stateful.system_state",
    "BaseToolIntegrator": _P + "tool.integrator",
    "BaseToolRegistry": _P + "tool.tool_registry",
    "BaseTrainer": _P + "trainer.trainer",
    "BaseWorldModel": _P + "world.model",
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(target), name)
    globals()[name] = value  # 缓存，后续访问直接命中全局
    return value


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY.keys()))


__all__ = list(_LAZY.keys())
