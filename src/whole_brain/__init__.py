"""
whole_brain — 全脑认知意识模型 WB-CCM（三才四层架构第2层，魂）

魂魄分离中的"魂"——认知主体、思维灵魂。
不造零件，只按配置组装 foundation 提供的组件。

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity.whole_brain_model
规范名称: WB-CCM（全脑认知意识模型），主入口 BrainSoul.think()
若看到 TiandaoCoreModel / self_assembling_model → 均为已废弃的历史别名

架构（v1.2 内核填充后）：
  core/            认知矩阵核心（薄壳，物理在 common.L4_1_models.matrix）
  quantum/         量子认知计算支撑层（薄壳，意识区域的量子效应运转引擎）
  consciousness/   意识涌现聚合薄壳（重导出 BR5+BR17 意识相关组件）
  state/           状态管理层（HCS状态 + 全脑状态）
  training/        统一训练入口薄壳（单一训练循环 + 多损失分量）
  assembler/       全脑动态组装（已落地：registry + dynamic）
  interfaces/      标准接口（已落地：soul + state + brain_soul → BrainSoul 是主入口）
  configs/         配置文件（按需引用 configs/model/cognitive/cognitive_matrix_assembly.yaml）
"""

__version__ = "1.2.0"

_CLS = {
    "CognitiveMatrixCore": ("whole_brain.core", "CognitiveMatrixCore"),
    "MatrixState": ("whole_brain.core", "MatrixState"),
    "get_cognitive_matrix_core": ("whole_brain.core", "get_cognitive_matrix_core"),
    "get_component_registry": ("whole_brain.assembler", "get_component_registry"),
    "CognitiveComponentRegistry": ("whole_brain.assembler", "CognitiveComponentRegistry"),
    "get_dynamic_brain_assembler": ("whole_brain.assembler", "get_dynamic_brain_assembler"),
    "DynamicBrainAssembler": ("whole_brain.assembler", "DynamicBrainAssembler"),
    "SoulInterface": ("whole_brain.interfaces", "SoulInterface"),
    "SoulState": ("whole_brain.interfaces", "SoulState"),
    "SoulWeights": ("whole_brain.interfaces", "SoulWeights"),
    "BrainSoul": ("whole_brain.interfaces", "BrainSoul"),
    "QuantumCognitiveSystem": ("whole_brain.quantum", "QuantumCognitiveSystem"),
    "HilbertConsciousnessSpace": ("whole_brain.quantum", "HilbertConsciousnessSpace"),
    "HilbertStabilityController": ("whole_brain.quantum", "HilbertStabilityController"),
    "get_quantum_engine": ("whole_brain.quantum", "get_quantum_engine"),
    "ConsciousnessGate": ("whole_brain.consciousness", "ConsciousnessGate"),
    "MetaCognitionLayer": ("whole_brain.consciousness", "MetaCognitionLayer"),
    "ConsciousnessLayer": ("whole_brain.consciousness", "ConsciousnessLayer"),
    "get_consciousness_layer": ("whole_brain.consciousness", "get_consciousness_layer"),
    "HilbertStateManager": ("whole_brain.state", "HilbertStateManager"),
    "BrainStateManager": ("whole_brain.state", "BrainStateManager"),
    "get_hilbert_state_manager": ("whole_brain.state", "get_hilbert_state_manager"),
    "get_brain_state_manager": ("whole_brain.state", "get_brain_state_manager"),
    "WholeBrainTrainer": ("whole_brain.training", "WholeBrainTrainer"),
    "get_whole_brain_trainer": ("whole_brain.training", "get_whole_brain_trainer"),
    "peek_whole_brain_trainer": ("whole_brain.training", "peek_whole_brain_trainer"),
}

def __getattr__(name):
    if name in _CLS:
        module_path, attr = _CLS[name]
        import importlib
        mod = importlib.import_module(module_path)
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'whole_brain' has no attribute {name!r}")

__all__ = list(_CLS.keys())
