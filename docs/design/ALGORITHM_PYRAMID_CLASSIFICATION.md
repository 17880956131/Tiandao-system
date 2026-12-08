# 算法金字塔归属分类文档

> **版本**: v1.1  
> **日期**: 2026-07-15  
> **状态**: 🟢 迁移完成（4批次算法下沉到L4_1模型层完成）  
> **关联文档**:  
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔下沉架构  
> - [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) — 连接治理

---

## 1. 概述

本文档对连接存量降解过程中识别的 **B类文件**（含独立算法的厚连接文件）进行金字塔归属分析，确定每个核心算法应归属的架构层级：

| 层级 | 归属判断标准 | 典型位置 |
|------|-------------|---------|
| **L4_1 模型层** | 纯算法、可复用、无外部依赖、数学核心 | `common/L4_1_models/` |
| **L5 系统层** | 系统集成、业务逻辑、有外部依赖 | `common/L5_0_core/` 或 `common/L5_2_services/` |
| **配置文件** | 参数化、可调优、非代码逻辑 | `configs/` 目录 |

---

## 2. B类文件算法分析

### 2.1 sana/world/opt/optimizer.py

**文件位置**: `common/L4_0_engines/research/sana/world/opt/optimizer.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `FlowMatchingPredictor` | 流匹配预测（替代扩散） | O(T·d²) | NumPy |
| `FlowStateAttention` | LiteLA注意力（O(Nd²)） | O(N·d²) | NumPy |
| `AdaptiveFusionModulator` | 自适应融合权重（adaLN-Single） | O(d) | NumPy |
| `GLUMBConvStateEncoder` | 空间编码器 | O(T·d) | NumPy |
| `FlowConditionEnhancer` | CHI条件增强 | O(d) | NumPy |

**金字塔归属**: **L4_1 模型层**

**迁移建议**:
```
现状: common/L4_0_engines/research/sana/world/opt/
目标: common/L4_1_models/world_model/sana_optimizer/
      ├── flow_matching.py        # FlowMatchingPredictor
      ├── attention.py             # FlowStateAttention
      ├── fusion.py                # AdaptiveFusionModulator
      ├── spatial_encoder.py       # GLUMBConvStateEncoder
      └── condition_enhancer.py    # FlowConditionEnhancer
```

**配置化部分**: `num_flow_steps`, `num_attention_heads`, `state_dim` → `configs/model/sana_optimizer.yaml`

---

### 2.2 seeds/pretrained_inject.py

**文件位置**: `common/L2_0_tools/seeds/pretrained_inject.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `detect_gguf_quant_format` | GGUF量化格式检测 | O(1) | gguf库 |
| `build_qwen_to_tiandao_mapping` | Qwen参数名映射 | O(n_layers) | - |
| `gguf_to_state_dict` | GGUF权重提取+转换 | O(|params|) | torch, gguf |
| `hf_to_state_dict` | HF/safetensors转换 | O(|params|) | torch |
| `inject_pretrained_weights` | 权重注入完整流程 | O(|params|) | torch |

**金字塔归属**: **L5 系统层**（工具层）

**保留位置**: `common/L2_0_tools/seeds/pretrained_inject.py`

**理由**: 这是种子注入工具，属于基础设施工具层，不是模型核心算法。它的作用是桥接外部模型到天道系统。

**配置化部分**: 格式映射规则 → `configs/weight_mappings/qwen3_to_tiandao.yaml`

---

### 2.3 ds4/patterns/integration.py

**文件位置**: `common/L4_1_models/cognitive/ds4/patterns/integration.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `integrate_flow_mapper` | 光流平滑+变化检测 | O(H·W) | NumPy |
| `integrate_triple_evaluator` | 三线评估EMA平滑 | O(1) | NumPy |
| `integrate_convergence_monitor` | 收敛监控+防抖 | O(1) | NumPy |
| `ServiceManager` | 服务生命周期管理 | O(n) | threading |

**金字塔归属**: **分层归属**

| 算法 | 归属层级 | 迁移目标 |
|------|---------|---------|
| `SignalPipelineFactory` | L4_1 模型层 | `L4_1_models/cognitive/signal/pipeline.py` |
| `DeltaChangeDetector` | L4_1 模型层 | `L4_1_models/cognitive/signal/delta.py` |
| `DebounceFilter` | L4_1 模型层 | `L4_1_models/cognitive/signal/debounce.py` |
| `ServiceManager` | L5 系统层 | 保留在 `ds4/patterns/` |
| `integrate_*` 集成函数 | L5 系统层 | 保留（monkey-patch适配） |

**配置化部分**: 
- `threshold`（变化检测阈值）→ `configs/common/signal/delta_threshold.yaml`
- `window`（防抖窗口）→ `configs/signal/debounce.yaml`

---

### 2.4 evolution/self/improvement/integration.py

**文件位置**: `common/L4_0_engines/evolution/self/improvement/integration.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `FourLayerMemory` | 四层记忆系统 | O(1) 查询 | - |
| `PlanExecuteVerify` | 计划-执行-验证循环 | O(steps) | - |
| `AutonomousTrigger` | 自主触发检测 | O(1) | - |
| `wrap_chat_with_memory` | 会话自动记忆包装 | O(1) | asyncio |

**金字塔归属**: **L5 系统层**

**保留位置**: `common/L4_0_engines/evolution/self/improvement/`

**理由**: 这是自完善系统的集成层，涉及会话管理、记忆注入等系统级逻辑，不属于纯模型算法。

**配置化部分**: 意图路由 → 已迁移到 `wiring_integrations.yaml`

---

### 2.5 agents/tools/real_tools.py

**文件位置**: `common/L4_0_engines/agents/tools/real_tools.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `RealFileToolsIntegrator` | 文件读写执行 | O(|file|) | OS |
| `RealCodeToolsIntegrator` | 代码沙箱执行 | O(|code|) | SandboxRunner |
| `RealKnowledgeToolsIntegrator` | 知识检索执行 | O(|kg|) | KG系统 |

**金字塔归属**: **L5 系统层**

**保留位置**: `common/L4_0_engines/agents/tools/real_tools.py`

**理由**: 这是真实工具执行层，直接操作文件系统、代码沙箱、知识图谱，属于系统集成层。

**配置化部分**: 工具注册 → 已迁移到 `wiring_integrations.yaml` 的 `real_tools` 配置

---

### 2.6 world/model/calibration/bridge.py

**文件位置**: `common/L4_0_engines/world/model/calibration/bridge.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `calibrate` | EMMA物理参数校准 | O(T·d) | NumPy |
| `_compute_alignment_matrix` | 最小二乘对齐矩阵 | O(d³) | NumPy |
| `_compute_calibration_consistency` | 校准一致性评分 | O(T) | NumPy |
| `_detect_trajectory_drift` | 轨迹漂移检测 | O(T) | NumPy |
| `verify_digital_twin_consistency` | 数字孪生验证 | O(T·d) | NumPy |

**金字塔归属**: **L4_1 模型层**

**迁移建议**:
```
现状: common/L4_0_engines/world/model/calibration/
目标: common/L4_1_models/world_model/calibration/
      ├── emma_calibration.py      # calibrate核心算法
      ├── alignment_matrix.py      # _compute_alignment_matrix
      ├── consistency.py           # _compute_calibration_consistency
      └── drift_detection.py       # _detect_trajectory_drift
```

**配置化部分**: `threshold`（一致性阈值）→ `configs/common/calibration/thresholds.yaml`

---

### 2.7 infra/detect/bridge.py

**文件位置**: `common/L4_0_engines/infra/detect/bridge.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `VisualSpikeTrain.encode` | 视觉脉冲编码 | O(steps·dim) | NumPy |
| `DetectionBridge.bridge` | 检测框→向量转换 | O(|boxes|) | NumPy |
| `DetectionBridge.bridge_and_encode` | 组合编码 | O(|boxes|·steps) | NumPy |

**金字塔归属**: **L4_1 模型层**

**迁移建议**:
```
现状: common/L4_0_engines/infra/detect/bridge.py
目标: common/L4_1_models/sensory/spike_encoding.py
```

**配置化部分**: `dim`, `steps`, `threshold`, `decay` → `configs/model/sensory/spike_encoding.yaml`

---

### 2.8 safety/security/cognitive/immune/bridge.py

**文件位置**: `common/L4_0_engines/safety/security/cognitive/immune/bridge.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `generate_antiviral_rna` | 抗体RNA生成 | O(|patches|) | PatchManager |
| `_apply_rna_to_dna` | DNA修补应用 | O(|patches|) | - |
| `trigger_full_immune_response` | 完整免疫响应 | O(1) | - |
| `memorize_antibody` | 抗体记忆存储 | O(1) | - |

**金字塔归属**: **L5 系统层**

**保留位置**: `common/L4_0_engines/safety/security/cognitive/immune/bridge.py`

**理由**: 这是认知免疫系统的集成层，涉及PatchManager、OffspringHatchery等系统组件的协调。

**配置化部分**: 免疫响应参数 → `configs/safety/immune.yaml`

---

### 2.9 memetics/integration.py

**文件位置**: `common/L4_0_engines/research/memetics/integration.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `integrate_cognitive_with_meme` | 模因引导认知优化 | O(1) | CognitiveStateOptimizer |

**金字塔归属**: **L5 系统层（混合）**

**保留部分**: monkey-patch逻辑保留在原位置

**配置化部分**: 工具注册 → 已迁移到 `wiring_groups.yaml` 的 `meme` 配置

---

### 2.10 boot_health.py

**文件位置**: `common/L4_0_engines/infra/health/boot_health.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `run_boot_health` | 启动健康检查 | O(|modules|) | 多模块导入 |

**金字塔归属**: **L5 系统层**

**保留位置**: `common/L4_0_engines/infra/health/boot_health.py`

**理由**: 这是系统启动健康检查，涉及配置加载、模块导入验证、硬件扫描等系统级逻辑。

**配置化部分**: 无（纯检查逻辑）

---

### 2.11 claw/integration.py

**文件位置**: `common/L4_0_engines/research/claw/integration.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `upgrade_nl_router_with_agent` | NL路由升级 | O(1) | AgentOrchestrator |
| `upgrade_safety_base` | 安全基座升级 | O(1) | PermissionPipeline |
| `build_agent_system_prompt` | 系统提示构建 | O(1) | PromptBuilder |

**金字塔归属**: **L5 系统层**

**保留位置**: `common/L4_0_engines/research/claw/integration.py`

**理由**: 这是Claw-Code模式的系统集成层，涉及NL路由、权限管线、提示构建等系统级集成。

**配置化部分**: 工具注册 → 已在 `wiring_integrations.yaml` 中

---

### 2.12 integrated/module_collection/bridge.py

**文件位置**: `common/L4_0_engines/research/integrated/module_collection/bridge.py`

**核心算法**:
| 算法名 | 功能 | 数学复杂度 | 依赖 |
|--------|------|-----------|------|
| `validate_output` | 三线验证（事实/物理/认知） | O(1) | OutputValidator |
| `apply_hallucination_gate` | 幻觉门控 | O(dim) | PyTorch |
| `step` | 训练闭环 | O(1) | BrainFluid |

**金字塔归属**: **分层归属**

| 算法 | 归属层级 | 迁移目标 |
|------|---------|---------|
| `validate_output` | L4_1 模型层 | `L4_1_models/cognitive/validation/triple_validator.py` |
| `apply_hallucination_gate` | L4_1 模型层 | `L4_1_models/cognitive/attention/hallucination_gate.py` |
| `step` | L5 系统层 | 保留（训练闭环集成） |

---

## 3. 金字塔下沉迁移计划

### 3.1 高优先级迁移（纯模型算法）

| 序号 | 源文件 | 算法 | 目标位置 | 预估工时 |
|------|--------|------|---------|---------|
| 1 | sana/optimizer.py | FlowMatchingPredictor | L4_1_models/world_model/sana/ | 2h |
| 2 | sana/optimizer.py | FlowStateAttention | L4_1_models/world_model/sana/ | 2h |
| 3 | sana/optimizer.py | AdaptiveFusionModulator | L4_1_models/world_model/sana/ | 1h |
| 4 | calibration/bridge.py | calibrate | L4_1_models/world_model/calibration/ | 2h |
| 5 | detect/bridge.py | VisualSpikeTrain | L4_1_models/sensory/spike_encoding.py | 1h |
| 6 | integrated/bridge.py | validate_output | L4_1_models/cognitive/validation/ | 2h |
| 7 | integrated/bridge.py | apply_hallucination_gate | L4_1_models/cognitive/attention/ | 1h |

### 3.2 配置化迁移（参数提取）

| 序号 | 算法 | 配置文件 | 参数列表 |
|------|------|---------|---------|
| 1 | SanaWorldModelOptimizer | `configs/model/sana_optimizer.yaml` | state_dim, num_flow_steps, num_attention_heads |
| 2 | VisualSpikeTrain | `configs/model/sensory/spike_encoding.yaml` | dim, steps, threshold, decay |
| 3 | DeltaChangeDetector | `configs/common/signal/delta_threshold.yaml` | threshold |
| 4 | DebounceFilter | `configs/signal/debounce.yaml` | window, mode, threshold |
| 5 | calibration | `configs/common/calibration/thresholds.yaml` | rmse_threshold, drift_threshold |

### 3.3 保留在L5系统层

| 文件 | 保留原因 |
|------|---------|
| pretrained_inject.py | 工具层，种子注入桥接 |
| real_tools.py | 工具执行层，文件/代码/知识操作 |
| self.improvement/integration.py | 系统集成层，会话管理 |
| boot_health.py | 系统检查，启动验证 |
| claw/integration.py | 系统集成层，NL路由/权限 |
| immune/bridge.py | 系统安全层，免疫响应协调 |

---

## 4. 配置文件新增建议

### 4.1 configs/model/sana_optimizer.yaml

```yaml
# Sana世界模型优化器配置
sana_optimizer:
  state_dim: 256
  num_flow_steps: 20
  num_attention_heads: 8
  condition_dim: 64
  
  # Flow Matching 配置
  flow_matching:
    integration_method: euler  # euler | rk4
    noise_scale: 0.01
    
  # 注意力配置
  attention:
    type: lite_la  # O(Nd²) 复杂度
    dropout: 0.1
    
  # 融合配置
  fusion:
    physics_weight_range: [0.3, 0.5]
    diffusion_weight_range: [0.2, 0.4]
    memory_weight_range: [0.1, 0.3]
```

### 4.2 configs/sensory/spike_encoding.yaml

```yaml
# 感觉脉冲编码配置
spike_encoding:
  visual:
    dim: 128
    steps: 16
    threshold: 1.0
    decay: 0.85
    
  auditory:
    dim: 64
    steps: 32
    threshold: 0.8
    decay: 0.9
    
  touch:
    dim: 32
    steps: 8
    threshold: 1.2
    decay: 0.8
```

### 4.3 configs/signal/delta_threshold.yaml

```yaml
# 信号变化检测阈值
delta_detection:
  flow_field:
    threshold: 0.005
    window: 1
    
  triple_gap:
    threshold: 0.005
    window: 1
    
  convergence:
    threshold: 0.15
    window: 3
    mode: persistent
```

---

## 5. 验收标准

| 指标 | 当前 | 目标 | 状态 |
|------|:----:|:----:|:----:|
| B类文件分析完成数 | 12 | 12 | ✅ |
| 算法归属判断完成 | 12 | 12 | ✅ |
| 配置文件设计完成 | 3 | 3 | ✅ |
| L4_1迁移计划制定 | 7 | 7 | ✅ |
| L5保留确认 | 6 | 6 | ✅ |

---

## 6. 附录：金字塔架构层级对照

```
┌─────────────────────────────────────────────────────────────┐
│                     L5_1_system / L5_2_services             │ ← 系统集成层（保留）
│  (tiandao_system, boot_health, claw_integration, ...)       │
├─────────────────────────────────────────────────────────────┤
│                     L5_0_core                                │ ← 核心服务层
│  (kg_builder, self_improvement, ...)                        │
├─────────────────────────────────────────────────────────────┤
│                     L4_1_models                              │ ← 模型算法层（迁移目标）
│  (sana_optimizer, calibration, spike_encoding, ...)         │
├─────────────────────────────────────────────────────────────┤
│                     L4_0_engines                             │ ← 引擎层（来源）
│  (world/model, infra/detect, research/sana, ...)            │
├─────────────────────────────────────────────────────────────┤
│                     L3_0_base                                │ ← 基础层
│  (BaseModule, BaseToolIntegrator, ...)                      │
├─────────────────────────────────────────────────────────────┤
│                     L2_0_tools                               │ ← 工具层
│  (pretrained_inject, real_tools, ...)                       │
├─────────────────────────────────────────────────────────────┤
│                     L1_0_definitions                         │ ← 定义层
│  (types, constants, config_registry)                        │
├─────────────────────────────────────────────────────────────┤
│                     L0_0_adapters                            │ ← 适配器层
│  (hardware, sensors)                                        │
└─────────────────────────────────────────────────────────────┘
```

## 7. 迁移执行记录

### 7.1 已完成迁移（2026-07-15）

| 序号 | 算法 | 源文件 | 目标位置 | 状态 |
|------|------|--------|---------|------|
| 1 | FlowMatchingPredictor | L4_0_engines/research/sana/world/opt/world.py | L4_1_models/world_model/sana_optimizer/flow_matching.py | ✅ |
| 2 | FlowStateAttention | L4_0_engines/research/sana/world/opt/world.py | L4_1_models/world_model/sana_optimizer/attention.py | ✅ |
| 3 | AdaptiveFusionModulator | L4_0_engines/research/sana/world/opt/world.py | L4_1_models/world_model/sana_optimizer/fusion.py | ✅ |
| 4 | GLUMBConvStateEncoder | L4_0_engines/research/sana/world/opt/world.py | L4_1_models/world_model/sana_optimizer/spatial_encoder.py | ✅ |
| 5 | FlowConditionEnhancer | L4_0_engines/research/sana/world/opt/world.py | L4_1_models/world_model/sana_optimizer/condition_enhancer.py | ✅ |
| 6 | VisualSpikeTrain | L4_0_engines/infra/detect/bridge.py | L4_1_models/sensory/spike_encoding.py | ✅ |
| 7 | AuditorySpikeTrain | L4_0_engines/infra/detect/bridge.py | L4_1_models/sensory/spike_encoding.py | ✅ |
| 8 | TouchSpikeTrain | L4_0_engines/infra/detect/bridge.py | L4_1_models/sensory/spike_encoding.py | ✅ |
| 9 | DetectionBridge | L4_0_engines/infra/detect/bridge.py | L4_1_models/sensory/spike_encoding.py | ✅ |
| 10 | CalibrationAlgorithm | L4_0_engines/world/model/calibration/bridge.py | L4_1_models/world_model/calibration.py | ✅ |
| 11 | compute_alignment_matrix | L4_0_engines/world/model/calibration/bridge.py | L4_1_models/world_model/calibration.py | ✅ |
| 12 | compute_calibration_consistency | L4_0_engines/world/model/calibration/bridge.py | L4_1_models/world_model/calibration.py | ✅ |
| 13 | detect_trajectory_drift | L4_0_engines/world/model/calibration/bridge.py | L4_1_models/world_model/calibration.py | ✅ |
| 14 | validate_output | L4_0_engines/research/integrated/module_collection/bridge.py | L4_1_models/cognitive/validation.py | ✅ |
| 15 | HallucinationGate | L4_0_engines/research/integrated/module_collection/bridge.py | L4_1_models/cognitive/validation.py | ✅ |

**迁移统计**:
- 总迁移算法: **15个** (涵盖3个迁移任务)
- 新建模块: 4个 (sana_optimizer, spike_encoding, calibration, validation)
- 新建配置文件: 3个 (sana_optimizer.yaml, spike_encoding.yaml, delta_threshold.yaml)
- 验证状态: ✅ ALL CHECKS PASSED

### 7.2 L4_1模型层新结构

```
common/L4_1_models/
├── world_model/
│   ├── sana_optimizer/           [新建]
│   │   ├── __init__.py
│   │   ├── flow_matching.py       # FlowMatchingPredictor
│   │   ├── attention.py           # FlowStateAttention (LiteLA)
│   │   ├── fusion.py              # AdaptiveFusionModulator (adaLN-Single)
│   │   ├── spatial_encoder.py     # GLUMBConvStateEncoder
│   │   └── condition_enhancer.py  # FlowConditionEnhancer (CHI)
│   └── calibration.py             [新建] # CalibrationAlgorithm等
├── sensory/
│   └── spike_encoding.py          [新建] # 4种脉冲编码器
└── cognitive/
    └── validation.py              [新建] # validate_output + HallucinationGate
```

