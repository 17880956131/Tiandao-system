# whole_brain — 魂层（全脑认知意识模型聚合层）

> 三才四层架构第七层 | 薄壳重导出，不造零件

## 定位

`whole_brain/` 是天道系统七层金字塔的**魂层**（第七层），位于 L6 业务层之上。

**核心原则**：**魂不造零件，只组装。** 所有组件的物理实现在 `src/common/` 各层，
本目录仅做薄壳重导出和聚合编排。

## 目录结构

```
whole_brain/
├── __init__.py          # 魂层总入口（9个公开符号）
├── core/                # 认知矩阵核心（中脑+丘脑）
├── hilbert/             # 希尔伯特意识空间
├── quantum/             # 量子认知计算支撑
├── consciousness/       # 意识涌现聚合
├── assembler/           # 动态脑区装配器
├── interfaces/          # 对外接口（SoulInterface, BrainSoul）
└── README.md            # 本文件
```

## 子模块说明

| 子模块 | 核心类 | 物理实现 |
|--------|--------|----------|
| `core/` | CognitiveMatrixCore, MatrixState | `common/L4_1_models/matrix/core.py` |
| `hilbert/` | HilbertConsciousnessSpace | `common/L4_1_models/hilbert/` |
| `quantum/` | QuantumCognitiveSystem | `common/L4_1_models/quantum/` |
| `consciousness/` | ConsciousnessGate, MetaCognitionLayer | `common/L4_0_engines/cognitive/consciousness/` |
| `assembler/` | DynamicBrainAssembler | `common/L4_0_engines/cognitive/assembly/` |
| `interfaces/` | SoulInterface, BrainSoul | `common/L5_2_services/whole_brain/interfaces/` |

## 与 common/ 的关系

```
src/common/  ← 物理实现（所有代码的源头）
    ↓ 薄壳重导出（from common.xxx import ...）
src/whole_brain/  ← 魂层（聚合编排，零新代码）
    ↓ 调用方
L6 业务层（C4系统等）
```

**import 规则**：
- 业务层（L5/L6）应尽量通过 `whole_brain` 访问模型，而非直接 `import common.L4_...`
- 训练/推理内部流程可直接使用 `common/` 路径（性能关键路径）

## 当前规模

- 脑区数: 23（含组件的有18个）
- 组件总数: 84
- 公开符号: 40+（通过 `__init__.py` 重导出）
- 6/6 子目录全部就绪

## 相关文档

- [认知矩阵统一设计](../docs/design/COGNITIVE_MATRIX_UNIFIED.md)
- [全脑认知意识架构](../docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)
- [全脑对齐全任务清单](../docs/tasks/WHOLE_BRAIN_ALIGNMENT_TASKS.md)
- [认知矩阵脑区组装配置](../configs/model/cognitive/cognitive_matrix_assembly.yaml)

---

*最后更新: 2026-07-17*
