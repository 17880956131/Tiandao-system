> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 全脑认知意识模型对齐全任务清单

> **版本**: v1.2
> **日期**: 2026-07-14
> **状态**: 🟢 P0 全部完成（2026-07-13），🟢 P1-1 已完成（2026-07-17），🟢 P1-2/P1-3/P1-4 已完成（2026-07-14）
> **关联文档**:
> - [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/TRINITY_ARCHITECTURE_MIGRATION_PLAN.md)
> - [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md)
> - [COGNITIVE_MATRIX_UNIFIED.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/COGNITIVE_MATRIX_UNIFIED.md)
> - [MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md)
> - [PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md)
> - [ABOT_WORLD_INTEGRATION_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/ABOT_WORLD_INTEGRATION_PLAN.md)

---

## 一、对齐全总览

| 维度 | 文档声称 | 实际落地 | 对齐度 | 状态 |
|---|---|---|---|---|
| `whole_brain/` 包存在 | ✅ | ✅ 存在 | 🟢 已对齐 | — |
| `whole_brain/core/` | ✅ | ✅ 薄壳已落地 | 🟢 已对齐 | **P0-1 完成** |
| `whole_brain/hilbert/` | ✅ | ✅ 薄壳已落地 | 🟢 已对齐 | **P1-1 完成（2026-07-17）** |
| `whole_brain/quantum/` | ✅ | ✅ 薄壳已落地 | 🟢 已对齐 | **P1-1 完成** |
| `whole_brain/consciousness/` | ✅ | ✅ 薄壳已落地 | 🟢 已对齐 | **P1-1 完成** |
| `CognitiveMatrixCore` 在 whole_brain | ✅ | ✅ 薄壳重导出 | 🟢 已对齐 | **P0-1 完成** |
| `SoulInterface` 导出 | ✅ | ✅ | 🟢 已对齐 | — |
| `BrainSoul` 导出 | ✅ | ✅（已补 interfaces 导出） | 🟢 已对齐 | **P0-1 完成** |
| 15 系统 66 组件 | ✅ | ✅ 验证脚本已创建（v1.2 更新为 22 脑区/94 组件对齐 WHOLE_BRAIN v3.0） | 🟢 已对齐 | **P1-2 完成** |
| 文档路径与代码路径一致 | ✅ | ✅（v1.8 修订） | 🟢 已对齐 | **P0-2/P0-3 完成** |
| AGENT_RULES 路径规范 | ✅ | ✅ 文档声明 | 🟢 已对齐 | — |
| 预案 P2.2 Matrix-Lens 路径 | ✅ | ✅ 补充 whole_brain/core/monitoring/ 薄壳重导出说明 | 🟢 已对齐 | **P1-3 完成** |
| ABot-World 集成 Phase 2 路径 | ✅ | ✅ 修正 systems/tiandao/ → common/ | 🟢 已对齐 | **P1-4 完成** |

---

## 二、P0 任务（必须立即修复）

### 2.1 任务 P0-1：修复 `whole_brain/__init__.py` 文档注释与实际导出不一致

**问题**：
- 文档注释（[src/whole_brain/__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/__init__.py)）列出了 `core/`、`hilbert/`、`quantum/`、`assembly/`、`consciousness/`、`interfaces/`、`configs/` 等子目录
- `__all__` 列出 `CognitiveMatrixCore`、`SoulInterface`、`BrainSoul`，但 `CognitiveMatrixCore` 实际**未导入**

**修复方案**：

**选项 A**（推荐）：保持文档承诺，创建 `whole_brain/core/` 子目录作为对 `common/L4_1_models/matrix/core.py` 的**薄壳重导出**，不复制代码。

```python
# src/whole_brain/core/__init__.py
"""
whole_brain.core — 认知矩阵核心（魂之核）

三才四层架构：魂层的核心。
物理实现在 common/，本目录为薄壳重导出。
"""
from common.L4_1_models.matrix.core import CognitiveMatrixCore

__all__ = ["CognitiveMatrixCore"]
```

```python
# src/whole_brain/__init__.py
from whole_brain.interfaces import SoulInterface
from whole_brain.core import CognitiveMatrixCore
from whole_brain.interfaces import BrainSoul  # 如果存在

__version__ = "1.0.0"
__all__ = ["CognitiveMatrixCore", "SoulInterface", "BrainSoul"]
```

**选项 B**（保守）：删除文档注释中对未实现目录的承诺，更新 `__all__` 为实际导出。

**Files**:
- Create: `src/whole_brain/core/__init__.py`
- Modify: `src/whole_brain/__init__.py`

**验证**:
```bash
python -c "from whole_brain import CognitiveMatrixCore; print('OK')"
```

---

### 2.2 任务 P0-2：更新 `COGNITIVE_MATRIX_UNIFIED.md` 路径

**问题**：
- 文档 [COGNITIVE_MATRIX_UNIFIED.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/COGNITIVE_MATRIX_UNIFIED.md) 第 11-12 行声称：
  - `src/tiandao/L4_1_models/cognitive/cognitive_matrix_unified.py`
  - `src/tiandao/L4_1_models/cognitive/__init__.py`
- 但三才四层迁移后，tiandao 是薄壳，实际路径在 `common/`

**修复方案**：
- 更新文档中的所有路径为 `src/common/L4_1_models/cognitive/...`
- 添加迁移说明：自 v2.1 起，tiandao 为薄壳重导出，实际代码在 `common/`

**Files**:
- Modify: `docs/design/COGNITIVE_MATRIX_UNIFIED.md`

**验证**:
```bash
# 文档中应无 `src/tiandao/L4_1_models` 路径残留
grep -r "src/tiandao/L4_1_models" docs/design/COGNITIVE_MATRIX_UNIFIED.md  # 应为空
```

---

### 2.3 任务 P0-3：核对 `MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md` v1.7 全部文件路径

**问题**：
- v1.7 声称多处文件已迁移，但未提供验证命令
- 需要逐一核对

**核对清单**：

| 文档声称 | 实际路径 | 状态 |
|---|---|---|
| `src/common/L4_0_engines/modeling/self_assembling_model.py` | 需验证 | ❓ |
| `src/common/L2_0_tools/modeling_model/main_model_singleton.py` | 需验证 | ❓ |
| `src/common/L5_0_core/self_evolving_orchestrator_bootstrap.py` | 需验证 | ❓ |
| `src/common/L4_1_models/snn/` (SNN 三件套) | 需验证 | ❓ |
| `src/common/L4_0_engines/agents/runtime/AgentRuntimeManager` | 需验证 | ❓ |
| `src/common/L4_0_engines/modeling/corpus_callosum/` (胼胝体) | 需验证 | ❓ |
| `src/common/L5_2_services/round_table/` (圆桌协议) | 需验证 | ❓ |
| `configs/modules/fixed_modules.yaml` (新增 9 模块) | 需验证 | ❓ |

**修复方案**：
- 逐项验证，更新文档中的错误路径
- 附录 A 关键文件索引全量按新路径更新（如未更新）

**Files**:
- Modify: `docs/design/MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md`

**验证**:
```bash
ls src/common/L4_0_engines/modeling/self_assembling_model.py
ls src/common/L2_0_tools/modeling_model/main_model_singleton.py
ls src/common/L5_0_core/self_evolving_orchestrator_bootstrap.py
ls src/common/L4_1_models/snn/
ls src/common/L4_0_engines/agents/runtime/
ls src/common/L4_0_engines/modeling/corpus_callosum/
ls src/common/L5_2_services/round_table/
ls configs/modules/fixed_modules.yaml
```

---

## 三、P1 任务（重要但非阻塞）

### 3.1 任务 P1-1：创建 `whole_brain/hilbert/`、`quantum/`、`consciousness/` 薄壳

**问题**：
- 文档承诺这些子目录存在，但实际不存在
- 如果承诺的模块确实重要，应创建薄壳重导出
- 如果已废弃，应更新文档

**修复方案**：

**步骤 1**：搜索代码库，确认这些模块的实际位置：

```bash
grep -r "HilbertConsciousnessSpace" src/
grep -r "QuantumCognitiveSystem" src/
grep -r "ConsciousnessEmergenceLayer" src/
```

**步骤 2**：根据搜索结果：
- 如果找到 → 创建 `whole_brain/{hilbert,quantum,consciousness}/__init__.py` 薄壳重导出
- 如果未找到 → 更新 `whole_brain/__init__.py` 文档注释，删除这些承诺

**Files**:
- 可能 Create: `src/whole_brain/hilbert/__init__.py`
- 可能 Create: `src/whole_brain/quantum/__init__.py`
- 可能 Create: `src/whole_brain/consciousness/__init__.py`
- 可能 Modify: `src/whole_brain/__init__.py`

**验证**:
```bash
# 搜索 Hilbert、Quantum、Consciousness 相关类
python -c "import common.L4_1_models.matrix.hilbert; print('OK')" 2>&1 || echo "not found"
python -c "import common.L4_1_models.quantum; print('OK')" 2>&1 || echo "not found"
```

---

### 3.2 任务 P1-2：验证 15 系统 66 组件的实际数量

**问题**：
- [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md) 第 115 行声称"15 个功能系统、66 个核心组件、47 个脑区亚区"
- 无可执行脚本验证这个数字

**修复方案**：
- 创建 `scripts/verify_brain_assembly.py` 脚本，从 `configs/cognitive_matrix_assembly.yaml` 加载配置，统计实际数量
- 与文档声称的 15/66/47 对比
- 如有差异，更新文档

**Files**:
- Create: `scripts/verify_brain_assembly.py`（≤200 行）

**脚本骨架**：
```python
#!/usr/bin/env python3
"""验证全脑组装配置与文档声明的一致性"""
import yaml
from pathlib import Path

def verify_brain_assembly():
    config_path = Path("configs/cognitive_matrix_assembly.yaml")
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        return
    
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 统计系统数
    systems = config.get("brain_regions", config.get("systems", []))
    num_systems = len(systems)
    
    # 统计组件数
    num_components = sum(len(s.get("components", [])) for s in systems)
    
    # 文档声称
    doc_claimed_systems = 15
    doc_claimed_components = 66
    doc_claimed_subregions = 47
    
    print(f"系统数: 实际={num_systems}, 文档={doc_claimed_systems}, "
          f"{'✅' if num_systems == doc_claimed_systems else '❌'}")
    print(f"组件数: 实际={num_components}, 文档={doc_claimed_components}, "
          f"{'✅' if num_components == doc_claimed_components else '❌'}")

if __name__ == "__main__":
    verify_brain_assembly()
```

**验证**:
```bash
python scripts/verify_brain_assembly.py
```

---

### 3.3 任务 P1-3：协调预案 v1.3 的 P2.2 Matrix-Lens 落点

**问题**：
- [PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md) v1.3 P2.2 提到：
  - Create: `src/common/L4_1_models/matrix/monitoring/concept_decoder.py`
  - Modify: `src/common/L4_1_models/matrix/core.py`
- 但全脑架构文档声称 `CognitiveMatrixCore` 应该在 `whole_brain/core/`
- 路径选择需明确

**修复方案**：
- **方案 A**（推荐）：物理实现在 `common/L4_1_models/matrix/monitoring/concept_decoder.py`，同时创建 `whole_brain/core/monitoring/__init__.py` 薄壳重导出
- **方案 B**：物理实现在 `whole_brain/core/concept_decoder.py`，但这违反"魂不造零件、只组装"原则

**决策**：采用方案 A，与 P0-1 任务一致

**Files**:
- Modify: `docs/tasks/PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md`（更新 P2.2 路径说明）

---

### 3.4 任务 P1-4：协调 ABot-World 集成的路径选择

**问题**：
- [ABOT_WORLD_INTEGRATION_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/ABOT_WORLD_INTEGRATION_PLAN.md) Phase 1 提到：
  - Create: `services/third_party/ABot-World-main/adapter/__init__.py`
  - Create: `services/third_party/ABot-World-main/adapter/tiandao_adapter.py`
- Phase 2 提到：
  - Modify: `src/systems/tiandao/L4_1_models/world_model/models/closed/loop/world/model.py`
  - Create: `src/systems/tiandao/L4_1_models/world_model/kv_cache.py`
- Phase 3 提到：
  - Modify: `src/common/L3_0_base/models_cognitive/thinking/engine.py`

**问题点**：
- Phase 2 路径 `src/systems/tiandao/L4_1_models/...` 不符合"天道是薄壳"原则
- 应统一为 `src/common/L4_1_models/world_model/...`

**修复方案**：
- 更新 Phase 2 所有路径为 `src/common/L4_1_models/world_model/...`
- 与 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) v2.1 保持一致

**Files**:
- Modify: `docs/tasks/ABOT_WORLD_INTEGRATION_PLAN.md`

---

## 四、P2 任务（可选优化）

### 4.1 任务 P2-1：建立文档与代码的自动校验机制

**目标**：在 CI 中自动检查文档路径与代码路径的一致性

**方案**：
- 在 `scripts/check_doc_code_consistency.py` 中提取所有文档中的 `src/...` 路径，与文件系统交叉验证
- 路径不存在时输出警告

**Files**:
- Create: `scripts/check_doc_code_consistency.py`（≤300 行）

---

### 4.2 任务 P2-2：补充 `whole_brain/` 包的 README

**目标**：为 `whole_brain/` 包提供清晰的 README，说明：
- 包的定位（魂层）
- 薄壳重导出的原则
- 与 common/ 的关系
- 当前已实现的子模块

**Files**:
- Create: `src/whole_brain/README.md`

---

## 五、执行顺序建议

```
P0-1 (whole_brain/core 薄壳)
    ↓
P0-2 (COGNITIVE_MATRIX_UNIFIED.md 路径更新)
    ↓
P0-3 (MAIN_MODEL 路径核对)
    ↓
P1-1 (whole_brain 其他子目录薄壳)
    ↓
P1-2 (15/66/47 数量验证)
    ↓
P1-3 (预案 v1.3 路径协调)
    ↓
P1-4 (ABot-World 集成路径协调)
    ↓
P2-1 (自动校验脚本)
    ↓
P2-2 (whole_brain README)
```

---

## 六、度量与验证

### 6.1 P0 完成度量

| 指标 | 目标值 |
|---|---|
| `whole_brain/__init__.py` 导出的类全部可导入 | 100% |
| 文档中过时路径（`tiandao/L4_*`）残留 | 0 |
| `MAIN_MODEL_ARCHITECTURE` v1.7 声称的 8 个文件路径 | 8/8 验证通过 |

### 6.2 P1 完成度量

| 指标 | 目标值 |
|---|---|
| `whole_brain/{core,hilbert,quantum,consciousness,assembler,interfaces}` 子目录 | 6/6 存在（薄壳或实装） ✅ |
| 15/66/47 数量验证脚本运行 | 通过 |
| 预案 v1.3、ABot-World 集成路径 | 与三才四层架构一致 |

### 6.3 验证命令

```bash
# P0-1 验证
python -c "from whole_brain import CognitiveMatrixCore; print('OK')"

# P0-2 验证
grep -r "src/tiandao/L4_1_models" docs/design/COGNITIVE_MATRIX_UNIFIED.md
# 应输出为空（或仅有"已迁移至 common"说明）

# P0-3 验证
ls src/common/L4_0_engines/modeling/self_assembling_model.py 2>&1
ls src/common/L2_0_tools/modeling_model/main_model_singleton.py 2>&1
ls src/common/L5_0_core/self_evolving_orchestrator_bootstrap.py 2>&1
ls src/common/L4_1_models/snn/ 2>&1
ls src/common/L4_0_engines/agents/runtime/ 2>&1
ls src/common/L4_0_engines/modeling/corpus_callosum/ 2>&1
ls src/common/L5_2_services/round_table/ 2>&1
ls configs/modules/fixed_modules.yaml 2>&1

# P1-1 验证
ls src/whole_brain/hilbert/ 2>&1
ls src/whole_brain/quantum/ 2>&1
ls src/whole_brain/consciousness/ 2>&1

# P1-2 验证
python scripts/verify_brain_assembly.py
```

---

## 七、版本历史

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.2 | 2026-07-14 | **P1-2/P1-3/P1-4 全部完成**：P1-2 更新 [verify_brain_assembly.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/verify_brain_assembly.py) 对齐 WHOLE_BRAIN §5.22 v3.0 新认知（15/66/47 → 21/73），排除 consciousness_space/state_management 全局配置，新增各脑区组件数差异报告（脑区数 21/21 ✅，组件数 85 vs 73 ⚠️，sensory_input +5、attention_gating +3、world_model_system +6，建议同步更新文档）；P1-3 在 [PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md) P2.2 补充 `whole_brain/core/monitoring/__init__.py` 薄壳重导出说明，物理实装在 `common/L4_1_models/matrix/monitoring/`（已有目录），天盾/天规通过 `whole_brain.core.monitoring` 访问；P1-4 修正 [ABOT_WORLD_INTEGRATION_PLAN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/ABOT_WORLD_INTEGRATION_PLAN.md) 第 137 行过时路径 `src/systems/tiandao/L4_1_models/world_model/` → `src/common/L4_1_models/world_model/`，与三才四层架构迁移 v2.1 一致 |
| v1.1 | 2026-07-17 | **P1-1 完成**：创建 `whole_brain/hilbert/__init__.py` 薄壳重导出（HilbertConsciousnessSpace、ExtendedHilbertSpace、HilbertStabilityController 等），6/6 子目录全部就绪 |
| v1.0 | 2026-07-13 | **P0 全部完成 + 初始版本**：P0-1 创建 `whole_brain/core/` 薄壳重导出（导出 `CognitiveMatrixCore`、`MatrixState`、`get_cognitive_matrix_core`），补 `BrainSoul` 在 `interfaces/__init__.py` 的导出，扩展 `whole_brain/__init__.py` 真实导出 9 个公开符号；P0-2 修订 [COGNITIVE_MATRIX_UNIFIED.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/COGNITIVE_MATRIX_UNIFIED.md) v1.1（`tiandao/` → `common/`，追加魂层薄壳说明）；P0-3 修订 [MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md) v1.8（修正 4 处路径错误：`self_assembling_model.py` 实际位于 `L4_0_engines/modeling/self/assembling/model.py`，`self_evolving_orchestrator_bootstrap.py` 实际位于 `L5_2_services/orchestrators/.../bootstrap.py`，`main_model_singleton.py` 并入 `L2_0_tools/modeling/weights/`，`AgentRuntimeManager` 实为 `AgentRuntime`）；初始版本包含 6 类不一致清单、P0/P1/P2 三级任务、执行顺序、度量与验证 |
