# 连接存量降解与架构治理专项方案

> **版本**: v1.0  
> **创建日期**: 2026-07-08  
> **适用范围**: ④⑤连接存量降解、⑦概念变体治理、⑧金字塔沉积架构  
> **状态**: 🟡 执行中

---

## 一、概述

本专项方案针对天道系统重构主线中的三项核心治理任务：

| 序号 | 任务 | 核心问题 | 目标 |
|------|------|---------|------|
| ④⑤ | 连接存量降解 | 硬编码接线文件重复、废壳堆积 | 零硬编码接线、废壳清零 |
| ⑦ | 概念变体治理 | 同概念多实现、概念膨胀 | 基类共享、变体沉积 |
| ⑧ | 金字塔沉积架构 | 双名违规、重复目录、概念重叠 | 目录命名合规、层级沉积 |

三项任务的共同特征：
- **根因相似**：历史遗留碎片、概念定位模糊、命名随意
- **治理策略相似**：识别→分类→清理→验证→回归
- **交叉影响**：④⑤清理废壳释放⑦审计空间，⑧整改命名减少④⑤接线负担

---

## 二、④⑤ 连接存量降解

### 2.1 问题定义

**④ 连接存量调研**：
- 硬编码接线文件（连一次建一个）导致重复接线情况
- 废壳（deprecated re-export shells）堆积在 L2/L3/L4 各层
- 接线文件按功能组（横向7组）和模块组（纵向5组）在配置中划分

**⑤ 即时清理**：
- 删除真正无引用的废壳
- 重建有引用的废壳为重导出壳
- 将接线逻辑移入配置驱动（wiring_groups.yaml）

### 2.2 分类标准（classify_wiring_ab.py）

```python
# A类：连接型（需要接线）
特征：
- 明确依赖其他模块
- 有输入输出接口
- 在 wiring_groups.yaml 中声明

# B类：自包含型（无需接线）
特征：
- 无外部依赖或依赖已下沉到 L1/L2
- 单独运行即可
- 在 wiring_groups.yaml 中标记为 self-contained
```

### 2.3 当前状态基线（2026-07-07）

| 分类 | 数量 | 状态 |
|------|------|------|
| A类连接型 | 48 个 | 🟢 已在 wiring_groups.yaml 注册 |
| B类自包含型 | 26 个 | 🟢 已标记 self-contained |
| 废壳（deprecated） | 22 个 | 🟡 已清理（3个删除，19个重建重导出） |
| 死壳（零引用） | 3 个 | ✅ 已删除 |

### 2.4 执行路线

**Phase 1: 废壳审计**（已完成）
```bash
python scripts/classify_wiring_ab.py  # A/B分类
python scripts/check_orphan_classes.py --layer 4  # 孤壳扫描
grep -r "deprecated" src/common/L*/  # DEPRECATED标记扫描
```

**Phase 2: 废壳清理**（已完成）
- 删除死壳：`bridge.py`, `coordinator.py`, `tts/adapter.py`
- 重建引用壳：`physical/e2e/meditation` → 重导出指向 L4 新路径

**Phase 3: 配置驱动迁移**（待执行）
- 将剩余硬编码接线文件（预估15个）迁移到 wiring_groups.yaml
- 删除 `_bridge.py` / `_adapter.py` 命名模式
- 验证所有模块通过配置加载

### 2.5 验证机制

```bash
# 验证废壳清零
python scripts/check_orphan_classes.py --strict

# 验证接线配置加载
python -c "from common.L5_0_core.wiring_groups import load_wiring; load_wiring()"

# 验证无硬编码接线文件
grep -r "_bridge\.py" src/common/L*/ --files-with-matches
grep -r "_adapter\.py" src/common/L*/ --files-with-matches
```

### 2.6 预期成果

- 废壳数：22 → 0
- 硬编码接线文件数：预估 15 → 0
- wiring_groups.yaml 声明覆盖率：100%
- verify_integration.py：ALL PASSED

---

## 三、⑦ 概念变体治理

### 3.1 问题定义

**核心问题**：同一概念下存在多个独立实现，导致概念膨胀。

典型案例：
- 5个世界模型（JEPAWorldModel, PhysicsWorldModel, ...）
- 7个元认知（MetaCognitiveEngine, MetaController, ...）
- 13个认知矩阵（CognitiveMatrix, FeatureMatrix, WaveMatrix, ...）

**违规模式**：
- 围绕同一概念反复创建独立文件
- 不继承现有基类，从零开始写
- 用 `_v2` / `_new` / `_simplified` 后缀创建版本碎片
- 换个名字就当新模块（逃避查重）

### 3.2 治理策略（规则J）

**基类提炼流程**：
```
Step 1: 识别同概念族（如 world_model_*.py 有 5 个）
         ↓
Step 2: 提取共同逻辑到基类（如 BaseWorldModel → common.L3_0_base）
         ↓
Step 3: 各实现继承基类，只保留差异化方法
         ↓
Step 4: 用配置/别名/衍射区分不同方向（不新建独立文件）
         ↓
Step 5: 标记旧版本为废弃，规划删除时间表
```

**四道查重关卡**（新增模块前必须全部通过）：

| 关卡 | 工具 | 检查内容 | 不通过怎么办 |
|------|------|---------|------------|
| 第1关 | `check_function_mapping.py -q "关键词"` | 功能映射表 + 别名系统 | 扩展现有实现 |
| 第2关 | `detect_similar_concepts.py --threshold 0.5` | 相似概念检测 | 评估是否为同概念不同方向 |
| 第3关 | `check_orphan_classes.py --layer 4` | 检查是否已有可继承基类 | 继承基类，只写差异化逻辑 |
| 第4关 | `check_duplicate_signatures.py` | 签名级重复实现检测 | 配置驱动，不硬编码 |

### 3.3 当前状态基线（2026-07-07）

| 概念族 | 原变体数 | 基类提炼 | 变体沉积 | 状态 |
|--------|---------|---------|---------|------|
| 世界模型 | 5 | ✅ BaseWorldModel (L3) | ✅ variants/ | 🟢 完成 |
| 元认知 | 7 | ✅ BaseMetaCognitive (L3) | 🟡 待沉积 | 部分完成 |
| 认知矩阵 | 13 | ✅ BaseCognitiveMatrix (L3) | 🟡 待沉积 | 部分完成 |
| 视觉编码器 | 4 | ✅ BaseVisualEncoder (L3) | ✅ variants/ | 🟢 完成 |
| 分支预测器 | 3 | ✅ BaseBranchPredictor (L3) | ✅ variants/ | 🟢 完成 |

### 3.4 执行路线

**Phase 1: 概念族识别**（已完成）
```bash
python scripts/detect_similar_concepts.py --threshold 0.5
# 输出：world_model_*, meta_cognitive_*, cognitive_matrix_*, ...
```

**Phase 2: 基类提炼**（部分完成）
- 已提炼：世界模型、视觉编码器、分支预测器
- 待提炼：元认知、认知矩阵剩余变体

**Phase 3: 变体沉积**（待执行）
```
# 当前平铺式（错误）：
cognitive/
├── cognitive_matrix_base.py
├── cognitive_matrix_feature.py
├── cognitive_matrix_wave.py
└── cognitive_matrix_spatio_temporal.py

# 目标沉积式（正确）：
cognitive/matrix/
├── base.py
└── variants/
    ├── feature_extraction.py
    ├── wave_processing.py
    └── spatio_temporal.py
```

**Phase 4: 版本碎片清理**（待执行）
- 扫描 `_v2.py`, `_new.py`, `_simplified.py` 后缀
- 评估是否可合并或废弃
- 更新别名系统指向唯一权威实现

### 3.5 验证机制

```bash
# 验证基类提炼完成
python scripts/check_orphan_classes.py --layer 4 --base-check

# 验证变体沉积结构
python scripts/check_directory_structure.py --pyramid

# 验证概念膨胀停止
python scripts/detect_similar_concepts.py --threshold 0.5 --compare-baseline
```

### 3.6 预期成果

- 概念族变体数：平均 5+ → 平均 2-3（基类+配置）
- 版本碎片：预估 20+ → 0
- 基类覆盖率：100%（所有模块继承 L3 基类）
- verify_integration.py：ALL PASSED

---

## 四、⑧ 金字塔沉积架构命名合规

### 4.1 问题定义

**核心问题**：目录命名违反金字塔沉积规范，导致层级冗余、概念混乱。

三类违规模式：

| 类型 | 模式 | 示例 | 根因 |
|------|------|------|------|
| R1 双层重复 | `a/a/` | `embodied/embodied/`, `world/world/` | 拆分时忘记父目录已是同名概念 |
| R2 父子概念重叠 | `a/a_b/` | `world/world_model/`, `cognitive/cognitive_matrix/` | 子目录名包含父目录概念词 |
| R3 多词压扁 | `a_b_c/` (≥3词) | `unified_world_model_pkg/`, `jepa_world_model/` | 下划线被当目录分隔符用 |

**文件命名违规**：
- 双名称文件（`runtime_adapter.py`）：目录已表达归属，文件名冗余
- 重复目录前缀（`hardware_registry.py` 在 `hardware/` 下）：去掉目录前缀

### 4.2 治理策略（规则L）

**判定决策树**：
```
判断目录是否违反层级冗余规则？
┌─ 步骤1：父子同名？(a/a/) → ❌ 违反 R1，合并为 a/
├─ 步骤2：子目录名含父目录概念词？(world/world_model) → ❌ 违反 R2，子去掉父前缀
├─ 步骤3：目录名按 _ 分割 ≥3 词？(unified_world_model_pkg) → ❌ 违反 R3，拆目录
└─ 例外：L{x}_{y}_{name} 层级目录 / __pycache__ / 白名单登记的约定术语 → ✅ 允许
```

**文件命名原则**：
- **路径就是身份**：目录已表达归属时，文件名只需表达职责
- **去冗余前缀**：`hardware_registry.py` → `registry.py`（在 `hardware/` 下）
- **拆双名文件**：`runtime_adapter.py` → `adapter.py`（在 `runtime/` 下）

### 4.3 当前状态基线（2026-07-08）

| 类型 | 数量 | 状态 | 已整改示例 |
|------|------|------|-----------|
| R1 双层重复 | 30 处 | 🟡 待整治 | - |
| R2 父子概念重叠 | 14 处 | 🟡 评估中 | `memory/memory/memory_preloader.py` → `memory/preloader.py` |
| R3 多词压扁 | 5 处 | 🟡 待整治 | - |
| 双名文件 | 7 处 | ✅ 已整改 | `runtime_adapter.py` → `adapter.py`, `claw_tool_system_core.py` → `core.py` |

### 4.4 执行路线

**Phase 1: 目录扫描**（已完成）
```bash
python scripts/check_directory_redundancy.py  # 全量扫描 R1+R2+R3
python scripts/check_directory_redundancy.py --type R1  # 仅双层重复
python scripts/check_directory_redundancy.py --type R2  # 仅父子概念重叠
python scripts/check_directory_redundancy.py --type R3  # 仅多词压扁
```

**Phase 2: 双名文件整改**（已完成）
- `runtime/runtime_adapter.py` → `runtime/adapter.py`
- `runtime/runtime_core.py` → `runtime/core.py`
- `runtime/runtime_hooks.py` → `runtime/hooks.py`
- `claw_tool/claw_tool_system_types.py` → `claw_tool/types.py`
- `claw_tool/claw_tool_system_core.py` → `claw_tool/core.py`
- `memory/memory/memory_preloader.py` → `memory/preloader.py`
- `security/security_types.py` → 删除（DEPRECATED薄壳）

**Phase 3: 目录层级整改**（待执行）
- R1 双层重复：合并为单层
- R2 父子概念重叠：子去掉父前缀
- R3 多词压扁：拆成目录路径

**Phase 4: 引用重定向**（待执行）
- 更新所有导入路径（12处已整改，预估剩余30+处）
- 更新 wiring_groups.yaml 路径映射
- 更新 shell_resolution.yaml 衍射路径

### 4.5 验证机制

```bash
# 验证目录层级合规
python scripts/check_directory_redundancy.py --strict

# 验证双名文件清零
grep -r "_adapter\.py" src/common/L*/ --files-with-matches | wc -l
grep -r "_system_types\.py" src/common/L*/ --files-with-matches | wc -l

# 验证导入路径正确
python scripts/verify_integration.py
```

### 4.6 预期成果

- R1 双层重复：30 → 0
- R2 父子概念重叠：14 → 0（或白名单登记）
- R3 多词压扁：5 → 0
- 双名文件：7 → 0
- verify_integration.py：ALL PASSED

---

## 五、交叉依赖与协同执行

### 5.1 任务依赖图

```
④⑤连接存量降解 ──┐
                 ├──→ ⑦概念变体治理 ──┐
⑧金字塔沉积架构 ─┘                    ├──→ 最终验证
                                      │
                                      ↓
                               ⑨内核填充（训练loss治理）
```

**依赖关系说明**：
- ④⑤清理废壳 → 减少⑦审计空间（废壳可能是概念变体的历史残留）
- ⑧整改命名 → 减少④⑤接线负担（双名文件减少路径映射复杂度）
- ④⑤⑦⑧完成后 → ⑨内核填充可聚焦于训练逻辑，无需处理架构债务

### 5.2 协同执行策略

**Batch 1: 基础清理**（已完成）
- ④⑤废壳清理
- ⑧双名文件整改

**Batch 2: 概念治理**（待执行）
- ⑦变体沉积（元认知、认知矩阵）
- ⑧目录层级整改（R1/R2/R3）

**Batch 3: 配置驱动**（待执行）
- ④⑤硬编码接线迁移到 wiring_groups.yaml
- ⑦版本碎片清理

**Batch 4: 最终验证**（待执行）
- verify_integration.py 全量验证
- 更新 ROADMAP 状态

---

## 六、风险控制

### 6.1 风险点识别

| 风险 | 影响 | 预防措施 |
|------|------|---------|
| 删除有引用废壳 | 运行时 ImportError | 先审计引用，重建重导出壳 |
| 双名文件引用断裂 | 导入路径错误 | 批量更新导入路径 |
| 目录合并导致路径冲突 | 模块定位失败 | 保留 shell_resolution.yaml 衍射 |
| 概念变体合并遗漏 | 功能丢失 | 四道查重关卡验证 |

### 6.2 容错机制

```python
# 重导出壳容错（允许平滑过渡）
try:
    from common.L4_0_engines.xxx import YYY  # 新路径
except ImportError:
    from common.L2_0_tools.xxx import YYY  # 旧路径（deprecated）
```

### 6.3 回滚策略

- 所有删除操作先备份到 `backup/` 目录
- shell_resolution.yaml 保留旧路径→新路径映射
- 每个Batch执行后立即 verify_integration.py

---

## 七、验证清单

### 7.1 Batch级验证

每个Batch完成后执行：

```bash
# 语法检查
python -m py_compile <修改的文件>

# 导入测试
python -c "from common.xxx import YYY; print('OK')"

# 集成验证
python scripts/verify_integration.py
```

### 7.2 最终验证

所有任务完成后执行：

```bash
# 废壳清零
python scripts/check_orphan_classes.py --strict  # 预期退出0

# 概念膨胀停止
python scripts/detect_similar_concepts.py --threshold 0.5  # 预期无新增

# 目录层级合规
python scripts/check_directory_redundancy.py --strict  # 预期退出0

# 集成验证
python scripts/verify_integration.py  # 预期 ALL PASSED
```

---

## 八、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-07-08 | 创建专项方案，汇总④⑤⑦⑧三项治理任务分析 |

---

**下一步执行**：按照协同执行策略 Batch 2（概念治理 + 目录层级整改）推进。