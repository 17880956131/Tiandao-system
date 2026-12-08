# 天道系统文档有效性检查清单（专项检查文档）

> **文档版本**: v1.3
> **创建时间**: 2026-07-25
> **最后更新**: 2026-07-27（第二轮精简：理论研究类剥离到docs/research/，审计报告独立归档，design/从95+→66）
> **检查基准**: 基于实际代码扫描和文件验证
> **核心原则**: 文档状态必须与代码实际状态一致，过期文档必须标记或归档

---

## 一、文档归档记录

### 1.1 本次归档操作（2026-07-25 ~ 2026-07-27）

| 归档目录 | 文件数 | 来源目录 | 归档原因 |
|---------|--------|---------|---------|
| `docs/archive/problems_20260704_0716/` | 9 | `docs/problems/` | 07-04~07-16 诊断快照，数据已过时 |
| `docs/archive/reports_20260706_0714/` | 4 | `docs/reports/` | 07-06~07-14 报告，组件数/状态已变化 |
| `docs/archive/tasks_completed/` | 28 | `docs/design/` | 已完成的TASK_P*任务文档（12份，2026-07-27归档） |
| `docs/archive/design_completed_plans/` | 33 | `docs/design/` | 已完成的专项方案/设计文档 |
| `docs/archive/audit_reports/` | 1 | `docs/design/` | 项目审计报告（2026-07-26快照） |
| `docs/archive/wiring_diagrams_legacy/` | 2 | `docs/wiring_diagrams/` | 旧wiring扫描快照 |
| `docs/archive/tasks_completed/` | +1（2026-08-06） | `docs/design/` | TASK_P31（P0-P2 已完成，结论记录完整） |
| **合计** | **78** | — | — |

### 1.2 保留但已标记过期的文档（6份）

以下文档含"主模型"旧命名，但头部已自带过期声明并指向 WB-CCM 权威文档，保留作历史参考：

| 文档 | 过期标记位置 | 指向 |
|------|-------------|------|
| `MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md` | 文件头 L3-L16 | WB-CCM 架构规范 |
| `COGNITIVE_MATRIX_UNIFIED.md` | 文件头 L3-L14 | WB-CCM 架构规范 |
| `PROJECT_CORE_ARCHITECTURE.md` | 文件头 L3-L14 | WB-CCM 架构规范 |
| `SYSTEM_TREE_ARCHITECTURE.md` | 文件头 L8-L15 | WB-CCM 架构规范 |
| `CONFIG_DRIVEN_ARCHITECTURE.md` | 文件头 L10-L13 | WB-CCM 架构规范 |
| `TRAINING_SYSTEM.md` | 文件头 L8-L13 | WB-CCM 架构规范 |

---

## 二、当前有效文档清单

### 2.1 权威架构文档（⭐⭐⭐⭐⭐ 最高优先级）

| 文档 | 版本 | 状态 | 用途 |
|------|------|------|------|
| `WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md` | v1.0.0 | ✅ 权威 | WB-CCM 架构唯一权威规范 |
| `WIRING_ORCHESTRATION_SYSTEM.md` | v1.0.0 | ✅ 权威 | 接线编排唯一权威规范 |
| `PYRAMID_DEPOSITION_ARCHITECTURE.md` | v3.3 | ✅ 强制执行 | 金字塔沉积架构 |
| `DOCUMENTATION_STANDARDS.md` | v2.1.0 | ✅ 强制执行 | 文档编写规范 |
| `CONFIG_DRIVEN_ARCHITECTURE.md` | — | ✅ 权威 | 配置驱动架构规范 |
| `ARCHITECTURE.md` | v8.7.0 | ✅ 权威 | 天道系统统一架构 |

### 2.2 进行中任务文档（2026-07-27 更新）

以下文档为进行中的专项任务/诊断，未完成：

| 文档 | 状态 | 用途 |
|------|------|------|
| `TASK_P26_CONSCIOUSNESS_VERIFICATION.md` | 🔄 进行中 | 意识验证 |
| `TASK_P31_ENVIRONMENT_CONSCIOUSNESS_RESPONSE.md` | 🔄 诊断完成，修复方案制定中 | 环境-意识响应 |
| `TASK_P32_CONSCIOUSNESS_CAUSAL_CLOSURE.md` | 🔄 方案制定完成，开始执行 | 意识因果闭环 |
| `TASK_P33_AWAKENING_SELF_COMMUNITY.md` | 🔄 执行中 | 觉醒自社群 |
| `TASK_P34_STRUCTURAL_FIX.md` | 🔄 执行中 | 结构性修复 |
| `TASK_P35_SHADOW_IMPLEMENTATION_DIAGNOSIS.md` | 🔄 诊断完成，修复待执行 | 影子实现诊断 |
| `TASK_P36_UNIFIED_PIPELINE_ENGINE.md` | 🔄 诊断完成，执行中 | 统一管道引擎 |
| `TASK_P40_SEMANTIC_SPIKE_CONSCIOUSNESS.md` | ⚪ 方案草稿 | 语义脉冲意识注入 |
| `TASK_P42_DATA_LOADING_GAP.md` | ⚪ 诊断分析 | 数据加载缺口 |
| `TASK_P43_WEIGHT_CHAOS_REFINERY.md` | ⚪ 诊断分析 | 权重混乱治理 |
| `case_*.md` (4份) | 🔄 诊断/进行中 | 配置/模块/接线专项诊断 |
| `DOC_VALIDITY_CHECKLIST.md`（本文档） | ✅ 最新 | 文档有效性检查 |

### 2.3 有效设计/规范文档

| 类别 | 文档列表 |
|------|---------|
| 权威架构 | `WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md`, `ARCHITECTURE.md`, `COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md`, `PYRAMID_DEPOSITION_ARCHITECTURE.md`, `CONFIG_DRIVEN_ARCHITECTURE.md` |
| 理论专题 | `INTELLIGENCE_ARCHITECTURE_THEORY.md`, `NEURAL_REPRESENTATION.md`, `LIQUID_NEURONS_SYSTEM.md`, `EMBODIED_EXECUTION_SYSTEM.md`, `SPATIAL_COGNITIVE_MAP.md`, `NEUROFLOW_INTEGRATION.md` |
| 系统规范 | `NEW_MODULE_COMPONENT_GUIDELINES.md`, `INTERFACE_SPEC.md`, `DESIGN_PATTERNS.md`, `CODE_GOVERNANCE_PLAN.md`, `CODE_WIKI.md`, `PROJECT_FOLDER_STRUCTURE.md` |
| 配置规范 | `CONFIG.md`, `CONFIG_SYSTEM.md`, `DATA_DIRECTORY_GUIDE.md`, `TIERED_STORAGE_CONFIG.md`, `WEIGHT_NAMING_SPEC.md`, `PRETRAINED_MODELS.md` |
| 训练相关 | `UNIFIED_TRAINING_FLOW.md`, `TRAINING_CONFIG_OPTIMIZATION.md`, `TRAINING_SPEED_OPTIMIZATION_PLAN.md`, `能力参数扩散专项方案.md` |
| 专项方案 | `CPU_INFERENCE_OPTIMIZATION_PLAN.md`, `SENSOR_*`, `whole_brain_optimization_v2.md`, `awakening_optimization_plan.md`, `brain-preload-architecture.md` |
| 规范审计 | `spec_01_naming_normalization.md`, `spec_02_*`, `spec_03_*`, `module_creation_linkage_rules.md` |
| 其他 | `AI_SECURITY_ARCHITECTURE.md`, `ALGORITHM_PYRAMID_CLASSIFICATION.md`, `FEATURE_ASSEMBLY_SYSTEM.md`, `LIGHTWEIGHT_COGNITIVE_SYSTEM.md`, `MODEL_CLASSIFICATION.md`, `NN_MODULE_CONFIG_DRIVEN_BUILD.md`, `PATH_HEALTH_CHECK_SPEC.md`, `PERFORMANCE_BENCHMARK_STANDARDS.md`, `CPU_PREDICTION_COGNITIVE_MATRIX_INTEGRATION_ANALYSIS.md`, `SENSOR_PREPROCESSING_PIPELINE_STANDARDIZATION.md`, `SENSOR_INTEGRATION_DATA_CLOSED_LOOP_PLAN.md`, `CONFIG_DATA_DIRECTORY_GOVERNANCE_PLAN.md`, `MATHEMATICAL_FOUNDATIONS_VALIDATION.md`, `WIRING_ORCHESTRATION_SYSTEM.md`, `UNIFIED_TRAINING_FLOW.md` |

### 2.4 有效任务文档

| 文档 | 状态 | 说明 |
|------|------|------|
| `ABOT_WORLD_INTEGRATION_PLAN.md` | 🟡 待评审 | ABot世界集成方案 |
| `BACKUP_SYSTEM_GUIDE.md` | ✅ 正式 | 备份系统指南 |
| `CLOUD_STORAGE_GUIDE.md` | ✅ 正式 | 云盘同步指南 |
| `CONNECTION_INVENTORY.md` | ✅ 自动生成 | 连接普查（可刷新） |
| `L4_SYSTEMS_WIRING_MAP.md` | ✅ 参考 | L4系统接线图 |
| `METACOGNITION_SELF_REFERENCE_OPTIMIZATION.md` | 🟡 待评审 | 元认知优化 |
| `PERFORMANCE_BENCHMARK_TASK.md` | 🟡 路线图 | 性能基准测试 |
| `PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md` | 🟡 待评审 | 程序合成预案 |
| `SYSTEM_MODEL_SEPARATION_TASK.md` | 🟡 设计中 | 系统-模型分离 |
| `TODO_CLEANUP_TASK.md` | 🟡 路线图 | 源码TODO清理 |
| `USER_GUIDE.md` | ✅ 正式 | 用户指南 v3.2.0 |
| `WEB_KG_FIRST_PERSON_LEARNING.md` | 🔄 执行中 | Web知识图谱学习 |
| `WEIGHT_UNIFICATION_TASK.md` | 🟡 设计中 | 权重统一方案 |
| `WHOLE_BRAIN_ACTIVATION.md` | ✅ 参考 | 全脑激活专项 |
| `WHOLE_BRAIN_MOVIE_TRAINING.md` | ✅ 验证通过 | 全脑影片训练 |
| `WPS_CLOUD_SYNC_CONFIG.md` | ✅ 正式 | WPS云同步配置 |

---

## 三、数据有效性核查

### 3.1 数据资产真实状态（排除过期文档干扰）

| 数据类别 | 实际值 | 过期文档错误值 | 验证方式 |
|---------|--------|--------------|---------|
| 知识图谱节点 | 7254 | "8节点" | `data/knowledge/knowledge_graph.json` |
| 知识图谱边 | 8316 | "10边" | 同上 |
| 预训练权重 | 689MB GGUF + 5GB safetensors | "数据不足" | `data/seeds/` 目录扫描 |
| 训练 checkpoints | 12个 / 2.2GB | "无训练数据" | `data/checkpoints/` 扫描 |
| 多模态编码器 | mmproj已注入 | "视觉缺失" | bootstrap日志 |

### 3.2 参数扩散机制验证

| 扩散路径 | 完成度 | 验证方式 |
|---------|--------|---------|
| 语言组件直接注入 | 100% | bootstrap 日志：hybrid模式注入 |
| 视觉能力扩散 | 100% | mmproj 注入日志 |
| 语义投影扩散 (P0-1) | ✅ 阶段一完成 | 语义对齐损失 0.0591，有梯度 |
| 工具调用扩散 | 100% | ToolCallBridge 已实现 |
| 深度思考扩散 | 100% | LLM-CoT 引擎已实现 |

---

## 四、文档检查规则

### 4.1 过期判定标准

| 标准 | 说明 |
|------|------|
| 标准1 | 日期标记为 07-04~07-16 的诊断类文档 |
| 标准2 | 包含"主模型"旧命名（已被WB-CCM取代） |
| 标准3 | 描述知识图谱"仅8节点10边"等过时数据 |
| 标准4 | 描述"数据不足""无训练数据"等已证伪内容 |
| 标准5 | 已完成的修复计划文档（计划已执行完毕） |
| 标准6 | wiring相关旧文档（已迁移到配置驱动） |

### 4.2 文档维护规则

1. **新建文档**必须标注版本、日期、状态
2. **引用数据**必须基于实际文件扫描，不参考过期文档
3. **架构描述**必须引用 WB-CCM 权威文档
4. **完成的任务文档**应及时归档到 `docs/archive/`
5. **过期文档**应在头部添加声明并指向最新权威文档

---

## 五、定期检查机制

| 检查项 | 频率 | 负责人 |
|--------|------|--------|
| 过期文档归档 | 每次重大更新后 | 架构组 |
| 数据状态验证 | 每月 | 数据组 |
| 文档引用链检查 | 每月 | 架构组 |
| 权威文档同步 | 架构变更时 | 架构组 |

---

## 六、归档目录索引

```
docs/
├── design/                      — 66份：设计规范 + 进行中任务（权威入口）
├── research/                    — 5份：理论研究/哲学思考（已剥离）
├── tasks/                       — 任务规划文档
├── problems/                    — 当前问题追踪
├── reports/                     — 当前报告
└── archive/
    ├── problems_20260704_0716/  — 9份过期诊断文档
    ├── reports_20260706_0714/   — 4份过期报告
    ├── tasks_completed/         — 28份已完成任务文档
    ├── design_completed_plans/  — 33份已完成设计/方案文档
    ├── audit_reports/           — 1份项目审计报告
    └── wiring_diagrams_legacy/  — 2份旧wiring图
```

---

*本文档随项目状态更新维护，最近更新：2026-07-27*
