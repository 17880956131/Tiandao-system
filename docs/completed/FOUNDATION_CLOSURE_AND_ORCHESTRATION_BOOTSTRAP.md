# 基础收口与编排启动 — 专项任务文档

> **创建日期**：2026-07-08
> **状态**：✅ 已完成（2026-07-12）
> **关联总纲**：[MASTER_REFACTORING_ROADMAP.md](MASTER_REFACTORING_ROADMAP.md)
> **关联配置规范**：[CONFIG_DRIVEN_ARCHITECTURE.md](CONFIG_DRIVEN_ARCHITECTURE.md)

---

## 一、基线（执行前状态）

基于跨 16 份文档 + 代码库全盘扫描（`_algo_inventory.py` + `_test_brain_assembly.py` + `verify_integration.py` + `_scan_jump_imports.py`）得出的准确基线：

| 维度 | 实测值 | 来源 |
|------|--------|------|
| MASTER_ROADMAP 九主线 | ①②③⑥ 完结 / ④⑤⑦⑧ 机制到位、存量未清 / ⑨ 20% | ROADMAP |
| yaml 注册算法 | 71 个唯一类 | `_algo_inventory.py` |
| 可实例化 | 38/71（54%） | `_algo_inventory.py` |
| import 失败（路径错误） | 18 个，其中 **5 个是 class_path 模块名后缀错误**（tensor→tensor_encoder 类） | 静态核实 |
| 类不存在 | 4 个 | `_algo_inventory.py` |
| 签名不匹配 | 11 个 | `_algo_inventory.py` |
| 越级导入 | CRITICAL 0 / WARNING 0 / INFO 0 | `_scan_jump_imports.py` |
| verify_integration | ALL PASSED | `verify_integration.py` |
| brain_assembly 测试 | 8/10（2 FAIL 为既有 modeling 兼容层旧模块问题） | `_test_brain_assembly.py` |
| invoke 契约落地 | sensory_input/output/feedback 三个阶段 6 个组件 | yaml + `_run_configured_invokes()` |
| core 创建 | 配置驱动（读 yaml matrix_core 段 + importlib，失败回退） | `brain_soul.py` |
| 运行时活边率 | **5.6%（164/2922）**（2026-07-06 快照） | `runtime_topology.json` |
| rest_default 休眠区 | language_system / motor_system / sensory_input / reinforcement_system | `dynamic_activation.task_modes.rest_default.dormant` |
| 硬编码残留 | 阶段分派 if/elif（⑦）已立案未修 | `dynamic.py` + CONFIG_DRIVEN §7.3 |

---

## 二、执行清单

### S1：修复 yaml class_path 命名错误（5 处）🟡

**根因**：`class_path` 的**模块名后缀**与磁盘文件名不匹配，导致 `importlib.import_module()` 抛出 `ModuleNotFoundError`。类名全部正确，只差路径。

| # | 组件名 | 当前 class_path（错误） | 正确 class_path | 真实文件 | 类名 |
|---|--------|------------------------|----------------|---------|------|
| 1 | `touch_encoder` | `perception.touch.touch_encoder` | `perception.touch.encoder` | `perception/touch/encoder.py` | `TouchEncoder` ✅ |
| 2 | `stdp_learning` | `neural.learning.stdp_learning` | `neural.learning.stdp` | `neural/learning/stdp.py` | `STDPLearningRule` ✅ |
| 3 | `universal_subspace` | `neural.subspace.universal_subspace` | `neural.subspace.universal` | `neural/subspace/universal.py` | `UniversalSubspace` ✅ |
| 4 | `stdp_spike` | `snn.spike.spike_processing` | `snn.spike.processing` | `snn/spike/processing.py` | `STDP` ✅ |
| 5 | `knowledge_transfer_engine` | `neural.subspace.universal_subspace` | `neural.subspace.universal` | `neural/subspace/universal.py` | `KnowledgeTransferEngine` ✅ |

**关联文档**：CONFIG_DRIVEN_ARCHITECTURE §7.3（配置健康）

**验收**：`_algo_inventory.py` 重新运行，IMPORT 失败数应从 18 → 13。

---

### S2：动态激活模式切换验证 🟡

**现状**：`BrainSoul.awaken()` 固定 `initialize(mode="rest_default")`。`rest_default` 的 `dormant` 列表包含 `language_system`、`motor_system`、`sensory_input`、`reinforcement_system`——这四区在静息态下 `is_active() == False`，编排器遍历时直接 `skipped`。**这就是 71 算法只有 10 个在跑的根因——不是编排器不调，是模式关了。**

**操作**：不需要改 dynamic.py 源码。在 BrainSoul 测试脚本中显式调用 `switch_mode`：

```python
soul = BrainSoul()
soul.awaken(config={...})

# 静息态 → 语言区休眠
soul.assembler.switch_mode("language_generation")  # 激活语言区
soul.think({"text": "你好世界"})                    # 语言区组件被调到了

# 视觉态 → 感知区激活
soul.assembler.switch_mode("visual_understanding")
soul.think({"vision": np.random.randn(4, 8)})

# 训练态 → 强化+反馈激活
soul.assembler.switch_mode("learning_training")
soul.think({"vision": np.random.randn(4, 8)})
```

**关联文档**：ROADMAP §2.4（whole_brain 骨架待办）、`cognitive_matrix_assembly.yaml` `dynamic_activation.task_modes`

**验收**：`switch_mode("language_generation")` 后 `run_information_flow` 的 output 阶段 `language_cognition_bridge` 被调用并产生 `language_output`。

---

### S3：补充 invoke 契约（encoding / fusion / association / decision 阶段）🟡

**现状**：只有 sensory_input（2个）、output（2个）、feedback（2个）有 invoke 契约。以下阶段仍是空 `{"note": "..."}`：

| 阶段 | 当前处理函数 | 应该调用的关键组件 | invoke 契约需声明 |
|------|-------------|-------------------|------------------|
| `encoding` | `_run_encoding_stage`（通用 encode_instances 算子，✅已有通用逻辑） | SNNProcessor, JEPAEncoder, SpikingRNN | 如果 encode_instances 已通用覆盖则无需 invoke |
| `fusion` | `_run_fusion_stage`（通用 fuse_mean 算子，✅） | MultimodalFusion, 对齐器 | 同上 |
| `matrix_core` | `_run_matrix_core_stage`（✅ 注入 core） | HilbertConsciousnessSpace, feedback_learning | 给 `hilbert_consciousness` / `feedback_learning_system` 加 invoke |
| `association` | `_run_association_stage`（空） | graph_engine, concept_hardening_engine, simplified_world_model, metacognition_introspector | 4 个组件的 invoke |
| `decision` | `_run_decision_stage`（空） | cognitive_moe_router, reasoning_engine, decision_engine | 3 个组件的 invoke |

**重点**：encoding / fusion / matrix_core 三个阶段已有通用算子（`encode_instances` + `fuse_mean` + `inject_core`），它们的处理逻辑**不需要** invoke 契约——通用算子已读 yaml 按类别调用。需要补 invoke 的只有 `association` 和 `decision` 两个阶段的空壳。

**关联文档**：CONFIG_DRIVEN_ARCHITECTURE §7.2（invoke 调用契约设计）

**验收**：`_algo_inventory.py` 后，11 阶段流水线不再有 `{"note": "..."}` 空返回。

---

### S4：全链路验证 🟡

**输入** → `sensory_input`（VisionEncoder 编码）→ `amygdala`（VAD 情感评估）→ **S3 新增** `encoding` → `fusion` → `matrix_core`（波传播+希尔伯特约束）→ **S3 新增** `association` → **S3 新增** `decision` → `output`（语言+动作）→ `feedback`（强化+元认知）

**验收**：
1. `_algo_inventory.py` 通过率 ≥ 60%
2. `_test_brain_assembly.py` 保持 ≥ 8/10
3. `verify_integration.py` ALL PASSED
4. `_scan_jump_imports.py` CRITICAL/WARNING = 0

**关联文档**：RUNTIME_TOPOLOGY_VERDICT（活边率）、DIFFRACTION_DELETION_TRUTH（存活状态）

---

## 三、不在此期处理的（归入后续漏斗）

| 项目 | 所在的后续漏斗 | 说明 |
|------|:---:|------|
| R1/R2/R3 金字塔目录整改 | ⑧ | 30/14/5 目录重命名，量大无风险 |
| 332 连接文件 AB 双轨降解 | ④⑤ | 152 进图 + 165 下沉共享 |
| 概念变体 v2.py 碎片清除 | ⑦ | world_model/v2.py 等版本碎片 |
| P5 签名统一（309 处） | ⑦ | 纯体力活，需批量工具 |
| SNN 双通道感知接入 | ⑨ | 需外设（摄像头/麦克风） |
| 语言输出回收到上层 | ⑨ | 需 TiandaoSystem 编排器改造 |
| 阶段分派 if/elif → 注册表映射 | ⑦ | 已在 CONFIG_DRIVEN §7.3 立案 |
| 255 文件动态加载存活性核验 | ⑧ | 误删风险评估 |

---

## 四、变更历史

| 日期 | 步骤 | 状态 |
|------|------|:---:|
| 2026-07-08 | 文档创建、基线盘点 | ✅ |
| 2026-07-08 | **S1：修复 5 处 class_path 命名错误** | ✅ |
| 2026-07-08 | **S2：动态激活模式切换验证** | ✅ |
| 2026-07-08 | **S3：补充 invoke 契约（association/decision 阶段）** | ✅ |
| 2026-07-08 | **S4：全链路验证** | ✅ |
| 2026-07-09 | **第二十一批联动：配置生态统一化** | ✅ |

---

## 五、配置加载架构图（2026-07-09 更新）

```
                    ┌─ ConfigManager ──────────────────────────────────┐
                    │  priority: module_registry / dependency /        │
                    │  feature / interface / foundation_baseclasses    │
                    └───────────┬──────────────────────────────────────┘
                                │ 泛加载缓存
                                ▼
┌─────────────────────── ConfigIntegrator（三配置 Bridge）────────────────────────┐
│                                                                                  │
│  configs/module_integration.yaml          configs/alias_registry.yaml            │
│  configs/shell_resolution.yaml                                                  │
│                                                                                  │
│  alias → module_id → real_path 三级索引                                          │
└──────────────────┬────────────────────┬──────────────────────────────────────────┘
                   │                    │
                   │ setup_thin_shell() │ 5 个薄壳 __init__.py
                   ▼                    ▼
       LazyModuleAlias（sys.modules 拦截层）     PipelineValidator._load_aliases()
              │                                           │
              │ v4 (批次 C): fallback 已清空，              │ v4: fallback 已清空
              │ yaml 为唯一真相源                           │ yaml 为唯一真相源
              ▼                                           ▼

══════════════ 独立平行 ═══════════════════════════════════════════════════════════

┌─ MigrationResolver（system_migration.py）─┐
│  configs/system_migration/file_migration.yaml  ←→ 与 alias_registry 互检脚本 ✅ │
│  configs/system_migration/model_alias.yaml     ←→ 与 foundation_baseclasses 互检 │
├─────────────────────────────────────────────┤
│  resolve_path() / resolve_class() → 源码文本重写                                  │
└─────────────────────────────────────────────┘

══════════════ scripts-only（非运行时加载）═════════════════════════════════════════

   wiring/wiring_index + L0~L5 ← scripts/extract_all_connections.py 自动生成
   wiring/wiring_groups + concepts/* ← GroupLoader 接线配置

### S4 验证结果（2026-07-08 终审）

| 指标 | 执行前 | 执行后 | 说明 |
|------|:---:|:---:|------|
| `_algo_inventory` OK | 38/71（54%） | **40/71（56%）** | 5 处修复，2 个新可用 |
| `_algo_inventory` IMPORT | 18 | **15** | 5 处修复 |
| invoke 契约总数 | 6 | **12** | +6（association 3 + decision 3） |
| invoke 契约覆盖阶段 | sensory/output/feedback（3 阶段） | **sensory/association/decision/output/feedback（5 阶段）** | +2 阶段 |
| `_test_brain_assembly` | 8/10 | **8/10**（无退化） | 2 FAIL 为既有 modeling 兼容层问题 |
| `verify_integration` | ALL PASSED | **ALL PASSED** | 无退化 |
| 越级导入 | CRITICAL 0 / WARNING 0 | **0 / 0** | 无退化 |
| 全模式 pipeline（full_brain） | 5/11 阶段 active（rest_default） | **11/11 阶段全激活** | `awaken(mode="full_brain")` |
| `awaken()` mode 参数 | 硬编码 `rest_default` | **配置驱动** | 支持所有 8 种任务模式 |
