# 连接治理与金字塔下沉机制 — 走线成图·匹配人脑·逐步接线

> **版本**: v2.9
> **日期**: 2026-07-15
> **状态**: 🟢 P1 结构收尾推进中（79 薄胶水文件识别 + 47 集成配置化完成 + 73 接线规则新增 + 配置分片落地 + BrainSoul 接口收口 + 组件实例化率 26%→86.6%）
> **关联文档**:
> - [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) — 三才四层（魂魄体）迁移
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔下沉
> - [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md) — 人脑分区参照（15 功能系统 / 9 层）
> - [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) — 概念变体治理
> - [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md) — 新建模块/组件判断流程与检查清单
> - 权威装配配置：`configs/cognitive_matrix_assembly.yaml`
> - 装配器：`src/whole_brain/assembler/`（`registry.py` + `dynamic.py`，已按规则 L 整改）
> - 旧名迁移记录：`configs/wiring/name_migration_map.json`

---

## 零、这份文档要解决什么

一句话概括核心洞察（已由实测数据证实）：

> **这个项目真正的"算法"不多，大部分代码是"组件之间的连接"。而当前每需要连一次，就硬编码 import + 新建一个文件——这才是重复文件和概念变体爆炸的真正根源。**

**实测证据：**

| 指标 | 数值 | 来源 |
|------|:----:|------|
| 文件名直接带连接词(bridge/adapter/integration/fusion/router/pipeline) | 210 (7.1%) | 全仓扫描 |
| 类名是连接型(*Bridge/*Adapter/*Integrator/*Fusion/*Router) | 303 (6.9%) | 全仓扫描 |
| 同名类(≥2 处定义) | 610 | detect_duplicate_classes |
| 概念变体 / 异名同实族 | 200+ / 15+ | CONCEPT_VARIANT 文档 |
| L4/底座 类数比（倒三角） | 2.81 | 分层统计 |

以上仅是**明着叫"连接"**的部分；大量 `*_core.py`、`with_xxx.py`、`*_stage` 方法本质也是连接胶水，真实占比远高于 7%。

**本文档确立一套机制**，把"连接"从"写死的文件"变成"配置的走线 + 复用的算子"，从而：
1. 大幅减少重复文件与重复连接文件
2. 让"模型"能被一张**构造图**清晰表达，并与**人脑架构**对齐校验
3. 与三才四层迁移、金字塔下沉形成同一套收敛方向

---

## 一、正本清源：三个认知纠偏

### 1.1 "模型层"不是"有一个模型"，而是"抽象算法的组装点"

用户澄清（本文档据此立论）：

> 模型这一块，其实也不是要"分出一个模型"，因为并没有一个专门的模型。它是把共享层里的**模型算法全部抽成基类/通用件**，然后在这个地方**通过配置文件组装**出来。

所以：

```
common/（金字塔底座）        = 把所有算法/组件抽成通用基类与零件（造零件）
whole_brain/（模型层）       = 不含新算法，只含"组装图 + 组装逻辑"（搭积木）
tiandao/（系统层）           = 调度装配好的模型去跑（开工厂）
```

- **模型层几乎不写算法**。它的产物是"哪些零件、按什么走线连成一个可运行的认知体"。
- 真正的算法零件全部沉在 `common`，被**多个组装图复用**。

### 1.2 "模型层和 L4 看着重复"——这是必要的张力，靠"逐层依赖、向上聚合"化解

用户原话：

> 模型层和里面的 L4 层其实有重复的感觉，但不分出来的话，又无法做到完全通用的状态，所以才逐层依赖、向上聚合。

解释这个"看似重复"：

| 层 | 里面是什么 | 通用性 | 谁能用 |
|----|-----------|--------|--------|
| `common` L4 通用组件 | 单个算法零件（SNN、注意力、投影、融合…） | **完全通用** | 任何组装图、任何系统 |
| `whole_brain` 模型层 | 由零件**连接组装**出的具体认知体 | **特定构型** | 只是"这一种脑" |

二者不是重复，是**零件 vs 成品**的关系：
- 零件留在 `common` → 保证"完全通用"，谁都能复用
- 成品放在 `whole_brain` → 保证"模型是什么"能被表达
- **向上聚合**：`common` 造件 → `whole_brain` 按图组装 → `tiandao` 调度运行，依赖严格单向

若不分离，算法零件就会和"这一种脑的组装逻辑"焊死在一起（就是现在 L4_1_models 里"零件+设计图混装"的病），零件无法被别的系统复用。

### 1.3 根目录配置已有"组装雏形"，但不够——所以要独立模型层

现状：`configs/cognitive_matrix_assembly.yaml` **已经**用配置声明了组件（`class_path`/`brain_region`/`default_config`），这是组装机制的雏形。

但它**只声明了节点，没声明连接**：
- 有：每个组件在哪、什么脑区、什么参数（**节点表**）
- 缺：组件之间谁连谁、按什么顺序、数据怎么变换（**连接表 / 走线**）

连接目前硬编码在 `dynamic.py` 的阶段处理链里：

```python
# 实际代码（节选）：阶段流转写死在 elif 链 + _run_*_stage 方法
if stage_name == "sensory_input":   ... self._run_sensory_stage(...)
elif stage_name == "encoding":      ... self._run_encoding_stage(...)
elif stage_name == "fusion":        ... self._run_fusion_stage(...)
elif stage_name == "matrix_core":   ... self._run_matrix_core_stage(...)
# ... 走线 = Python 代码，不是数据
```

**结论**：配置组装做了一半（节点化），但**连接还没数据化**。这就是"还达不到要求、必须单独立模型层 + 补连接机制"的根本原因。

---

## 一（续）、用户需求的五分类决策框架（v2.0 新增）

当用户提出一个需求时，先判定它属于哪一类，再决定走哪条治理通道。这是连接治理文档与其他规则的**总入口判断**。

| 分类 | 判定标准 | 关键词 | 处理通道 | 产物 |
|------|---------|--------|---------|------|
| **A. 新模块构建** | 用户要一个**全新能力/组件/算法**，项目里无近似实现 | "新建一个…"、"增加…模块"、"做一个…" | ① 四道查重 → ② 概念分级 → ③ 金字塔下沉 → ④ `module_registry.yaml` 注册 → ⑤ `cognitive_matrix_assembly.yaml` 装配 | 新增零件（`common`）+ 新增装配节点（`whole_brain`） |
| **B. 模块接线** | 用户已有 A 和 B，问"它们怎么连起来"、"怎么协同" | "怎么接线"、"怎么连接"、"如何联动"、"走线" | ① 连接普查 → ② 走线成图 → ③ 匹配人脑 → ④ 配置 `connections` 段 → ⑤ 复用通用算子 | 新增 `connections` 边 + 可能新增 Connector 算子 |
| **C. 算法更新** | 用户要求**改算法本身**（精度、性能、新公式） | "优化…算法"、"改进…模型"、"提高…准确率" | ① 定位当前算法文件（在 `common` 里）→ ② 不破坏接口地修改 → ③ 更新基类/变体 → ④ 回归测试 | 修改现有零件实现，不改变接线 |
| **D. 概念/功能/逻辑框架澄清** | 用户问"这是什么"、"应该怎么理解"、"属于哪个区域" | "本质是什么"、"为什么"、"属于…还是…" | ① 查概念归属树（SYSTEM_TREE_ARCHITECTURE.md）→ ② 查概念变体治理 → ③ 给出定位/命名建议 → ④ 如需落地，转 A/B/C | 文档澄清 + 可能的命名/归属调整 |
| **E. 区域/架构接线更新** | 用户要求**调整某块区域的走线**（如世界模型、SNN、知识图谱整体重构） | "世界模型…重构"、"SNN…接线"、"认知矩阵…路线" | ① 区域级连接普查 → ② 按人脑架构重绘 → ③ 删冗余 bridge → ④ 配置化 → ⑤ 旧名迁移 | 区域构造图更新 + `connection_graph.json` 更新 + `name_migration_map.json` 更新 |

**决策流程图**：

```
用户提问
  │
  ├─ 要新增能力？ ──→ A. 新模块构建
  │
  ├─ 已有模块怎么连？ ──→ B. 模块接线
  │
  ├─ 改算法效果？ ──→ C. 算法更新
  │
  ├─ 问归属/概念/框架？ ──→ D. 概念框架澄清
  │
  └─ 某区域整体重构/接线？ ──→ E. 区域接线更新
```

**与本文档的关系**：

- A、C 主要走 **PYRAMID_DEPOSITION_ARCHITECTURE.md**（零件下沉/基类提炼）
- B、E 主要走 **本文档**（连接治理、走线成图、配置化）
- D 主要走 **SYSTEM_TREE_ARCHITECTURE.md** + **CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md**
- 任何涉及路径/文件名变更的操作，必须同步 **directory-naming.md** + **name_migration_map.json**

> 新建模块/组件/系统前的判断流程与检查清单，详见 [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md)

---

## 二、连接的本质拆解：接线图 + 变换逻辑

任何"把 A 连到 B"都由两部分组成，**必须拆开**：

```
连接 = 【接线图 WHO/WHAT】          +   【变换逻辑 HOW】
        谁连谁 / 顺序 / 触发 / 开关       张量怎么对齐、投影、融合、门控
        ↓                                 ↓
        走配置（数据）                    复用通用算子（一份代码，多处复用）
```

**当前的病**：两者糅在一个新建 bridge 文件里硬编码。以 [WorldModelCalibrationBridge](../src/systems/tiandao/L4_0_engines/world/model/calibration/bridge.py) 为例，它的 docstring 自己写着"连接三大模块"，文件里同时写死了：
- 接线（`from ...physics.constrained.learner import RK4Integrator` —— 谁连谁）
- 变换（校准算法 —— 怎么变换）

于是每换一对组件，就复制一份 → 异名同实爆炸。

**治理后**：

- **接线图** → 进配置的 `connections` 段（见 §四）
- **变换逻辑** → 抽成 `common` 的通用连接算子（见 §五），投影/对齐/融合就那几种，全项目复用
- **只有"世上没有的新算法"才配新建文件**

### 2.1 判断一个连接该不该建新文件——黄金判据

> **把两端组件的名字抹掉，剩下的逻辑还独立成立吗？**
> - 不成立（本质只是"把 A 的输出塞给 B"）→ **配置一条边**，不建文件
> - 成立，且是通用数学（投影/对齐/融合/门控）→ 抽成 **common 通用算子**，仍不为这对组件建专属文件
> - 成立，且是**世上没有的新算法** → 才建新文件（放 common 或 whole_brain）

---

## 三、核心机制：连接治理五步法（走线成图·匹配人脑·逐步接线）

用户给出的治理主线，形式化为可执行的五个阶段：

```
① 统计连接      → ② 走线成图      → ③ 匹配人脑      → ④ 修正        → ⑤ 逐步接线
扫描所有连接      形成完整模型         与人脑架构        对齐/删冗/       降解硬编码连接
关系(桥/胶水)     构造图(节点+边)      (15系统9层)对照    补缺/纠向        为"配置边+通用算子"
```

### 阶段①：统计连接（连接普查）

**目标**：把散落在全仓的连接关系全部抽出来，形成一张**连接清单（边表）**。

**扫描对象（连接的四种伪装）：**
1. 命名连接：`*bridge*` `*adapter*` `*integration*` `*fusion*` `*connector*` `*router*` `*pipeline*` 文件/类（210 文件 / 303 类，已知）
2. 阶段连接：`dynamic.py` 的 `_run_*_stage` 链（脑区间走线）
3. 硬编码连接：模块 A 顶层 `import B` 且只为"把 B 的输出喂给 A"的调用
4. 配置连接：`cognitive_matrix_assembly.yaml` 已声明的组件（节点，无边）

**产物**：`docs/connection_inventory.md`（自动生成）+ 机器可读 `configs/connection_graph.json`，每条边记录：
```
{from, to, transform(变换类型), trigger(触发时机), source(现在写在哪个文件/方法), status(硬编码/配置/待定)}
```

**工具**：新增 `scripts/scan_connections.py`（AST 扫描 import 边 + docstring "连接" 声明 + 阶段链解析）。

### 阶段②：走线成图（构造图）

**目标**：把边表渲染成**完整模型构造图**——节点=算法零件/脑区，边=连接走线。

**产物**：
- `docs/MODEL_CONSTRUCTION_GRAPH.md`：分层构造图（Mermaid / DOT），按脑区聚类
- 图中标注每条边的 `transform` 类型，暴露"同一种变换被重复实现了多少次"

**价值**：一眼看出①哪些连接重复、②哪些组件是孤岛（无入边/无出边）、③哪些走线绕过了应有的枢纽。

### 阶段③：匹配人脑（对照校验）

**目标**：拿构造图与 [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md) 的人脑 15 功能系统 / 9 层布局逐条比对。

**人脑参照（既有文档，摘要）：**
```
第8层 前额叶：决策(dlPFC) + 元认知(前扣带回)
第7层 语言(布洛卡/韦尼克) + 运动(运动皮层)
第6层 知识记忆(海马/MTL) + 强化学习(基底神经节)
第5层 世界模型/想象(默认模式网络 DMN)
第4层 多模态融合(颞顶联合区 TPJ)
第3层 注意力门控(丘脑/扣带) + 矩阵处理(海马/内嗅)
第2层 认知矩阵核心(中脑+丘脑)         ← CognitiveMatrixCore
第1层 高级感觉皮层(V2-V5/A2/S2)
第0层 初级感觉输入(视网膜/耳蜗/皮肤)
```

**比对输出三类差异：**
- **多余边**：代码里有、人脑里无 → 候选删除（很可能是硬编码冗余连接）
- **缺失边**：人脑里有、代码里无 → 候选补齐（真正缺的连接）
- **错向边**：方向/枢纽不符合解剖（如绕过丘脑门控直连皮层）→ 候选纠正

### 阶段④：修正（对齐 + 去冗 + 补缺 + 纠向）

**目标**：按③的差异清单，对连接做手术：
- 删多余边（同时删掉承载它的重复 bridge 文件）
- 补缺失边（优先用**已有通用算子** + 配置边实现，而非新建文件）
- 纠错向边（改配置里的 from/to/trigger）
- 合并异名同实的连接变换（15+ 族 → 收敛为少数通用算子）

**每步验证**：编译 0 错误 + 全链路 `brain=69 regions=70 / 11 阶段 7 活跃` 不退化。

### 阶段⑤：逐步接线（降解硬编码）

**目标**：把硬编码连接**逐条降解**为"配置一条边 + 调用通用算子"，直到大部分 bridge 文件消失。

**降解单条连接的标准动作：**
1. 在 `connection_graph`（配置）中登记这条边
2. 确认变换逻辑已有通用算子（无则先抽一个到 `common`）
3. 让装配器读配置自动布线（见 §四 execute）
4. 删除原 bridge 文件 / 原 `import`
5. 跑全链路验证，绿则提交，红则回滚

**收敛判据**：连接型文件占比从 7.1% 持续下降；同名类从 610 下降；构造图与人脑图差异趋零。

---

## 三（续）、模块注册配置对接（v2.0 新增）

连接治理与模块注册不是两张皮，而是**同一流程的两个视图**。

### 节点注册（module_registry.yaml / cognitive_matrix_assembly.yaml）

每新增一个算法零件或脑区组件，必须先在**节点注册表**登记：

| 配置 | 用途 | 对应五分类 |
|------|------|-----------|
| `configs/module_registry.yaml` | 模块 ID、层级、依赖声明、状态 | A. 新模块构建 |
| `configs/cognitive_matrix_assembly.yaml` | 脑区组件装配：class_path、brain_region、default_config | A/B/E |
| `configs/path_registry.yaml` | 路径权威：模块名→物理路径 | A/B/E（涉及改名时） |
| `configs/wiring/connection_graph.json` | 运行时连接图：from/to/transform/trigger | B/E |
| `configs/wiring/name_migration_map.json` | 旧名→新名映射（兼容性） | E（区域接线更新） |

### 注册顺序

```
新模块/新接线需求
    │
    ├─ 若是新零件/新能力 → 先 module_registry.yaml（拿模块ID）
    │                      → 再 cognitive_matrix_assembly.yaml（声明脑区节点）
    │                      → 最后连接图（如需接线）
    │
    └─ 若是纯接线 → 直接修改 connection_graph.json / cognitive_matrix_assembly.yaml::connections
```

### 关键字段约定

```yaml
# cognitive_matrix_assembly.yaml 节点段
world_model_system:
  brain_region: "default_mode_network"
  components:
    - name: world_model_predictor
      class_path: common.L4_1_models.world_model.base    # 必须指向 common 基类/变体
      class_name: WorldModelPredictor
      role: auxiliary
      brain_region: "dmn_prefrontal"
      default_config:
        hidden_dim: 256

# 新增 connections 段
connections:
  - id: matrix_to_world_model
    from: matrix_core
    to: world_model_predictor
    transform: tensor_project
    args: {src_dim: 128, dst_dim: 256}
    trigger: after_wave
    brain_edge: "第2层→第5层 (中脑丘脑→DMN)"
    enabled: true
```

### 禁止

- ❌ 先在 `cognitive_matrix_assembly.yaml` 写节点，后补 `module_registry.yaml`
- ❌ 新连接不登记 `connection_graph.json`，直接写死 `elif` 链
- ❌ 改名/迁移不更新 `name_migration_map.json`

---

## 四、连接的数据化：`connections` 配置段

在 `cognitive_matrix_assembly.yaml` 增加连接段（节点已有，补边）：

```yaml
# 现有：节点表（组件在哪、什么参数）—— 保留
matrix_core:
  class_path: whole_brain.core.matrix.core     # (三才迁移后)
  ...

# 新增：连接表（走线）—— 把硬编码的阶段流转数据化
connections:
  - id: matrix_to_world_model
    from: matrix_core            # 源节点(认知矩阵)
    to: world_model              # 目标节点(世界模型)
    transform: tensor_project    # 复用的通用算子名(见 §五)
    args: {src_dim: 128, dst_dim: 256}
    trigger: after_wave          # 触发时机
    brain_edge: "第2层→第5层 (中脑丘脑→DMN)"   # 人脑对照(阶段③用)
    enabled: true

  - id: sensory_to_matrix
    from: [vision_encoder, audio_encoder, touch_encoder]  # 多源
    to: matrix_core
    transform: multimodal_fuse
    args: {weights: {visual: 0.3, audio: 0.4, tactile: 0.3}}
    trigger: on_input
    brain_edge: "第0/1层→第2层 (感觉皮层→丘脑汇聚)"
    enabled: true
```

**装配器改造（`dynamic.py`）：** 用一个**通用布线器**读 `connections`，取代 `_run_*_stage` 的 elif 硬链：
```
for edge in config.connections:
    if not edge.enabled: continue
    src_out = registry.get_output(edge.from)          # 取源组件输出
    op = connector_ops.get(edge.transform)            # 取通用算子
    result = op(src_out, **edge.args)                 # 执行变换
    registry.feed(edge.to, result, when=edge.trigger) # 喂给目标
```

一条 `elif` + 一个 `_run_*_stage` 方法 → 降解为一条 yaml 边。

---

## 五、通用连接算子层：`common/L2_0_tools/connectors/`

变换逻辑收敛为**少量可复用算子**，全项目共享一份实现：

```
common/L2_0_tools/connectors/
├── __init__.py
├── base.py            # Connector 基类：connect(src_out, **args) -> dst_in
└── ops/
    ├── encode.py       # encode_instances  遍历编码+张量标准化+异常回退
    ├── fuse.py         # fuse_mean / fuse_weighted  多向量融合
    └── invoke.py       # invoke_component / invoke_chain  通用组件调用+回退
```

**已落地的算子（v2.1）**：

| 算子 | 来源 | 用途 | 接入位置 |
|------|------|------|---------|
| `encode_instances` | `_run_encoding_stage` | 遍历组件 → encode/forward → 标准化张量 | dynamic.py `_run_encoding_stage` |
| `fuse_mean` | `_run_fusion_stage` | 多输入向量取平均 | dynamic.py `_run_fusion_stage` |
| `invoke_component` | `_run_amygdala/cerebellum/sleep_stage` | 查找组件 → 调用方法 → 异常回退 | dynamic.py 多个阶段 |

**待落地的算子**：

| 算子 | 来源 | 状态 |
|------|------|------|
| `tensor_project` | 维度变换（128→256 等） | 🔴 待识别 |
| `temporal_align` | 时间/语义对齐 | 🔴 待识别 |
| `attention_gate` | 注意力门控/路由 | 🔴 待识别 |
| `param_calibrate` | 参数校准（吸收 CalibrationBridge） | 🔴 待识别 |

- 这些算子**剥离了具体组件名**，只做纯数学变换 → 天然通用、天然复用
- 现有 200+ 连接变体，绝大多数可归约到这 ~5 类算子
- 新增连接优先复用；确无对应算子时才新增一个算子（而不是新增一个 bridge）

---

## 五-补、接线组配置：`configs/wiring/wiring_groups.yaml`（v2.3 新增）

> **核心洞察**：`cognitive_matrix_assembly.yaml` 已用「16 脑区功能系统 + 8 任务模式激活组 + 3 通用算子」实现零硬编码接线。本机制把这套成功范式推广到全项目 341 个重复接线。

### 5.1 两级分组（对比全脑认知意识模型）

| 维度 | 全脑认知模型 | 接线组配置 wiring_groups.yaml |
|------|------------|------------------------------|
| 横向分组 | 16 脑区功能系统 | **功能组** functional_groups（7 组，按业务能力） |
| 纵向复用 | role: encoder/fusion/... | **模块组** module_groups（5 组，按连接类型） |
| 激活/接线声明 | task_modes（primary/secondary/...） | **wiring_rules**（source→target via 算子） |
| 变换逻辑 | encode/fuse/invoke 算子 | 同一套 connectors 算子 |
| 硬编码 | 零（YAML 唯一权威） | 零（新增连接改 YAML，不建文件） |

### 5.2 算子映射表 — 17 连接类型 → 3 类算子

wiring_index.yaml 统计的 17 种连接类型，全部收敛到 connectors 的通用算子：

| 模块组 | 连接类型 | 算子 | 文件数(去重前) |
|--------|---------|------|:---:|
| encoders | encode/decode/project/calibrate | `encode_instances` | ~68 |
| fusers | fusion/align/gate | `fuse_mean`/`fuse_weighted` | ~34 |
| invokers | manager/orchestrator/coordinator/dispatcher/router/bridge/adapter/connector/integration | `invoke_component` | ~209 |
| pipelines | pipeline/bootstrap | `invoke_chain` | ~38 |
| registries | registry/loader/exporter/compat | `invoke_component` | ~62 |

### 5.3 功能组（7 组，对齐 systems_overview 拓扑）

`perception`（感知）→ `knowledge`（知识）→ `cognition`（认知）→ `execution`（执行）/`security`（安全）；`monitoring`（监控）横切观察；`infra`（基础设施）为各组提供加载注册。

### 5.4 配置驱动加载器（保证非硬编码）

```
common/L2_0_tools/connectors/group_loader.py
  WiringGroupLoader
    .load()      读 wiring_groups.yaml
    .validate()  校验规则引用的功能组存在、算子已登记
    .wire(rule_id, source_instances, state)  按规则委托给算子执行接线
```

实测：`validate() ok=True`，7 功能组 / 5 模块组 / 8 接线规则，接线执行成功。

### 5.5 铁律

1. **新增连接 = 在 wiring_groups.yaml 加一条 wiring_rule**，禁止新建 `*_bridge.py`/`*_adapter.py`/`*_integration.py`
2. 变换逻辑只能用 `operator_map` 已登记算子；确无对应算子时，先在 `connectors/ops` 加通用算子再登记
3. 存量 341 个连接文件渐进降解：标记 `@deprecated` → 迁到配置规则 → 删除

### 5.6 消灭进度（2026-07-06 实测）

对"消灭硬编码接线文件"做真实盘点，结论如下：

| 阶段 | 处理 | 数量 |
|------|------|:---:|
| 三才四层迁移期 | 旧路径接线文件（`systems.tiandao.L4_0_engines.*` 等）随迁移消灭 | **224** |
| 本轮精准消灭 | 零引用空壳接线桩（4 个 `return None` 空桩 + 1 空脚本 + 1 DEPRECATED 薄壳） | **6** |
| 当前存量 | 重新扫描 src 的连接命名文件（`extract_all_connections.py`） | **338** |

**本轮消灭的 6 个空壳**：
- `common/L2_0_tools/evolution/continuous/bridge.py`（`get_continuous_bridge()→None`）
- `common/L2_0_tools/infra/integration/coordinator.py`（`get_integration_coordinator()→None`）
- `common/L2_0_tools/language/tts/adapter.py`（`get_tts_adapter()→None` 空桩，与 L4 真实 tts_adapter 无关）
- `common/L2_0_tools/communication/federated/bridge.py`（FederatedBridge 空实现）
- `common/L2_0_tools/tools_top/cspell_manager.py`（空脚本）
- `systems/tiandao/L5_1_system_registry.py`（DEPRECATED 薄壳，已由 registry.py 取代）
- 同步清理：`module_registry.yaml` 的 cspell 登记 + 2 个删空目录

**重要辨析（为何不能盲删 338 个）**：
- 这 338 个是「文件名带连接词（manager/loader/registry/adapter/bridge...）」的文件，**绝大多数是有真实独有逻辑的正当功能模块**（如 checkpoint/manager、tool_registry、config_loader），只是命名被扫描器归类为"连接型"，**不是胶水**。
- 零引用文件中，除已删的 6 个空壳外，其余 ~69 个是**有实体逻辑的孤岛功能**（几百行代码但暂未接线），属「待接线」而非「待消灭」——正确处理是按 wiring_groups.yaml 接线，而非删除。
- 消灭标准：**仅零引用 + 空壳/薄壳/DEPRECATED** 才删；有独有逻辑一律先下沉/接线，禁止误删。

### 5.7 孤儿接线文件收纳（2026-07-06）

对"有独有逻辑但零引用"的孤岛接线文件，采用**收纳隔离**而非删除（可逆，便于复查）。

**四重精确审计**（区别于粗糙文本匹配，杜绝误判）：
1. AST 反向依赖图 — 精确解析 `import` / `from...import`，统计真实导入者
2. 配置 class_path 引用 — 扫描 configs（排除 wiring/connection_graph 等扫描产物）
3. src 字符串动态加载 — 捕获 `import_hook.py` 类的 importlib 字符串映射
4. 旧别名路径 — 检查 `tiandao.*` / `systems.tiandao.*` 残留引用

**关键排除案例**：`numpy_adapter.py` / `torch_adapter.py` 虽无 AST 导入者，但被 [import_hook.py](../../src/common/L0_0_adapters/external/import_hook.py) 以字符串 + importlib 动态加载（numpy/torch 缺失时回退），**正确保护、不收纳**。

**已收纳 5 个真孤儿文件** → `过期硬编码接线文件统一收纳/`（保留 src 相对路径，可原样还原）：

| 原路径(src/) | 类型 | 行数 |
|------|------|:---:|
| `common/L0_0_adapters/hardware/registry.py` | registry | 484 |
| `common/L1_0_definitions/types/research/liquid/_bridge.py` | bridge | 294 |
| `common/L1_0_definitions/types/language/chinese/multimodal/aligner.py` | align | 169 |
| `common/L1_0_definitions/types/research/shannon/agent_registry.py` | registry | 130 |
| `common/L1_0_definitions/types/render/pipeline_types.py` | pipeline | 88 |

> 收纳后 `verify_integration.py` → ALL CHECKS PASSED；清单与还原方法见收纳目录 `MANIFEST.md`。

**收纳→回归（2026-07-07 更新）**：经进一步评估，5 个孤儿文件全部具备修复可行性，已按依赖优先原则**逐一修复并回归**主代码库，配套新增 4 个子依赖，全量注册到中央接线配置：

| 收纳文件 | 回归位置 | 补齐的子依赖 | 主键类 |
|---------|---------|-------------|-------|
| `hardware/registry.py` | `common/L0_0_adapters/hardware/registry.py` | `configs/hardware_registry.yaml`（配置文件） | HardwareRegistry |
| `render/pipeline_types.py` | `common/L1_0_definitions/types/render/pipeline_types.py` | 无外部依赖 | RationalTimestep |
| `shannon/agent_registry.py` | `common/L1_0_definitions/types/research/shannon/agent_registry.py` | 无外部依赖 | AgentRegistry |
| `liquid/_bridge.py` | `common/L1_0_definitions/types/research/liquid/_bridge.py` | 新建 `_neuron.py` + `_topology.py` 子依赖 | LiquidNeuralBridge |
| `chinese/multimodal/aligner.py` | `common/L1_0_definitions/types/language/chinese/multimodal/aligner.py` | 新建 `L4_0_engines/cognitive/wave_monitor.py` + `L5_0_core/prototype_convergence.py` 存根 | ChineseMultimodalAligner |

**回归后中央接线注册（`configs/modules/fixed_modules.yaml` 新增 9 个模块）**：
- `hardware_registry`（L0 硬件层，YAML 驱动，无硬编码）
- `pipeline_types`（L1 类型，确定性渲染类型）
- `shannon_agent_registry`（L1 类型，声明式 DAG 推导）
- `liquid_neural_bridge` / `liquid_neuron` / `liquid_topology`（LTC 神经元三件套）
- `chinese_multimodal_aligner`（中文四模态对齐）
- `wave_monitor`（认知波状态监测存根）
- `prototype_convergence`（原型收敛追踪存根）

**验收指标（回归后重新扫描）**：

| 指标 | 收纳前 | 收纳中 | **回归后（2026-07-07）** |
|------|:-----:|:-----:|:----------------------:|
| 孤儿接线文件（有独有逻辑但零引用） | ~69 | 收纳 5 | **回归 5，收纳目录空** |
| fixed_modules.yaml 注册模块数 | 10 | 10 | **19** |
| shell_resolution.yaml 衍射条目 | 20 | 26 | **26** + `shell_resolution_modules.yaml` 26 空壳模块 |
| parameter_pass.yaml 参数定义 | — | — | **+10 修复模块** |
| `_system_mount.yaml` 修复模块集成阶段 | — | — | **✅ 新增（含 8 初始化步骤）** |
| 集成验证 | ALL PASSED | ALL PASSED | **10/10 C4 systems OK** |

**结论**：收纳目录不再作为"永久隔离区"，而是"过渡工作区"——审计→隔离→评估→回归/删除。当前 5 个收纳文件全部走完"回归"路径，收纳目录已清空。

### 5.8 连接文件双轨分类治理（2026-07-06）

对收纳文件的内部构成剖析发现：连接命名文件本质是**两种截然不同**的东西，必须分轨处理。

| 类型 | 本质 | 治理方向 | 数量(实测) |
|------|------|---------|:---:|
| **A 连接型** | import 多个算法组件做接线/编排/融合（如 `evolution/integration.py` 连 23 个组件） | 接线提取 → `wiring_groups.yaml` 规则 → 接入中央接线图 | 156 |
| **B 自包含型** | 不连接外部算法，是类型/数据结构/自成一体实现（如 `render/pipeline_types.py` 纯 dataclass） | 金字塔下沉 → 复用类型/函数 → common 共享 | 157 |
| ? 待研判 | 判据边界 | 人工核对 | 16 |

**自动分类器**：`scripts/classify_wiring_ab.py`（AST 打分，输出 `configs/wiring/ab_classification.json`）。
**完整方案**：详见 [WIRING_AB_DUAL_TRACK_OPTIMIZATION.md](./WIRING_AB_DUAL_TRACK_OPTIMIZATION.md) — A/B 双轨流程 + 长效自动化门禁。

> 一句话：**A 是"把几个算法接起来的模块"→ 走接线图；B 是"一个模块装了各种自己的东西"→ 走下沉库**。

### 5.9 旧路径衍射系统收敛（2026-07-06）

**问题**：重构过程中产生的旧路径（重命名残留、嵌套目录名称、反向重导出）散落在代码各处，每次都是手工逐个修文件，导致"路径兼容"反复发生。

**根因**：系统已有完整的衍射基础设施，但未充分使用：
- [shell_resolution.yaml](../../configs/shell_resolution.yaml) — 空壳→真实实现衍射（ShellResolutionManager 消费）
- [file_migration.yaml](../../configs/system_migration/file_migration.yaml) — 旧路径→新路径（MigrationResolver 消费）
- [module_registry.yaml](../../configs/module_registry.yaml) — 模块 ID 注册（ModuleIDPathFinder 消费）

**本轮整改**：将散落的旧路径收敛为配置，用衍射系统承载，而不是每次手工修文件。

**已注册的旧路径衍射（shell_resolution.yaml 新增 7 条）**：

| 组 | 旧路径 | 真实路径 | 原因 |
|---|--------|---------|------|
| L1→L3 | `L1.core_types` | `L3.base.world.model` | 反向重导出（待调用方迁移后删壳） |
| 文件重命名 | `llama.llama_integration` | `llama.integration` | 旧文件名残留 |
| 嵌套名称 | `shannon.shannon.agent_registry` | `shannon.agent_registry` | 子目录名与模块前缀重复 |
| 嵌套名称 | `shannon.shannon.checkpoint.manager` | `shannon.checkpoint.manager` | 同上 |
| 嵌套名称 | `shannon.shannon.error.classifier` | `shannon.error.classifier` | 同上 |
| 嵌套名称 | `shannon.shannon.output.validator` | `shannon.output.validator` | 同上 |
| 嵌套名称 | `shannon.shannon.workflow.container` | `shannon.workflow.container` | 同上 |

**附带修复**：shannon 子包 7 个文件中 **12 处断链 import**（`.shannon.shannon_*` → 实际同级 `.submodule` / `common.L4.*`）。

**衍射系统总览**：`shell_resolution.yaml` 条目从 20 → **26**（+7），衍射率 **1.0**。

**结论**：以后任何重构改名产生的旧路径，应先注册进 `shell_resolution.yaml` 而非手工修代码。手工修复源文件的 import 语句是和"注册进衍射"并行的事——前者保证代码能跑，后者保证系统有记录可查可追溯。

### 5.10 文件迁移 auto_rules 批量收敛（2026-07-06）

**问题**：`name_migration_map.json` 报告 `lost: 786` 条失效引用 + `migratable: 380` 条可迁移引用，全是 YAML 配置文件中指向旧命名空间的残留路径。

**根因**：[file_migration.yaml](../../configs/system_migration/file_migration.yaml) 的 `auto_rules` 只覆盖了 `tiandao.L4/L5 → systems` 前缀，**缺了 `tiandao.L1/L2/L3 → common` 的映射**。导致 YAML 配置中大量 `tiandao.L2_0_tools.*` / `tiandao.L1_0_definitions.*` / `foundation.L3_0_base.*` 等旧引用无法自动解析。

**修复**：新增 6 条 auto_rules：

| 规则 | 覆盖 |
|------|------|
| `tiandao.L2_0_tools.{rest}` → `common.L2_0_tools.{rest}` | L2 工具层 |
| `tiandao.L3_0_base.{rest}` → `common.L3_0_base.{rest}` | L3 基类层 |
| `tiandao.L1_0_definitions.{rest}` → `common.L1_0_definitions.{rest}` | L1 定义层 |
| `systems.tiandao.core.{rest}` → `common.L5_0_core.{rest}` | core 别名 |
| `systems.tiandao.models.{rest}` → `systems.tiandao.L4_1_models.{rest}` | 模型层标准路径 |
| `foundation.L3_0_base.{rest}` → `common.L3_0_base.{rest}` | 旧 foundation 命名空间 |

**成效**：

| 指标 | 修复前 | 修复后 |
|------|:---:|:---:|
| lost | 786 | 40 |
| migratable_unique（可自动解析） | 302 | 20（282 已覆盖） |
| **lost 覆盖率** | 0% | **95%** |

**剩余 40 条**：指向已物理消失的模块（如 `tianlao`、`embodied_pipeline`、`plugins.*` 等），无规则可映射，需逐个确认后清理 YAML 引用。

**关键区别**：
- 手工修代码 → 每次遇到一个旧路径就改一次，永远改不完
- 注册 auto_rules → 一次性覆盖一个命名空间的所有旧引用，`MigrationResolver` 自动处理未来同类的旧路径

### 5.11 剩余真断链分诊与登记（2026-07-06）

上轮 auto_rules 覆盖后剩 40 条无法自动解析。逐条**物理核实**（`Get-ChildItem -Recurse`）后分两类处理：

**① 可衍射（模块真实存在，仅路径拼写变化）→ 注册 modules 映射**

7 个 research 引擎：文件名规律是 `<name>_engine.py → engine.py`（如 `mythos.mythos_engine → mythos.engine`、`odysseus.odysseus_infra → odysseus.infra`）。已加入 `file_migration.yaml` 的 `modules` 段。→ 剩余 40 降到 33。

**② 真消失（目录/文件物理不存在）→ 登记失效清单**

剩余 33 条经核实目标模块**确实不在代码库**，登记到 [report_lost_modules.yaml](../../configs/system_migration/report_lost_modules.yaml)（v1.0→v1.1，6→13 条）：

| 类别 | 数量 | 处置 |
|------|:---:|------|
| `plugins.*`（整个目录不存在） | 9 | 清理 plugins.yaml 或按需重建 |
| `L3_0_base.core.*`（无 core 子目录） | 5 | 清理 dynamic_imports.yaml |
| `perception.touch.touch_encoder` | 3 | 确认触觉感知覆盖 |
| `neural.subspace/learning`、`snn.spike` | 4 | 确认并入神经主模块 |
| `services.*`（三个服务） | 3 | 清理 module_registry.yaml |
| `tianlao.*`、L5_0_core 具身类等 | 9 | 已在册/清理 |

**最终成效**：

| 指标 | 起点 | 终点 |
|------|:---:|:---:|
| lost 可自动解析 | 0 | 753 (**95%**) |
| 真断链（登记失效清单） | 未记录 | 33（全登记） |
| shell_resolution 衍射条目 | 20 | 26 |
| file_migration auto_rules | 8 | 14 |
| file_migration modules | — | +7 research |

**分诊原则**：旧路径 = ①改名可衍射（走 file_migration）+ ②真消失（登记 report_lost_modules，等决策重建或清理）。**不硬造指向空气的衍射映射**。

---

## 六、与金字塔下沉、三才四层的关系（同一收敛方向）

```
金字塔下沉：把算法零件下沉到 common 底座（造件，上窄下宽）
三才迁移：  把模型从 common/tiandao 抽进 whole_brain（魂独立表达）
连接治理：  把连接从"写死的文件"降解为"配置边 + 通用算子"（去胶水）
        └──────────────┬──────────────┘
                  三者是同一件事的三面：
        零件下沉 → 成品独立 → 连接数据化 → 重复消失、构造图清晰、可对齐人脑
```

- **下沉**解决"零件散落、倒三角"
- **迁移**解决"模型表达不出来"
- **连接治理**解决"胶水文件爆炸、异名同实"

三者共同把项目从"4389 类的单体泥球"收敛为"少量通用零件 + 一张可读的构造图 + 一份配置走线"。

### 6.2 旧名称验收联动（v2.0 新增）

任何连接治理操作只要改了文件名/模块名/路径，必须同步执行旧名称验收：

```
改名/迁移操作
    │
    ├─ 1. 更新代码中所有硬编码引用
    ├─ 2. 更新 __init__.py 懒加载/重导出路径
    ├─ 3. 更新 configs/wiring/name_migration_map.json（旧名→新名）
    ├─ 4. 更新 configs/ 下所有 YAML 配置中的旧路径
    ├─ 5. 更新 docs/ 中所有文档引用
    └─ 6. 运行 python scripts/verify_integration.py
```

**name_migration_map.json 必填字段**：

```json
{
  "yaml": "触发改名的配置文件或文档",
  "line": 1,
  "old": "旧模块路径（如 whole_brain.assembler.brain_registry）",
  "new": "新模块路径（如 whole_brain.assembler.registry）",
  "class": null,
  "ambiguous": false
}
```

**验收标准**：

| 检查项 | 通过标准 |
|--------|---------|
| 旧名残留 | `Grep` 全仓无 `brain_registry` / `dynamic_brain_assembler` 硬编码引用（除迁移记录外） |
| 新名可用 | `python -c "from whole_brain.assembler import ..."` 成功 |
| 迁移记录 | `name_migration_map.json` 包含新旧映射 |
| 全链路 | `python scripts/verify_integration.py` ALL CHECKS PASSED |

**已完成的旧名称验收案例**：

| 旧名 | 新名 | 状态 |
|------|------|------|
| `whole_brain.assembler.brain_registry` | `whole_brain.assembler.registry` | ✅ 已验收 |
| `whole_brain.assembler.dynamic_brain_assembler` | `whole_brain.assembler.dynamic` | ✅ 已验收 |

**大规模系统层迁移验收案例（v2.2）**：

| 旧路径 | 新路径 | 子域数量 | 状态 |
|--------|--------|---------|------|
| `systems.tiandao.L4_0_engines` | `common.L4_0_engines` | 16 | ✅ 已验收 |
| `systems.tiandao.L4_1_models` | `common.L4_1_models` | 11 | ✅ 已验收 |
| `systems.tiandao.L5_0_core` | `common.L5_0_core` | 10 | ✅ 已验收 |
| `systems.tiandao.L5_1_system` | `common.L5_1_system` | 6 | ✅ 已验收 |
| `systems.tiandao.L5_2_services` | `common.L5_2_services` | 80+ | ✅ 已验收 |

**迁移验证标准**：
- tiandao 原目录仅保留 `__init__.py` 薄壳重导出层
- 所有文件内部 import 路径已更新为 `common.xxx`
- `name_migration_map.json` 已新增 5 条层级迁移记录
- `python scripts/verify_integration.py` ALL CHECKS PASSED

---

## 七、验收指标

| 指标 | 现状 | 目标趋势 |
|------|:----:|:--------:|
| 连接型文件占比 | 7.1% | 持续下降 |
| 连接型类占比 | 6.9% | 持续下降 |
| 同名类(≥2 处) | 610 | 持续下降 |
| 概念变体/异名同实族 | 200+/15+ | 收敛到少量通用算子 |
| 通用连接算子数 | 3（encode/fuse/invoke） | ~5 类，集中 |
| 硬编码阶段连接(`_run_*_stage`) | 已降解为通用算子调用 | 完全配置化 |
| 构造图 vs 人脑图差异 | 未测量 | 趋零 |
| 编译健康 / 全链路 | 2948 文件 0 错误 / brain=69 | 全程不退化 |
| **系统层迁移完成度** | **5/5 (L4_0~L5_2)** | **100%** |
| **薄壳重导出兼容性** | **已建立，全量覆盖** | **持续维护** |
| **中央接线注册模块数（fixed_modules.yaml）** | **19（+9 收纳回归）** | **持续汇聚** |
| **空壳衍射条目 (shell_resolution.yaml)** | **26 + 26（modules）** | **稳定** |
| **参数传递定义 (parameter_pass.yaml)** | **+10 修复模块** | **持续汇聚** |
| **孤儿接线收纳目录状态** | **已清空（5→0 回归）** | **保持 0** |
| **C4 系统集成验证** | **10/10 OK** | **全程 100%** |
| **薄胶水文件识别数** | **79** | 持续治理 |
| **集成配置化完成数** | **47+**（evolution/introspect/meme/claw/shannon/codegraph/opencli/health/integrated_modules/unified_trainer/retrieval/optimization/core_models/protocol/vision_subpixel/kg_builder/wave_monitor/worldview_constructor/chinese_multimodal/omni_pipeline/auto_register/weight_export/kg_verify/tiangong/pretrained_seed/self_evolving/knowledge_stream/optimization_core/cognitive_retrieval/cognitive_protocol/turboquant/model_fusion/external_teacher/mcp_protocol/cognitive_integrator/permission_system/hybrid_retriever/semantic_bridge/subpixel_registration + micro/llama/mano/streaming/api_kb） | 持续增加 |
| **接线规则数** | **73+**（P0/P1/P2 bootstrap + DBA + 集成连接 + 训练管道 + 检索/优化/核心模型 + 协议/视觉/KG/波值监控 + 世界观/中文多模态 + OmniPipeline/自动注册/真实工具 + 权重导出/KG验证 + 天工/种子注入 + 自演化编排 + 知识流/优化核心 + 认知检索/协议 + TurboQuant/ModelFusion/ExternalTeacher/MCP协议/认知集成器/权限系统/混合检索/语义桥接/亚像元配准 + micro/llama/mano/streaming/api_kb规则） | 持续增加 |
| **配置分片文件数** | **11**（wiring_rules/wiring_integrations/wiring_groups 等） | 按需扩展 |

---

## 八、执行路线（后续每步先出方案、批准再动代码）

> 本文档只立机制。落地时每个阶段都按"小步试点 + 每步验证 + 可回滚"推进，验证基线始终为 `编译 0 错误` + `brain=69 regions=70`。

1. **P1 连接普查**：写 `scripts/scan_connections.py`，产出 `connection_inventory.md` + `connection_graph.json`（只读，零风险）
2. **P2 走线成图**：生成 `MODEL_CONSTRUCTION_GRAPH.md`（只读文档）
3. **P3 匹配人脑**：输出差异清单（多余/缺失/错向边）
4. **P4 建通用算子骨架**：`common/L2_0_tools/connectors/`（新增，不动存量）
5. **P5 装配器加 `connections` 段**：布线器与 elif 链并存，灰度切换
6. **P6 试点降解**：挑 2~3 个 bridge（如 CalibrationBridge）降解为"配置边+算子"，验证闭环
7. **P7 批量降解**：按构造图逐条接线，同步删冗余 bridge，持续回写本文档指标

---

## 九、与现有文档的联动

- 每完成一次连接降解 → 更新本文档 §七 指标表 + `MODEL_CONSTRUCTION_GRAPH.md`
- 通用算子抽取 → 回写 [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) 的"异名同实族"清单
- 模型入驻 whole_brain → 与 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) 的 Phase A-E 对齐
- 构造图与人脑差异修正 → 回写 [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md)
