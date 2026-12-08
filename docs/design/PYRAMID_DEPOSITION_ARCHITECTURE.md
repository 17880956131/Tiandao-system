# 金字塔沉积架构方案

> **版本**: v3.3
> **生效日期**: 2026-07-07
> **状态**: 🔴 强制执行
> **关联文档**: [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md) | [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) | [SYSTEM_TREE_ARCHITECTURE.md](./SYSTEM_TREE_ARCHITECTURE.md) | [NEW_MODULE_COMPONENT_GUIDELINES.md](./NEW_MODULE_COMPONENT_GUIDELINES.md) — 新建模块/组件判断流程与检查清单

---

## 零、核心问题诊断

### 0.0 适用范围扩展（v3.0 — 三才四层架构）

> ⚠️ **v3.0 重大变更**：金字塔沉积从"tiandao 内部七层"扩展为"三包四层"。详见 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md)。
>
> ⚠️ **命名落地说明**：共享根包原设计名为 `foundation/`，实际落地采用 **`common/`**（更中性、避免与 `L3_0_base` 基类层混淆）。下文所有 `foundation/` 均已实现为 `src/common/`。

**三包四层架构**：

```
src/
├── common/              ← 共享根包（金字塔最底层，所有积木）
│   ├── L0_0_adapters/    L0 硬件适配
│   ├── L1_0_definitions/ L1 类型常量
│   ├── L2_0_tools/       L2 工具
│   ├── L3_0_base/        L3 基类
│   └── L4_0_engines/     L4 通用组件
│
├── whole_brain/         ← 模型包（配置组装，不造零件）
│   ├── core/             认知矩阵核心
│   ├── hilbert/          希尔伯特意识空间
│   ├── quantum/          量子认知系统
│   ├── assembly/         全脑动态组装
│   ├── consciousness/    意识涌现层
│   └── interfaces/       标准接口
│
├── systems/tiandao/     ← 系统包（调度运行）
│   ├── engines/          引擎
│   ├── system/           系统入口
│   └── services/         对外服务
│
└── systems/[11个子系统] ← 业务系统层
```

**金字塔沉积在三包中的体现**：

| 包 | 金字塔角色 | 沉积方向 |
|----|----------|---------|
| common/ | 金字塔底座 | 所有通用代码向下沉积到这里 |
| whole_brain/ | 金字塔中部 | 模型架构按脑区沉积，组件从 common 引用 |
| systems/tiandao/ | 金字塔上部 | 系统代码按功能沉积，不夹带模型组件 |

**关键规则**：
- 通用组件（SNN/注意力/编码器等）→ 沉积到 common/L4_0_engines/
- 模型架构（矩阵/希尔伯特/量子等）→ 保留在 whole_brain/
- 系统服务（API/调度/IO等）→ 保留在 systems/tiandao/
- **whole_brain 不造零件，只从 common 引用组件做配置组装**

### 0.1 现状：金字塔只有表面，内部没有沉积

当前项目有七层架构（L0~L6）的**表面框架**，但每一层内部是**平铺**的，没有按照"基类在上、子类在下、变体向下沉积"的原则组织。

### 0.2 七层文件分布 — 当前 vs 目标

**当前（v2.0 — (x,y) 坐标架构，中间膨胀，下沉进行中）**：

```
L6 业务层        ██░░░░░░░░░░░░░░░░░░   11 C4 系统（src/tianwang 等）
L5 (5,0) core    ████████████░░░░░░░░   286 文件
   (5,1) system  █░░░░░░░░░░░░░░░░░░    21 文件
   (5,2) services░░░░░░░░░░░░░░░░░░░░     0 文件
L4 (4,0) engines ██████████████████░░   612 文件
   (4,1) models  ██████████░░░░░░░░░░   368 文件
L3 (3,0) foundation ██████████░░░░░░░░   170 文件
L2 (2,0) tools   ██████████████░░░░░░   271 文件
L1 (1,0) definitions ████████░░░░░░░░   127 文件
L0 (0,0) adapters ██░░░░░░░░░░░░░░░░░░    17 文件
TOTAL: ~1872 文件
```

**问题**：L4 层（engines + models）仍最胖，大量类型/工具/基类需要继续下沉到 L1/L2/L3。L5 层有三个平级模块（core/system/services），需要进一步整合。

**目标（真金字塔 — 上窄下宽，(x,y) 坐标扩展）**：

```
L6 业务层        ██░░░░░░░░░░░░░░░░░░   11 系统, 少量入口文件
L5 应用层        ████░░░░░░░░░░░░░░░░   系统入口/编排器（(5,*) 共 2~3 个模块）
L4 模块层        ████████████░░░░░░░░   具体实现（变薄，因拆分下沉）
L3 基类层        ██████████████████░░   基类增多（提炼上来）
L2 工具层        ████████████████████  工具函数增多（共享下沉）
L1 定义层        ████████████████████  类型/常量/枚举最多（最宽底座）
L0 外部依赖      —                    pip 包
```

### 0.2.1 (x,y) 坐标命名规范

**目录命名格式**：`L{x}_{y}_{name}`

- **x**: 层级深度（0~6），对应七层架构
- **y**: 层内模块序号（0~N），同一层可有多个平级模块
- **name**: 模块功能名

**示例**：

| 目录名 | 坐标 | 层级 | 说明 |
|--------|------|------|------|
| `L0_0_adapters/` | (0,0) | L0 适配层 | 硬件/外部适配 |
| `L1_0_definitions/` | (1,0) | L1 定义层 | 类型/常量/枚举 |
| `L2_0_tools/` | (2,0) | L2 工具层 | 工具函数 |
| `L3_0_base/` | (3,0) | L3 基类层 | 抽象基类 |
| `L4_0_engines/` | (4,0) | L4 模块层 | 引擎实现 |
| `L4_1_models/` | (4,1) | L4 模块层 | 模型实现 |
| `L5_0_core/` | (5,0) | L5 应用层 | 核心编排 |
| `L5_1_system/` | (5,1) | L5 应用层 | 系统管理 |
| `L5_2_services/` | (5,2) | L5 应用层 | 服务接口 |

**依赖规则**：只能向下依赖（x 值减小），同层（x 相同）模块间不允许互相依赖，除非显式声明在配置中。

### 0.3 金字塔形态法则

**真金字塔是上窄下宽的文件夹树，不是中间膨胀的直筒。**

1. **越往下，文件越多、目录越多**：L1 定义层应该是最宽的底座，L2/L3 次之
2. **L4 不应该是最胖的**：L4 是模块层，应该只放业务实现，不该塞基础类型/工具函数/基类
3. **拆分方向是向下**：L4 的"压扁目录路径"拆开后，基础类型→L1，工具函数→L2，基类→L3
4. **横向也要沉积**：每一层内部也要金字塔——基类在上、变体在下、桥接在旁

**判断标准**：

| 检查项 | 当前 | 目标 |
|--------|------|------|
| L4 是否最胖 | ✅ 1050 文件 | ❌ 应该 L1 最胖 |
| L1 是否最宽底座 | ❌ 45 文件 | ✅ 应该最多 |
| 文件名 ≤ 2 词 | ❌ 52.7% 是 3+词 | ✅ ≤ 20% |
| 目录表达归属 | ❌ 下划线当目录用 | ✅ 目录就是目录 |

### 0.4 拆分终态 — 文件名 = 内容

**拆分到最后，文件名要和内容一一对应：文件名说什么，文件里就只有什么。**

#### 终态文件规格

| 层级 | 每文件内容 | 行数 | 文件名长度 |
|------|-----------|------|-----------|
| L1 定义层 | 1个枚举/常量/数据类 | 10-50行 | 1-2词 |
| L2 工具层 | 1组相关工具函数 | 20-100行 | 1-2词 |
| L3 基类层 | 1个基类（抽象方法+默认实现） | 20-100行 | 1词（base.py） |
| L4 实现层 | 1个实现类（继承基类，只写差异化） | 50-300行 | 1-2词 |

#### 拆分法则

```
一个长文件名文件（N个类，M行）
  ↓ 拆分
  ├── 数据类/枚举 → L1 L1_0_definitions/（文件名 = 枚举名）
  ├── 基类 → L3 L3_0_base/（文件名 = base.py 或 基类名）
  └── 实现类 → L4 L4_0_engines/（每个类一个文件，文件名 = 类的功能名）
```

#### 拆分后的文件内容（L4 最底层）

```python
# L4 L4_0_engines/security/instance.py（~120行）
# 文件名 = instance → 内容 = CognitiveInstance 类

from common.L3_0_base import BaseSecurityModule  # L3 基类

class CognitiveInstance(BaseSecurityModule):
    """认知实例 — 继承基类，只写差异化逻辑"""
    
    def __init__(self, config):
        super().__init__(config)
        self._instance_id = ...
    
    def deploy(self, context):
        # 只写 CognitiveInstance 独有的部署逻辑
        ...
    
    def step(self, perception):
        # 只写 CognitiveInstance 独有的步进逻辑
        ...
```

**关键**：文件里不再堆砌不相关的类。文件名说"instance"，里面就只有 CognitiveInstance 一个类。

```
错误模式（平铺式）：
cognitive/
├── cognitive_matrix_feature_extraction.py
├── cognitive_matrix_frequency_features.py
├── cognitive_matrix_hallucination_detection.py
├── cognitive_matrix_initialization.py
├── cognitive_matrix_knowledge_queries.py
├── cognitive_matrix_model_interaction.py
├── cognitive_matrix_multimodal_loop.py
├── cognitive_matrix_orchestrator.py
├── cognitive_matrix_processing_mode.py
├── cognitive_matrix_representation_fusion.py
├── cognitive_matrix_spatio_temporal_processing.py
├── cognitive_matrix_unified.py
├── cognitive_matrix_wave_processing.py
├── ... 200+ 个文件平铺
└── 全部堆在一个目录里
```

**结果**：
- 同一个概念（cognitive_matrix）拆成 13 个文件
- 46 个 bridge 文件、49 个 integration 文件、46 个 core 文件
- 文件总数 1733，其中 49.8% 是 2+ 词组合命名
- 找一个功能要翻几百个文件
- 新人完全无法理解项目结构

---

## 一、金字塔沉积原则

### 1.1 核心思想

```
金字塔沉积法则：
    基类在上，子类在下
    抽象在上，具体在下
    接口在上，实现在下
    通用在上，专在下
    越往下，文件越多，粒度越细
```

### 1.2 三层沉积结构（每个模块内部）

```
module/                     ← 模块根目录（L1：抽象层）
├── base.py                 ← 基类 / 接口（1个文件）
├── types.py                ← 类型定义（可选）
├── registry.py             ← 注册表 / 工厂（可选）
├── variants/               ← 变体实现（L2：实现层）
│   ├── variant_a.py
│   ├── variant_b.py
│   └── variant_c.py
├── integrations/           ← 集成 / 桥接（L2：连接层）
│   ├── with_module_x.py
│   └── with_module_y.py
└── internal/               ← 内部工具（L3：工具层）
    ├── helpers.py
    └── utils.py
```

### 1.3 深层沉积（超过 3 个变体时）

如果变体数量超过 5 个，或变体本身还有子类，继续向下沉积：

```
module/
├── base.py
├── types.py
└── variants/
    ├── category_a/         ← 变体分类（L2）
    │   ├── base_a.py       ← A类基类
    │   ├── impl_a1.py      ← A1实现
    │   └── impl_a2.py      ← A2实现
    ├── category_b/         ← 变体分类（L2）
    │   ├── base_b.py       ← B类基类
    │   └── impl_b1.py      ← B1实现
    └── ...
```

---

## 二、命名规范

### 2.1 核心原则：文件名简短，目录表达归属

**下划线不是目录分隔符——目录才是。当文件名超过 2 个词时，它不是文件名，它是被压扁的目录路径。**

```
文件名 = 压扁的目录路径（错误）
─────────────────────────────────────────────────────
cognitive_wave_monitor_analyzer.py  ← 4个词，这是目录路径
  → wave_monitor/analyzer.py        文件名只说职责：analyzer

language_consciousness_alignment.py ← 3个词，这是目录路径
  → language/consciousness/alignment.py

unified_perception_space_spatial.py ← 4个词
  → perception_space/spatial.py

trainable_consciousness_bridge.py   ← 3个词
  → consciousness/bridge/trainable.py
```

### 2.2 文件名命名原则

| 原则 | 说明 | 反例 |
|------|------|------|
| **文件名 ≤ 2 词** | 超过 2 个词就拆成目录 | `cognitive_wave_monitor_analyzer.py` ❌ |
| **下划线 ≠ 目录** | 下划线连接同文件内的词，不表达层级 | `a_b_c_d.py` 是把 `a/b/c.py` 压扁 ❌ |
| **目录表达归属** | 文件名不需要重复目录路径 | `cognitive/cognitive_matrix.py` ❌ |
| **基类用 base** | 基类文件统一叫 base.py | `base_attention.py` ❌ |
| **桥接用 with_** | 桥接文件用 `with_<other>.py` | `visual_cognitive_bridge.py` ❌ |
| **目录名 ≤ 2 词** | `modules` 后缀冗余 | `core_modules/` ❌ → `core/` |

### 2.3 文件名词数判断标准

| 文件名词数 | 判断 | 操作 |
|-----------|------|------|
| 1 个词 | ✅ 正确 | 不用改 |
| 2 个词 | ✅ 可接受 | 不用改 |
| 3 个词 | ⚠️ 需拆分 | 第一个词或前两个词 → 目录名 |
| 4+ 个词 | 🔴 必须拆分 | 拆成 2-3 级目录 |

### 2.4 命名示例

```
错误命名 → 正确命名
─────────────────────────────────
cognitive/cognitive_matrix.py
→ cognitive/matrix/base.py

cognitive/cognitive_matrix_feature_extraction.py
→ cognitive/matrix/variants/feature_extraction.py

cognitive/core_modules/cognitive_wave_monitor_analyzer.py
→ cognitive/wave_monitor/analyzer.py

cognitive/core_modules/language_consciousness_alignment.py
→ cognitive/language/consciousness/alignment.py

cognitive/core_modules/unified_perception_space_spatial.py
→ cognitive/perception_space/spatial.py

cognitive/core_modules/trainable_consciousness_bridge.py
→ cognitive/consciousness/bridge/trainable.py

cognitive/core_modules/physical_key_security.py
→ cognitive/security/physical_key.py

cognitive/visual_cognitive_bridge.py
→ cognitive/integrations/with_visual.py

cognitive/cognitive_integrator.py
→ cognitive/integrator.py（如果只有一个）
→ cognitive/integration/unified.py（如果有多个）
```

### 2.5 双名称文件拆分规则

**什么是双名称文件？** 文件名由"修饰词+概念词"组成，用下划线连接，实际上是用文件名压扁了目录层级。

**三种双名称模式**：

| 模式 | 结构 | 示例 | 问题 |
|------|------|------|------|
| **变体+概念** | `{variant}_{concept}.py` | `simulated_backend.py` | 应为 `backend/variants/simulated.py` |
| **目录名+概念** | `{dirname}_{concept}.py` | `hardware_registry.py` | 目录名已知，文件名冗余 |
| **概念+子概念** | `{concept}_{subconcept}.py` | `camera_config.py` | 应为 `camera/config.py` |

**拆分规则**：

```
双名称文件 = 被压扁的目录路径

simulated_backend.py
  → simulated 是变体，backend 是概念
  → 拆为：backend/variants/simulated.py

hardware_registry.py
  → hardware 是目录名（已知），registry 是概念
  → 拆为：hardware/registry.py（去掉目录前缀）

camera_config.py
  → camera 是概念，config 是子概念
  → 拆为：camera/config.py
```

**拆分对照表**：

| 双名称文件 | 拆分后 | 拆分类型 |
|-----------|--------|---------|
| `simulated_backend.py` | `backend/variants/simulated.py` | 变体+概念 |
| `adb_backend.py` | `backend/variants/adb.py` | 变体+概念 |
| `hdc_backend.py` | `backend/variants/hdc.py` | 变体+概念 |
| `physical_backend.py` | `backend/variants/physical.py` | 变体+概念 |
| `hardware_registry.py` | `hardware/registry.py` | 目录名+概念 |
| `camera_config.py` | `camera/config.py` | 概念+子概念 |
| `weight_manager.py` | `weights/manager.py` | 概念+子概念 |
| `weight_loader.py` | `weights/loader.py` | 概念+子概念 |
| `model_bridge.py` | `model/integrations/bridge.py` | 概念+子概念 |
| `init_sorter.py` | `initializer/sorter.py` | 概念+子概念 |
| `snn_processor.py` | `snn/processor.py` | 概念+子概念 |
| `attention_mechanism.py` | `attention/mechanism.py` | 概念+子概念 |

**同一目录下多个双名称文件的沉积**：

当同一目录下出现多个双名称文件，且共享同一个概念前缀或后缀时，必须创建子目录沉积：

```
❌ 平铺式（双名称泛滥）：
hardware/
├── simulated_backend.py
├── adb_backend.py
├── hdc_backend.py
├── physical_backend.py
├── hardware_registry.py
├── camera_config.py
└── camera_manager.py

✅ 沉积式（目录表达层级）：
hardware/
├── registry.py                 ← 原 hardware_registry.py
├── backend/                    ← 概念目录
│   ├── base.py                 ← 后端基类
│   └── variants/               ← 后端变体
│       ├── simulated.py
│       ├── adb.py
│       ├── hdc.py
│       └── physical.py
└── camera/                     ← 概念目录
    ├── config.py
    └── manager.py
```

**判断标准**：

| 文件名中的词数 | 判断 | 操作 |
|--------------|------|------|
| 1 词（如 `registry.py`） | ✅ 正确 | 不用改 |
| 2 词（如 `camera_config.py`） | ⚠️ 需评估 | 如果同目录下有同前缀文件 ≥ 2个，拆成子目录 |
| 3+ 词 | 🔴 必须拆分 | 按 2.3 节规则拆成目录 |

**注意**：并非所有双名称文件都必须拆分。如果目录下只有唯一一个双名称文件，且没有同前缀/后缀的兄弟文件，可以保留。拆分的前提是**同概念文件 ≥ 2 个**（沉积触发条件降为 2 个）。

### 2.6 目录命名规范 — 内容决定位置，功能决定名称

**核心原则：目录名说"这是什么功能"，不说"这在架构中的位置"。**

**目录命名三法则**：

| 法则 | 说明 | 正确 | 错误 |
|------|------|------|------|
| **功能名** | 目录名 = 里面文件的功能概念 | `attention/` `security/` `perception/` | `core_modules/` `thin_modules/` ❌ |
| **不重复** | 同一父目录下不出现同名子目录 | 13个 `core_modules/` 互相不知道谁是谁 | ❌ |
| **不冗余** | 目录名不带 `modules`/`core`/`thin` 等层级词 | `core/` ✅ `core_modules/` ❌ | — |

**当前项目的问题**：

```
13个 core_modules/（同层级同名，互相冲突）：
  L4_0_engines/cognitive/core_modules/     ← 认知的核心模块？
  L4_0_engines/desktop/core_modules/       ← 桌面的核心模块？
  L4_0_engines/evolution/core_modules/     ← 进化的核心模块？
  L4_0_engines/infra/core_modules/         ← 基础设施的核心模块？
  L4_0_engines/knowledge/core_modules/     ← 知识的核心模块？
  ...（共13个）

12个 thin_modules/（同上）：
  L4_0_engines/cognitive/thin_modules/     ← 认知的精简模块？
  L4_0_engines/desktop/thin_modules/       ← 桌面的精简模块？
  ...（共12个）
```

**问题根因**：`core_modules` 和 `thin_modules` 是**位置描述**（"这是核心层"），不是**功能描述**（"这是做什么的"）。每个子目录都觉得自己有"核心模块"，就都建了一个 `core_modules/`。

**禁止的目录命名模式**：

| 模式 | 问题 | 正确做法 |
|------|------|---------|
| `core_modules/` | "modules" 冗余 + 13个同名冲突 | 用功能名或取消这层 |
| `thin_modules/` | "thin" 是实现策略不是功能 | 按内容拆功能子目录 |
| `xxx_modules/` | "modules" 后缀永远冗余 | 去掉 `_modules` |
| `core_xxx/` | "core" 前缀冗余 | 去掉 `core_` |
| `inner_xxx/` | "inner" 是位置不是功能 | 用功能名 |
| `main_xxx/` | "main" 是位置不是功能 | 用功能名 |

**正确做法**：

```
错误（位置名）                正确（功能名）
─────────────────────         ─────────────────────
cognitive/core_modules/       cognitive/（直接展开）
cognitive/thin_modules/       cognitive/dream/  consciousness/  healing/
desktop/core_modules/         desktop/browser/  L5_2_services/
safety/core_modules/          safety/protocol/  injection/
```

**判断标准**：问自己"这个目录名换成 `xxx/` 还对吗？"
- `core_modules/` → `core/`？还是对，但 13 个 `core/` 还是冲突 → 说明名字不表达功能
- `attention/` → 只有一个，不冲突 ✅
- 如果换成简短名后会在同层级冲突 → 说明这个名字不表达功能，需要用功能名

---

### 2.7 目录层级冗余禁止规则（v2.2 新增）

**核心问题**：目录嵌套时，子目录名与父目录名产生"概念重复"或"概念重叠"，导致路径语义混乱、误解风险高。

#### 2.7.1 三类违规模式

| 类型 | 模式 | 示例 | 问题根因 |
|------|------|------|---------|
| **R1 双层重复** | `a/a/` | `embodied/embodied/`、`simulation/simulation/`、`environment/environment/`、`world/world/` | 拆分时忘记父目录已是同名概念，机械套用"目录名=概念名" |
| **R2 父子概念重叠** | `a/a_b/` 或 `a/ab_prefix/` | `world/world_model/`、`cognitive/cognitive_matrix/` | 子目录名包含父目录概念词，语义重叠 |
| **R3 多词压扁** | `a_b_c/` (≥3 词) | `unified_world_model_pkg/`、`jepa_world_model/`、`physical_key_security/` | 下划线被当目录分隔符用，压扁了本应是目录层级的路径 |

#### 2.7.2 三条强制规则

**规则 R1：父子目录禁止同名**

```
❌ a/a/x.py            ← 双层重复
✅ a/x.py              ← 直接合并

❌ world/world/model.py
✅ world/model.py

❌ embodied/embodied/learn/loop.py
✅ embodied/learn/loop.py
```

**规则 R2：子目录名禁止包含父目录概念词**

```
❌ world/world_model/         ← 子目录含父目录概念"world"
✅ world/model/               ← 子目录去掉父概念前缀

❌ cognitive/cognitive_matrix/  ← 子目录含父目录概念"cognitive"
✅ cognitive/matrix/            ← 子目录去掉父概念前缀

❌ transformer/transformer_base/  ← 子目录含父目录概念"transformer"
✅ transformer/base/              ← 子目录去掉父概念前缀
```

**规则 R3：目录名 ≤ 2 词**

```
❌ unified_world_model_pkg/    ← 4 词压扁
✅ model/variants/unified/     ← 拆成目录路径

❌ jepa_world_model/           ← 3 词压扁
✅ model/variants/jepa/        ← 拆成目录路径

❌ physical_key_security/      ← 3 词压扁
✅ security/physical_key/      ← 拆成目录路径（功能名+子概念）
```

#### 2.7.3 判定决策树

```
判断一个目录是否违反层级冗余规则？
┌─ 步骤 1：检查双层重复
│  目录路径是否出现 a/a/ 形式（父子同名）？
│  是 → ❌ 违反 R1，合并为 a/
│  否 → 继续
├─ 步骤 2：检查概念重叠
│  子目录名是否以父目录名为前缀？(如 world/world_model)
│  或子目录名是否包含父目录名为子串？(如 transformer/transformer_base)
│  是 → ❌ 违反 R2，子目录去掉父概念前缀
│  否 → 继续
├─ 步骤 3：检查多词压扁
│  目录名按 _ 分割后词数 ≥ 3？
│  是 → ❌ 违反 R3，拆成目录路径
│  否 → ✅ 合规
└─ 例外检查（白名单）
   是否为约定俗成的完整术语（已在 directory-naming.md 登记）？
   是否为 L{x}_{y}_{name} 层级目录？
   是否为 __init__ / __pycache__ 等双下划线目录？
   是 → ✅ 例外允许
```

#### 2.7.4 重构策略

| 类型 | 重构操作 | 引用更新范围 |
|------|---------|------------|
| **R1 双层重复** | `a/a/x.py` → `a/x.py`（直接合并） | 全局替换路径字符串 |
| **R2 父子重叠** | `a/a_b/x.py` → `a/b/x.py`（子改名） | 全局替换路径字符串 |
| **R3 多词压扁** | `a_b_c/x.py` → `a/b/x.py` 或 `a/variants/b.py`（拆目录） | 全局替换路径字符串 |

**重构优先级**：
1. R1（双层重复）— 最严重，纯冗余，零语义损失
2. R3（多词压扁）— 中等，违反 ≤2 词规则
3. R2（父子重叠）— 需评估是否为约定俗成术语（如 `world_model` 可能是完整概念）

#### 2.7.5 例外白名单

以下情况不受本规则约束：

| 例外类型 | 示例 | 原因 |
|---------|------|------|
| **约定俗成术语** | `world_model/`（已在 directory-naming.md 登记） | 完整概念名，非父子重叠 |
| **层级目录** | `L4_0_engines/` | 七层架构坐标命名强制格式 |
| **双下划线目录** | `__pycache__/` | Python 系统目录 |
| **版本嵌套** | `pkg/v1/pkg/` | 不同版本的同名包允许嵌套 |

#### 2.7.6 文件命名整改实践案例（v3.2 新增）

> **核心原则：路径就是身份。目录已表达归属时，文件名只需表达职责。**

**案例背景**：`whole_brain/assembler/` 目录下存在两个文件违反规则 L：

| 原文件名 | 违规类型 | 问题分析 |
|---------|---------|---------|
| `brain_registry.py` | R2（概念重叠） | `brain_` 前缀冗余，目录 `whole_brain/` 已表达归属 |
| `dynamic_brain_assembler.py` | **R3（多词压扁）** | 3词连接：`dynamic`+`brain`+`assembler` |

**整改结果**：

```
整改前                              整改后
─────────────────────               ─────────────────────
whole_brain/assembler/              whole_brain/assembler/
├── brain_registry.py      ❌       ├── registry.py        ✅
├── dynamic_brain_assembler.py ❌    ├── dynamic.py        ✅
```

**命名原则表**：

| 原则 | 说明 | 案例 |
|------|------|------|
| **路径表达归属** | 目录名已说明"这是哪个模块" | `whole_brain/assembler/` → 归属已明确 |
| **文件名表达职责** | 文件名只说"做什么" | `registry.py` = 注册表职责 |
| **≤2词限制** | 文件名最多2词，超过需拆目录 | `dynamic.py` ✓ 1词 |

**整改流程模板**（适用于所有文件重命名）：

```
Step 1: 搜索全仓引用
         ↓ grep "brain_registry|dynamic_brain_assembler"
Step 2: 创建新文件（内容复制，修改内部导入路径）
         ↓
Step 3: 更新 __init__.py 和所有代码文件中的导入路径
         ↓
Step 4: 更新旧名称映射配置（name_migration_map.json）
         ↓
Step 5: 删除旧文件
         ↓
Step 6: 验证导入 + 全链路验证
         ↓ python -c "from whole_brain.assembler import ..."
         ↓ python scripts/verify_integration.py
```

**关键修改点**：

| 文件 | 修改内容 |
|------|---------|
| `dynamic.py` 内部导入 | `from whole_brain.assembler.brain_registry` → `from whole_brain.assembler.registry` |
| `__init__.py` 重导出 | `from .brain_registry import ...` → `from .registry import ...` |
| `modeling/__init__.py` 别名映射 | 懒加载路径全部更新 |
| `name_migration_map.json` | 新增旧名→新名迁移记录（支持旧配置兼容） |

**整改收益**：

- 文件名从 3词压扁 → 1词简洁
- 目录结构从"位置描述" → "功能描述"
- 维护成本降低：找文件靠路径，不靠文件名记忆

---

## 三、沉积结构示例

**白名单登记流程**：
1. 在 `directory-naming.md` 第七节新增条目
2. 注明完整术语 + 不拆分原因
3. 同步更新 `scripts/check_directory_redundancy.py` 的 `WHITELIST`

#### 2.7.6 当前项目违规清单（2026-07-04 基线）

| 路径 | 类型 | 处置建议 |
|------|------|---------|
| `L4_0_engines/world/embodied/embodied/` | R1 | 合并为 `world/embodied/` |
| `L4_0_engines/world/environment/environment/` | R1 | 合并为 `world/environment/` |
| `L4_0_engines/world/simulation/simulation/` | R1 | 合并为 `world/simulation/` |
| `L4_0_engines/world/world/` | R1 | 合并为 `world/`（注意路径冲突） |
| `L4_0_engines/world/world_model/` | R2 | 改为 `world/model/`（或登记白名单） |
| `L1_0_definitions/types/world/world/` | R1 | 合并为 `types/world/` |
| `L1_0_definitions/types/world/world_model/` | R2 | 改为 `types/world/model/` |
| `L1_0_definitions/types/cognitive/unified_world_model_pkg/` | R3 | 拆为 `types/cognitive/world_model/unified/` |
| `L1_0_definitions/types/modeling/models/cognitive/jepa_world_model/` | R3 | 拆为 `types/modeling/models/cognitive/world_model/jepa/` |
| `L4_1_models/cognitive/jepa_world_model/` | R3 | 拆为 `L4_1_models/cognitive/world_model/jepa/` |
| `L4_1_models/cognitive/unified_world_model_pkg/` | R3 | 拆为 `L4_1_models/cognitive/world_model/unified/` |
| `L5_0_core/physical_key_security/` | R3 | 拆为 `L5_0_core/security/physical_key/` |

#### 2.7.7 验证命令

```bash
# 扫描目录层级冗余（R1+R2+R3）
python scripts/check_directory_redundancy.py

# 仅检查双层重复（R1）
python scripts/check_directory_redundancy.py --type R1

# 仅检查父子概念重叠（R2）
python scripts/check_directory_redundancy.py --type R2

# 仅检查多词压扁（R3）
python scripts/check_directory_redundancy.py --type R3

# CI 模式（发现违规退出 1）
python scripts/check_directory_redundancy.py --strict
```

---

## 三、认知模块重组方案（示例）

### 3.1 重组前（200+ 文件平铺）

```
cognitive/
├── 200+ 个.py 文件平铺
└── 几个零散的子目录
```

### 3.2 重组后（金字塔沉积）

```
cognitive/
├── base.py                     ← 认知模块基类
├── types.py                    ← 认知相关类型
├── registry.py                 ← 认知组件注册表
├── matrix/                     ← 认知矩阵（原 13 个 cognitive_matrix_*）
│   ├── base.py                 ← 认知矩阵基类
│   ├── types.py
│   ├── orchestrator.py         ← 矩阵编排器
│   └── variants/               ← 处理方式变体（10+ 种）
│       ├── feature_extraction.py
│       ├── frequency_features.py
│       ├── hallucination_detection.py
│       ├── knowledge_queries.py
│       ├── model_interaction.py
│       ├── multimodal_loop.py
│       ├── processing_mode.py
│       ├── representation_fusion.py
│       ├── spatio_temporal.py
│       └── wave_processing.py
├── attention/                  ← 注意力机制
│   ├── base.py
│   └── variants/
│       ├── sparse.py
│       ├── adaptive_frequency.py
│       └── multihead.py
├── consciousness/              ← 意识相关
│   ├── base.py
│   ├── emergence.py
│   ├── continuity.py
│   ├── ensemble.py
│   ├── trainer.py
│   └── daemon.py
├── perception/                 ← 感知相关
│   ├── base.py
│   ├── visual/
│   │   ├── base.py
│   │   ├── encoder.py
│   │   └── adapter.py
│   ├── audio/
│   │   ├── base.py
│   │   └── loop.py
│   └── temporal/
│       └── perception.py
├── memory/                     ← 记忆相关
│   ├── base.py
│   └── variants/
│       ├── episodic.py
│       ├── frequency.py
│       └── semantic.py
├── metacognition/              ← 元认知（原 5 个 meta_cognition_*）
│   ├── base.py
│   ├── attention_bias.py
│   ├── adaptation_mgr.py
│   ├── introspector.py
│   ├── layer.py
│   ├── monitoring.py
│   ├── reflection.py
│   └── reporting.py
├── reasoning/                  ← 推理相关
│   ├── base.py
│   ├── causal.py
│   ├── deep_thinking.py
│   └── recursive.py
├── learning/                   ← 学习相关
│   ├── base.py
│   ├── backprop.py
│   ├── experience.py
│   └── stdp.py
└── integrations/               ← 与其他模块的桥接
    ├── with_visual.py
    ├── with_auditory.py
    ├── with_snn.py
    ├── with_memory.py
    └── with_language.py
```

---

## 四、沉积判断标准

### 4.0 归层判据 — 四类本质 + 石蕊测试（v3.1 新增，最高优先级）

> **背景（实测）**：全项目 4389 个类、22521 个函数，但"真算法组件"只有约 **379 个**。绝大多数代码不是算法，而是**形状、过程、接线**。层与层之间边界模糊的根因不是层数不对，而是**归层凭历史位置、不凭本质**——同一段带 `torch/np` 的代码，有人丢 L2、有人丢 L4。本节确立**按本质归层**的强制判据。

#### 4.0.1 一切代码只有四种本质

| 本质 | 词性 | 定义 | 归属层 | 典型 |
|------|------|------|--------|------|
| **形状** | 名词 | 只描述"数据长什么样"，不含计算 | **L1 定义** | `SystemStatus` / `ProcessingMode` / `XxxConfig` / `@dataclass` / `Enum` |
| **契约** | 名词 | 抽象骨架，含 `abstractmethod`，自己不能跑 | **L3 基类** | `BaseModule` / `BaseNeuron` / `BaseTrainer` |
| **器官** | 名词 | **推理时数据会流经它**的计算块 | **L4 组件** | `Neuron` / `Attention` / `MatrixCore` / `Thalamus` / `STDP` |
| **过程** | 动词 | 只在训练/加载/导出/清洗时对模型动手，推理时数据不流经 | **L2 工具** | `Trainer` / `WeightExporter` / `Optimizer` / `Sanitizer` |
| **接线** | 连词 | 只把"器官A的输出"塞给"器官B"，抹掉两端名字就不成立 | **配置边 + 通用算子**（不建文件） | `Bridge` / `Adapter` / `Integration` |

> 说明：形状/契约/器官/过程是四种"实体本质"；**接线不是实体**，它应被数据化（详见 [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](./CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md)），不占独立文件。

#### 4.0.2 石蕊测试（一票决定归层，从上往下问）

```
1. 它只描述数据形状、没有计算？            → 是：L1 定义
2. 它是抽象的、含 abstractmethod、不能跑？   → 是：L3 基类
3. 【关键】推理时数据会流经它吗？           → 是：L4 组件（器官）
4. 它只在训练/加载/导出/清洗时动手，
   推理时数据不流经它？                     → 是：L2 工具（过程）
5. 它只是把 A 的输出塞给 B？               → 是：接线，降解为配置边，不建文件
```

**第 3 条是区分 L4 器官 vs L2 工具的唯一分水岭**：
- `OptimizedAttention` / `WorldModelCore` / `TouchEncoder` → 推理时数据流经 → **器官 → L4**（即使它现在放在 L2/training 下）
- `CognitiveMatrixOptimizer` / `WeightDiffManager` / `DistillationTrainer` → 只在训练/建模时动手 → **过程 → L2**（即使它带一堆 `torch`）

#### 4.0.3 判据的两个纠偏

- **"带 numpy/torch" ≠ "是算法组件"**：训练器、优化器、导出器都带张量运算，但它们是"过程"（动词），归 L2，不归 L4。
- **"工具" ≠ "模型组件"**：工具是对模型动手的**动词**（train/load/export）；组件是数据流经的**名词**（neuron/attention）。二者概念不同，不可混层。

### 4.1 什么时候需要创建子目录？

| 触发条件 | 操作 |
|---------|------|
| 同概念文件 ≥ 3 个 | 创建子目录，提取基类 base.py |
| 同概念文件 ≥ 5 个 | 创建 variants/ 子目录放实现 |
| 变体还有子类 | 继续向下分类沉积 |
| 桥接文件 ≥ 3 个 | 创建 integrations/ 子目录 |
| **同前缀/后缀双名称文件 ≥ 2 个** | **创建概念子目录沉积（参见 2.5 节）** |
| **`{variant}_{concept}.py` 变体文件 ≥ 2 个** | **创建概念目录 + variants/ 子目录** |

### 4.2 什么时候需要合并文件？

| 触发条件 | 操作 |
|---------|------|
| 同一个类拆成多个文件 | 合并成一个类，用方法区分 |
| 功能相似且输入输出相同 | 合并成一个类，用策略模式区分 |
| 只有几十行的小文件 | 合并到相关文件 |

### 4.3 禁止行为

| 禁止 | 原因 |
|------|------|
| 文件名重复目录前缀 | 目录名已经说明了，不用重复 |
| 一个文件一个方法 | 方法应该属于某个类 |
| 为了集成新建文件 | 用 integrations/ 目录 + 桥接类 |
| 为了变体新建文件 | 用 variants/ 目录 + 策略模式 |
| _impl / _manager / _core 泛滥 | 统一命名规范 |
| **同概念双名称文件平铺** | **`*_backend.py` × 4 应为 `backend/variants/`** |
| **用下划线代替目录层级** | **`simulated_backend.py` = 压扁的 `backend/variants/simulated.py`** |
| **目录名+概念名冗余组合** | **`hardware_registry.py` 在 `hardware/` 下 → `registry.py`** |

---

## 五、与现有规则的关系

### 5.1 规则 A（不创建独立模块）→ 扩展

原规则：不创建独立模块，优化现有、扩展现有
扩展：**不仅不创建独立模块，模块内部也不能平铺，要向下沉积**

### 5.2 规则 J（基类共享与概念合并）→ 扩展

原规则：同概念提炼基类，用配置区分变体
扩展：**基类和变体要有目录结构对应，不能平铺**

### 5.3 规则 G（文件行数约束）→ 补充

原规则：新文件 ≤ 500 行，旧文件 ≤ 1000 行
补充：**文件太小也不行，一个方法一个文件是浪费，合并到相关类**

---

## 六、实施路线图

### Phase 1：立规矩（本周）
- [ ] 更新 project_rules.md，加入金字塔沉积规则
- [ ] 更新 directory-naming.md，加入子目录命名规范
- [ ] 写检查脚本，检测平铺式命名违规

### Phase 2：试点改造（下周）
- [ ] 选 cognitive/ 做试点（最严重的重灾区）
- [ ] 先合并 cognitive_matrix_* 系列（13→1个基类+10个变体）
- [ ] 再合并 meta_cognition_* 系列
- [ ] 验证功能完整性

### Phase 3：全面推广（后续）
- [ ] L4_1_models/neural/（28个文件）
- [ ] L4_1_models/snn/（已有较好结构）
- [ ] 其他模块按优先级逐步推进

### Phase 4：自动化守卫
- [ ] CI 中加入目录结构检查
- [ ] 新文件必须符合沉积规范
- [ ] 定期审计平铺式命名

---

## 七、关键指标

| 指标 | 当前 | 目标 |
|------|------|------|
| 总文件数 | 1733 | ≤ 1200（合并 30%） |
| 2+ 词组合命名 | 49.8% | ≤ 20% |
| 3+ 词组合命名 | 10.7% | ≤ 2% |
| 单目录最大文件数 | 200+ | ≤ 30 |
| 有 base.py 的模块占比 | 低 | 100% |

---

## 八、与配置驱动的协同

金字塔沉积不是把文件搬家就完了，必须与配置驱动结合：

```
YAML 配置中声明变体：
  cognitive_matrix:
    base: cognitive.matrix.base.CognitiveMatrixBase
    variants:
      feature_extraction: cognitive.matrix.variants.feature_extraction.FeatureExtraction
      wave_processing: cognitive.matrix.variants.wave_processing.WaveProcessing
      ...

运行时根据配置加载：
  - 不需要 import 所有变体
  - 按需加载，减少启动时间
  - 变体可插拔，不修改主代码
```

---

## 九、规则漏洞分析：为什么会产生 A+B 文件？

### 9.1 问题根源

为什么项目会积累 1733 个文件，其中 49.8% 是 2+ 词组合命名？根本原因有五个：

| # | 漏洞 | 表现 | 后果 |
|---|------|------|------|
| 1 | **只有大框架，没有小规范** | 七层架构有了，但每层内部怎么组织没有规定 | 同一模块内随意加文件，平铺成灾 |
| 2 | **只防向上膨胀，不防横向膨胀** | 规则 A 说"不创建独立模块"，但没说"模块内不能乱加文件" | 模块变成文件垃圾场 |
| 3 | **只查概念重复，不查命名规范** | check_duplicate_functions 查函数签名，不查文件名 | 同一个功能，换个文件名就绕过查重 |
| 4 | **只有行数上限，没有下限** | 规则 G 说新文件 ≤500 行，但没说不能 20 行一个文件 | 一个方法一个文件，文件爆炸 |
| 5 | **只有创建规则，没有沉积规则** | 新增文件只说放哪里，没说"什么时候该合并、什么时候该建子目录" | 一直平铺，从不整理 |

### 9.2 典型产生路径

```
路径 1：需求迭代型（最常见）
  初始：cognitive_matrix.py
    ↓ 加了特征提取功能
  新增：cognitive_matrix_feature_extraction.py
    ↓ 加了波处理功能
  新增：cognitive_matrix_wave_processing.py
    ↓ 加了时空处理功能
  新增：cognitive_matrix_spatio_temporal_processing.py
    ↓ ...（13个）
  结果：13个文件平铺，谁也不敢合并

路径 2：集成桥接型
  模块A 和 模块B 需要对接
    ↓ "我创建一个桥接文件吧"
  新增：a_b_bridge.py
    ↓ 模块C也要对接
  新增：a_c_bridge.py
    ↓ ...（46个 bridge 文件）
  结果：桥接文件比功能文件还多

路径 3：版本迭代型
  初始：attention.py
    ↓ "我做个优化版，别影响旧的"
  新增：attention_v2.py
    ↓ "再做个稀疏版"
  新增：sparse_attention.py
    ↓ "做个硬件加速版"
  新增：attention_hardware.py
  结果：同一个概念 N 个变体，谁也不继承谁

路径 4：双名称压扁型（v2.1 新增）
  初始：backend.py（只有一种实现）
    ↓ "我加个模拟后端"
  新增：simulated_backend.py    ← 变体+概念压扁
    ↓ "再加个ADB后端"
  新增：adb_backend.py           ← 又一个压扁
    ↓ "再加个HDC后端"
  新增：hdc_backend.py           ← 继续压扁
    ↓ "还要个物理后端"
  新增：physical_backend.py      ← 4个变体全平铺
  结果：4个 *_backend.py 平铺，应该为 backend/variants/{simulated,adb,hdc,physical}.py

  根本原因：把"变体"和"概念"用下划线连接成文件名，而不是用目录表达层级
  三种模式：
    变体+概念：simulated_backend.py → backend/variants/simulated.py
    目录名+概念：hardware_registry.py → hardware/registry.py
    概念+子概念：camera_config.py → camera/config.py
```

### 9.3 补丁修复（已做）

| 漏洞 | 修复措施 | 所在位置 |
|------|---------|---------|
| 只有大框架，没有小规范 | 新增金字塔沉积原则（三层结构+深层沉积） | project_rules.md 规则7 |
| 只防向上膨胀 | 规则J扩展：模块内部也禁止平铺，必须沉积 | AGENT_RULES.md 规则J |
| 只查概念重复 | 沉积判断四问：新增文件前先判断该不该建子目录 | AGENT_RULES.md 规则J |
| 只有行数上限 | 新增下限：一个方法不单独成文件，合并到相关类 | project_rules.md 规则7.4 |
| 只有创建规则 | 新增触发条件：≥3个同概念文件必须建子目录 | project_rules.md 规则7.2 |
| 双名称压扁无规范 | 新增双名称文件拆分规则（2.5节）：三种模式+拆分对照表+沉积触发条件 | PYRAMID_DEPOSITION_ARCHITECTURE.md v2.1 |

### 9.4 长效机制

仅靠规则不够，必须有自动化守卫：

```
1. 静态检查脚本（待开发）
   - check_flat_structure.py：检测同目录下同概念文件数
   - check_filename_prefix.py：检测文件名重复目录前缀

2. CI 门禁（待接入）
   - 新增 PR 自动检查是否符合沉积规范
   - 不符合的打回，要求先整理再加文件

3. 定期审计（待建立）
   - 每月扫描一次平铺情况
   - 输出沉积改造建议
```

---

## 十、层级注册表聚合机制

### 10.1 核心原则

**金字塔沉积不仅是目录结构问题，更是注册表聚合问题。** 每个目录层级必须有 `__init__.py` 导出公开接口，顶层通过懒加载聚合所有下层的注册，使得**顶层只需一个注册表配置，就能统筹所有下层的子类**。

```
层级注册表聚合法则：
    每层有 __init__.py → 导出本层公开符号
    下层注册表 → 自动冒泡到上层
    顶层 __init__.py → 统一入口，一行 import 可达任意子类
    新增子类 → 只改下层 + YAML，不改顶层 __init__.py
```

### 10.2 三层注册表结构

```
module/                         ← 模块根目录
├── __init__.py                 ← 顶层注册表（聚合下层）
│   ├── 直接导入 base.py 的核心符号
│   └── __getattr__ 懒加载 variants/ 的变体符号
├── base.py                     ← 基类
├── variants/
│   ├── __init__.py             ← 变体层注册表（导出所有变体）
│   ├── variant_a.py
│   └── variant_b.py
└── integrations/
    ├── __init__.py             ← 集成层注册表（导出所有桥接）
    └── with_module_x.py
```

### 10.3 两种实现方式

#### 方式一：直接导入注册（适用于符号数量少、启动即需要的场景）

```python
# module/__init__.py
from module.base import ModuleBase          # 核心基类，立即导入
from module.variants.variant_a import VariantA  # 变体，立即导入
from module.variants.variant_b import VariantB

__all__ = ["ModuleBase", "VariantA", "VariantB"]
```

**缺点**：每新增一个变体，必须手动在顶层 `__init__.py` 加一行。

#### 方式二：`__getattr__` 懒加载注册（推荐，适用于变体多、按需加载的场景）

```python
# module/__init__.py
from module.base import ModuleBase

# 子包注册表 — 声明哪些子包提供哪些符号（从 YAML 配置自动生成）
_SUBMODULES = {
    "variants": ["VariantA", "VariantB", "VariantC"],
    "integrations": ["WithModuleX"],
}

def __getattr__(name):
    """顶层没找到 → 自动去子包里找 → 找到就缓存到顶层命名空间"""
    import importlib
    for submod, exports in _SUBMODULES.items():
        if name in exports:
            mod = importlib.import_module(f"module.{submod}")
            obj = getattr(mod, name)
            globals()[name] = obj      # 缓存，下次直接命中
            return obj
    raise AttributeError(f"module has no attribute '{name}'")

__all__ = ["ModuleBase"] + [
    name for names in _SUBMODULES.values() for name in names
]
```

**优点**：新增变体只需（1）写代码（2）在 `_SUBMODULES` 或 YAML 中注册，**不改顶层 import 列表**。

### 10.4 与 YAML 配置驱动的协同

`_SUBMODULES` 映射表从 YAML 配置自动生成，YAML 是**唯一真相源**：

```yaml
# configs/foundation_baseclasses.yaml（已有）
baseclasses:
  model:
    items:
      BaseLIFNeuron:
        path: L3_0_base/models_snn/base_lif_neuron.py
        submod: models_snn        # ← 新增：子包名
        aliases: [LIFNeuron, 脉冲神经元]
```

```python
# L3_0_base/__init__.py — 从 YAML 自动生成 _SUBMODULES
import yaml
from pathlib import Path

def _build_submodules_from_yaml():
    """从 foundation_baseclasses.yaml 自动构建子包注册表"""
    config_path = Path("configs/systems/architecture/foundation_baseclasses.yaml")
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    submodules = {}
    for category in cfg.get("baseclasses", {}).values():
        for name, info in category.get("items", {}).items():
            submod = info.get("submod")
            if submod:
                submodules.setdefault(submod, []).append(name)
    return submodules

_SUBMODULES = _build_submodules_from_yaml()
```

### 10.5 完整聚合链路

```
YAML 配置层（唯一真相源）
  └─ foundation_baseclasses.yaml
       │  定义：基类名 → 子包路径 → 文件路径
       │
       ├─→ Python 层：common/L3_0_base/__init__.py
       │      用 __getattr__ + YAML 生成 _SUBMODULES
       │      使用方一行导入：from common.L3_0_base import BaseLIFNeuron
       │
       └─→ YAML 层：module_integration.yaml
              用 _import_dir: "modules/"
              顶层一行统筹所有下层子文件
```

### 10.6 当前项目已有的聚合实现

| 聚合层级 | 实现方式 | 文件 | 状态 |
|---------|---------|------|------|
| YAML 子文件聚合 | `_import_dir: "modules/"` | `configs/systems/integration/module_integration.yaml` | ✅ 已有 |
| Python 基类聚合 | 直接 `from ... import ...`（410行） | `src/common/L3_0_base/__init__.py` | ⚠️ 需改造为懒加载 |
| YAML 基类注册 | 41 基类 + 60 别名 | `configs/systems/architecture/foundation_baseclasses.yaml` | ✅ 已有，缺 `submod` 字段 |

### 10.7 改造目标

1. **`common/L3_0_base/__init__.py`**：410行直接导入 → 懒加载 `__getattr__` + YAML 驱动
2. **`foundation_baseclasses.yaml`**：每个 item 新增 `submod` 字段（如 `models_snn`）
3. **新建子目录**：每个子目录自带 `__init__.py`，导出本目录的公开符号
4. **新增子类流程**：写代码 → YAML 加 `submod` → 不改顶层 `__init__.py`

### 10.8 禁止行为

| 禁止 | 原因 | 正确做法 |
|------|------|---------|
| 新增子类后手动改顶层 `__init__.py` | 聚合应该是自动的 | 在 YAML 中加 `submod` 字段 |
| 顶层 `__init__.py` 全量导入所有子类 | 启动慢，内存浪费 | `__getattr__` 懒加载，按需导入 |
| 子目录没有 `__init__.py` | 下层注册表缺失，聚合断裂 | 每个目录必须有 `__init__.py` |
| YAML 配置和 `__init__.py` 不同步 | 两套真相源，必出不一致 | YAML 是唯一真相源，`__init__.py` 从 YAML 生成 |
| `_SUBMODULES` 硬编码 | 和直接导入没区别 | 从 YAML 自动生成 |

---

## 十一、越级导入治理案例（规则 O 实战录）

> 本节沉淀两轮"规则 O：禁止越级导入"的实战修复过程，作为后续同类问题的标准操作范式（SOP）。
> 详见 [.trae/rules/AGENT_RULES.md 三 · 规则 O](../../.trae/rules/AGENT_RULES.md) 与检测工具 `scripts/_scan_jump_imports.py`。

### 11.1 越级导入的本质：组织越级上报

金字塔架构的层级依赖必须**单向向上**（下层被上层导入），四类违规按严重度递减：

| 类型 | 症状 | 严重度 | 修复思路 |
|------|------|--------|----------|
| **反向依赖** | L4 顶层 import L5（业务下层→应用上层） | 🔴 CRITICAL | 把被引用的实现下沉到下层 |
| **纵向越级** | L5→L2（跨 >2 层跳过中间层） | 🟡 WARNING | 通过中间层代理 |
| **底层越级** | L1/L2 import L4/L5 业务逻辑 | 🟡 WARNING | 把该实现下沉到底层，或接口反转 |
| **基类越级** | L3 基类层跨 >2 层导入 | ℹ️ INFO | 尽量收敛 |
| **容错懒加载** | 函数内 `try: import ...` 的反向引用 | ℹ️ INFO | 保持（降级容错） |

**核心洞察**：越级导入的根本原因是**代码放错了层**。修复不是"允许反向"或"用懒加载遮掩"，而是问一句 **"这段代码本质上属于哪一层？"** —— 一旦下沉到正确位置，反向依赖自然消失。

### 11.2 标准 SOP：下沉 + re-export 桥接壳（三步范式）

无论权限系统还是流服务，两轮案例都收敛为同一个动作序列：

```
step 1  在正确的下层创建承接文件（同名或语义等价）
        └─ 拷贝原实现，调整 import 到本层可见路径

step 2  原上层文件改为 re-export 桥接壳
        └─ 只保留一段 `from <新下层路径> import *`
        └─ docstring 里显式写"re-export"/"桥接"/"向下兼容"
        └─ 保证一切旧引用零改动就能继续工作

step 3  下层的直接使用者改为 import 新的下层真身
        └─ 检测器扫到 re-export 桥接壳时自动跳过（不会误报为越级）
```

**桥接壳存活的三条硬性要求**：
1. docstring **必须**含 `re-export` / `桥接` / `向下兼容` / `向后兼容` 之一 — 这是检测器识别桥接壳的信号
2. **不允许**在桥接壳内加任何业务逻辑，只做符号 re-export
3. 保留期只到"确认全部旧引用平滑迁移"为止，是否最终删除由具体收敛节奏决定（激进删除会破坏外部脚本）

### 11.3 案例 A：权限系统下沉（第一轮，v4.6.0）

**问题背景**：13 处 L4 → L5 CRITICAL 反向依赖 + 12 处 WARNING 底层越级，几乎全部集中在权限系统。

**误放的实际位置**：
- 权限核心 6 大模块（`levels` / `organization` / `physical_key` / `user.identity` / `user.manager` / `validator`）原本在 `L5_0_core.permissions/`
- 而这些是**引擎级基础能力**（不带应用编排逻辑），本应在 L4

**下沉路径**：
```
L5_0_core/permissions/*.py            ──下沉──▶  L4_0_engines/safety/permissions/*.py
                                                ├─ levels.py
                                                ├─ organization.py
                                                ├─ physical_key.py
                                                ├─ user/identity.py
                                                ├─ user/manager.py
                                                └─ validator.py
```

**修复的次生问题**：
- L4 的 `infra/permission_system.py`、`safety/permissions/four/level/permissions.py` 直接引用 L5 →  改为引用 L4 本地
- L1 的 `permissions/permission_validator.py` 越过 L2/L3 直接引用 L5 →  改为引用 L4（消除底层越级）
- L1 的 `types/__init__.py` 是类型统一入口，加"桥接层"docstring 关键词后被检测器识别为 re-export 桥接壳，不再报警

**成果**：CRITICAL 13→3，WARNING 12→1。

### 11.4 案例 B：流服务核心 + 感知混入下沉（第二轮，v4.6.1）

**问题背景**：剩余 3 处 CRITICAL（stream 服务反向依赖）+ 1 处 WARNING（L2 LearnerMixin 继承 L5 SensoryMixin）。

#### B-1：stream 服务核心（3 CRITICAL → 0）

**误放的实际位置**：
- `L5_2_services/api/stream/server_core.py` 承载 Flask app / STATE / SSE 工具 / 单例获取器 / 日志订阅
- 这些都是 **L4 引擎层的基础设施**（不含任何服务编排逻辑），却因历史拆分放在了 L5
- 三个 L4 使用者（`cognitive/streaming/stream/server/handlers.py`、`knowledge/stream/server/routes/misc.py`、`pipelines/streaming/stream_integration.py`）反向 import 到 L5

**下沉路径**：
```
L5_2_services/api/stream/server_core.py  ──下沉──▶  L4_0_engines/cognitive/streaming/stream/server/core.py
                                                    (Flask app / STATE / SSE / 单例 / 日志订阅)
```

**修复动作**：
- L5 `server_core.py` 改为 re-export 桥接壳（docstring 明确标注"re-export 桥接壳（向后兼容）"）
- 三处 L4 使用者的顶层 import 改为 L4 本地路径（消除 CRITICAL）
- L5 顶层 `api/servers/stream.py` 保留原样（本身已是 re-export 壳），import 链变为：`L5 shell → L5 桥接 → L4 core`

#### B-2：SensoryMixin 下沉（1 WARNING → 0）

**误放的实际位置**：
- `L5_2_services/orchestrators/learn/orchestrator/sensory.py` 定义 `SensoryMixin(BaseModule)`
- 只依赖 `L3_0_base.BaseModule` + 函数内 L4 懒加载（`vision.sources.camera_eye` / `cognitive.perception.loops.audio` 等，均在 try/except 容错块内）
- 却被 `L2_0_tools/training/learn/orchestrator/learner.py` 里的 `LearnerMixin(SensoryMixin)` 继承 → 造成 L2 底层越级到 L5

**下沉路径**：
```
L5_2_services/orchestrators/learn/orchestrator/sensory.py  ──下沉──▶  L2_0_tools/training/learn/orchestrator/sensory.py
```

**修复动作**：
- L2 承接完整实现（保留函数内的 L4 懒加载 —— 这些被检测器判定为"容错反向依赖 INFO"，是合规的降级设计）
- L5 `sensory.py` 改为 re-export 桥接壳
- `learner.py` 的继承 import 改为 L2 本地路径

**成果**：CRITICAL 3→0，WARNING 1→0，INFO 2（全部为函数内容错懒加载，符合设计意图）。

### 11.5 检测器的两个关键容忍机制

`scripts/_scan_jump_imports.py` 除了识别越级，还实现了两条"合规通道"，避免误报架构良性设计：

| 通道 | 触发条件 | 处理 |
|------|----------|------|
| **re-export 桥接壳** | 文件 docstring 含 `re-export` / `桥接` / `向下兼容` / `向后兼容` | 整文件跳过越级检测 |
| **容错懒加载** | 函数体内 `try: from common.LX... except ImportError:` 形式的反向 import | 从 CRITICAL 降级为 INFO |

**为什么这两条通道必须存在**：
- 桥接壳如果不豁免，下沉治理会陷入"改了下层还得逐个手工改所有历史引用"的死循环
- 容错懒加载是有意为之的软耦合（比如 SensoryMixin 需要在 L4 感知模块存在时才启用相应能力，缺失时降级为零向量）—— 若也算 CRITICAL，会强迫开发者要么全量硬依赖、要么放弃容错，两者都不好

### 11.6 通用范式的可复用性判据

后续再遇到反向依赖时，先做**归层判据**（复用第 4.0 节的石蕊测试），再走 SOP：

```
① 判断被反向引用的对象本质属于哪一层
   └─ 若属于当前上层：说明是合理的运行时组装 → 用桥接层/容错懒加载
   └─ 若属于更下层：走"下沉 + re-export 桥接"三步 SOP

② 桥接壳留存策略
   └─ 明确留存期（如"下一次架构评审前")
   └─ docstring 必须含标记关键词
   └─ 只做符号 re-export，不加业务逻辑

③ 每轮修复后跑三件套双保：
   └─ python scripts/_scan_jump_imports.py       # 越级导入基线
   └─ python scripts/verify_integration.py       # 集成完整性
   └─ python -m py_compile <修改文件>            # 语法与 import 可达性
```

**通用性验证**：两轮案例（权限系统 + 流服务/感知）用完全相同的 SOP 都能清零，证明该范式对"共享基础设施误放上层"这一类问题具有可复用性。后续如果遇到概念相似问题（例如某个"工具/日志/度量"核心被误放在 L5），无需重新设计方案，直接套用即可。

### 11.7 "编排能力"的正确归层：通用骨架属 L3，具体实例属 L5（含一次自我纠错）

> ⚠️ 本节记录一次**判据纠错**。早期版本曾把两处 L4→L5 容错懒加载笼统地列为"白名单/设计意图"，
> 后经复核发现判据过粗——"编排能力"不是一个整体，必须拆开看。

#### 11.7.1 核心判据：编排能力 = 通用骨架（L3） + 具体实例（L5）

| 层次 | 内容 | 与业务的关系 | 归属层 |
|------|------|------------|--------|
| **通用编排骨架** | 阶段串联、pipeline 反馈、调度、N:N 协同 | 与具体业务无关 | **L3 基类层** |
| **具体编排实例** | 选哪些具体组件、按什么业务顺序、何时切换 | 与业务强绑定 | **L5 应用层** |

**L4 需要的永远是"通用骨架"（L3，恒定可用、天然无反向依赖），而绝不是"具体实例"（L5）。**
项目 L3 已提供该骨架：`BaseStage`（stage/stage.py）、`BaseSkillOrchestrator`（feature/base_orchestrator.py）、`BaseScheduler`（scheduler/scheduler.py）。

推论：**"L4 需要 L5 的编排能力" 这句话本身就是一个警报**——它只可能是下面三种情况之一：

```
L4 出现"需要上层能力"的反向 import 时，逐一排查：

  ① 目标其实是纯算法/引擎逻辑，只是被误放在 L5
     → 下沉到 L4（走 11.2 SOP）。反向依赖真正消除。

  ② 目标是"通用编排骨架"
     → 骨架属于 L3，L4 直接用 L3 基类，不碰 L5。

  ③ 目标是"具体编排实例"，而 L4 侧自己也实现了同一概念
     → 概念重复债！需专项合并（归并到同一层的单一实现），
        而不是用容错懒加载长期遮掩。

  只有一种情况才是真白名单：
  ④ 目标是 L5 具体实例，L4 侧【不】重复该概念，仅作可选增强按需挂载
     → 真容错软耦合，可白名单（目前项目内无此类条目）。
```

#### 11.7.2 两处旧"白名单"的复核结论

| # | 位置 | 复核发现 | 旧结论 | 纠正后 |
|---|------|----------|--------|--------|
| 1 | L4 `memory/optimizer.py` → `MemoryRefinery` | **根本不是编排器**：只依赖 L3 BaseModule，"四阶段"是内部方法（`_stage_*`）非外部组件；且原 `from .forgetting_config` 是**断裂导入**（真身在 L1），模块加载必然失败，精炼从未真正执行。同概念兄弟 `MemoryCleaner` 早在 L4 | ❌ 误判为"L5 应用编排" | **属情况①**：已下沉至 [L4 memory/refinery.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/memory/refinery.py)，修复导入指向 L1；L5 转 re-export 桥接壳；反向依赖真正消除 |
| 2 | L4 `world/embodied/learn/loop.py` → `ClosedLoopVisualLearn` | `EmbodiedLearnLoop` 是**步骤编排器**（委托调用，非重复实现）；但引擎 `ClosedLoopVisualLearn` 存在 **L4 死拷贝 + L5 存活拷贝两份**，且其真身依赖（YOLOVisionChain/VisualToCognitiveBridge/KG/WebFetcher）全在 L4/L3 | ⚠️ 误判为"可选增强白名单"，且"embodied 重复实现"表述亦不准确 | ✅ **已解决（情况①）**：引擎下沉归 L4 `vision/cognitive/closed_loop.py`、L5 转桥接、删死拷贝；INFO 归零。专项方案见 [CLOSED_LOOP_VISUAL_LEARN_DEDUP_PLAN.md](../tasks/CLOSED_LOOP_VISUAL_LEARN_DEDUP_PLAN.md) |

#### 11.7.3 教训

- **不要被 docstring 的自我描述带偏**：`MemoryRefinery` 的 docstring 自称"四阶段管线"，读起来像编排，实则是单体算法。必须看它**真实 import 了谁**——一个下层组件都没 import，就不是编排器。
- **断裂导入是强信号**：一个 `try/except` 长期只走 fallback、目标 import 从未成功，往往说明这块代码要么该删、要么该挪，而不是"容错设计"。
- **白名单要稀有**：真正的"上层可选增强"应当极少。任何"L4 需要 L5"的条目都要先过 11.7.1 的四问，能下沉/合并的绝不长期白名单。

---

**记住：金字塔是从顶往下建的，不是从下往上堆的。**
**基类是顶，变体是底；抽象是顶，具体是底。**
**每往下一层，粒度更细，文件更多，但都有明确的归属。**
**每一层都有自己的注册表，顶层注册表自动聚合所有下层 — 新增子类不改顶层。**
**每一层只被更上层引用 — 若发现下层引用上层，问一句"这段代码本质属于哪一层"，答案往往就是修复方案。**
