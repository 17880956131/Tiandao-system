# 天道系统项目架构规则

> **DEPRECATED — 已归档**
> 本文件已于 2026-07-27 归档到 `docs/archive/rules_legacy/jgsj1.md`。
> **替代文档**：
> - 通用入口与核心原则：[AGENT_RULES.md](AGENT_RULES.md)
> - 架构设计规则详细版：[architecture_rules.md](architecture_rules.md)
> - 项目强制规则：[project_rules.md](project_rules.md)
> - 实现审查清单：[CHECKLIST_IMPLEMENTATION.md](CHECKLIST_IMPLEMENTATION.md)
>
> **归档原因**：内容与 AGENT_RULES.md / architecture_rules.md 大量重复（核心原则、概念分级、系统清单、模块ID系统、功能映射系统），合并冗余文档以减少判断干扰。保留归档版本供历史追溯。

---

## 一、核心架构设计原则

### 1.0 模型-系统分离原则（v4.2 新增 — 2026-06-26）

> **核心原则**：算法组件是主模型架构的一部分，不是独立的"子系统"。
> 天网、天书是与天道同级的独立系统，不是天道内部的模块。

#### 四级概念分级体系（C = Concept Level，禁止越级命名）

| 级别 | 名称 | 英文 | 定义 | 示例 |
|------|------|------|------|------|
| C1 | 层 | Layer | 单一神经网络运算单元 | Embedding层、Attention层、Conv层、FFN层 |
| C2 | 组件 | Component | 多个层组合，完成一个子任务，无独立生命周期 | 视觉编码器、SNN处理器、四头注意力、知识图谱嵌入 |
| C3 | 模块 | Module | 多个组件组合，有独立生命周期，继承 BaseModule | 认知模块、记忆模块、感知模块、推理模块 |
| C4 | 系统 | System | 独立进程/独立仓库/独立入口，完整输入输出闭环 | 天道系统、天网系统、天书系统 |

#### 同级独立系统清单（11 个）

| 系统 | 中文 | 路径 | 定位 |
|------|------|------|------|
| Tiandao | 天道 | `src/systems/tiandao/` | 主认知系统（单例架构，非 BaseBusinessSystem） |
| Tianwang | 天网 | `src/systems/tianwang/` | 感知入口 |
| Tianshu | 天书 | `src/systems/tianshu/` | 知识引擎（✅ 样板） |
| Tianbing | 天兵 | `src/systems/tianbing/` | 执行代理 |
| Tianlao | 天牢 | `src/systems/tianlao/` | 隔离管控 |
| Tiandun | 天盾 | `src/systems/tiandun/` | 防御体系 |
| Tianmao | 天矛 | `src/systems/tianmao/` | 主动防御 |
| Tiangui | 天规 | `src/systems/tiangui/` | 安全约束 |
| Tianjie | 天劫 | `src/systems/tianjie/` | 清洗扫描 |
| Tiangong | 天工 | `src/systems/tiangong/` | 任务建造 |
| Tianyan | 天眼 | `src/systems/tianyan/` | 流轨迹安全 |

> 全部 11 个系统已就位，基类统一为 `BaseBusinessSystem`（天道除外，自有单例架构）。
> 业务实体使用 `BaseStatefulMixin` + `BaseEntityManager` 消除重复。

#### 主模型架构归属

所有算法/神经网络组件，本质上都归属于**主模型架构**：

```
TiandaoSystem（C4 系统）
  └─ 主模型（TiandaoCoreModel / SelfAssemblingModel）
       ├─ Embedding 层 ........................ (C1)
       ├─ VisionEncoder 视觉编码器 ............. (C2)
       ├─ FourHeadAttention 四头注意力 ......... (C2)
       ├─ SNNProcessor 脉冲神经处理器 .......... (C2)
       ├─ UniversalSubspace 通用子空间 ......... (C2)
       ├─ JEPAEncoder 世界模型编码器 ........... (C2)
       ├─ TrainableConsciousnessBridge 意识桥 .. (C2)
       ├─ MoE 混合专家 ......................... (C2)
       └─ LM Head 语言模型头 ................... (C1)
```

#### SelfEvolvingOrchestrator 定位

- 它是**训练管理器**（类似 HuggingFace Trainer），不是"子系统编排器"
- 它训练的 components → 都是主模型的组件（C2），不是"子系统"（C4）

#### 禁止行为

```
❌ 把神经网络层/组件叫做"子系统"（概念放大）
❌ 把天网/天书当成天道内部的一个模块（层级混淆）
❌ 文档中混用"组件"、"模块"、"子系统"而不加区分
❌ 为了显得"厉害"而故意用更高级别的名称
```

### 1.0.1 基类共享与概念合并原则（v4.3 新增 — 2026-06-29）

> **核心原则**：同概念必提炼基类，同方向必合并实现，禁止概念变体膨胀。
> 对应规则：project_rules.md 规则 33

#### 四道查重关卡（新增模块前必须全部通过）

| 关卡 | 工具 | 检查内容 | 不通过怎么办 |
|------|------|---------|------------|
| 第1关 | `check_function_mapping.py -q "关键词"` | 功能映射表 + 别名系统 | 扩展现有实现 |
| 第2关 | `detect_similar_concepts.py --threshold 0.5` | 相似概念检测 | 评估是否为同概念不同方向 |
| 第3关 | 检查 `common.L3_0_base/` 基类 | 是否已有可继承基类 | 继承基类，只写差异化逻辑 |
| 第4关 | `module_integration.yaml` 注册检查 | 是否已在配置中注册 | 配置驱动，不硬编码 |

#### 基类提炼流程（发现同概念多实现时）

```
Step 1: 识别同概念族（按文件名/类名/功能描述聚类）
         ↓
Step 2: 提取共同逻辑（__init__ / forward / 工具方法 / 配置模式）
         ↓
Step 3: 提炼基类到 common.L3_0_base（Base + 概念名）
         ↓
Step 4: 各实现继承基类，只保留差异化方法
         ↓
Step 5: 用配置/别名/衍射区分不同方向（不新建独立文件）
```

#### 四种机制限制重复实现

| 机制 | 核心文件 | 作用 |
|------|---------|------|
| 概念别名 | `alias_part1.yaml` + `function_aliases_data.py` | 同概念不同名称指向同一模块，防止命名逃逸查重 |
| 配置注册 | `module_integration.yaml` + `module_registry.yaml` | 新增模块必须在 YAML 注册，未注册不加载 |
| 空壳衍射 | `shell_resolution.yaml` | 空壳路径→真实实现，防止路径碎片产生重复 |
| 基类库 | `src/common/L3_0_base/` | 统一基类入口，公共逻辑下沉，子类只写差异化 |

#### 概念合并判定 5 维度

| 维度 | 合并条件 | 不合并条件 |
|------|---------|-----------|
| 输入输出 | 格式完全相同 | 格式不同 |
| 核心逻辑 | 算法骨架相同，只有参数/策略不同 | 核心算法完全不同 |
| 继承关系 | 可提炼有意义的基类 | 无共享公共逻辑 |
| 概念边界 | 同一概念的不同方向/变体 | 完全不同的概念 |
| 维护成本 | 分开维护成本 > 合并成本 | 合并后复杂度 > 分开维护 |

### 1.1 模型文件管理
- 项目架构设计上是不会生成训练出来的模型文件，就是编译模型文件，一般市面上的模型文件，通过模型架构源代码实时学习相关数据生成权重文件再加载聚和使用。

### 1.2 数据获取方式
- 系统有两种数据获取方式：
  - 加载预训练数据集来使用学习
  - 在物理环境运行环境通过硬件获取实时数据学习

### 1.3 第三方项目集成
- 第三方项目服务是让系统AI自己扫描注册使用的，当然没有集成
- 主要是参考第三方项目设计架构、源代码算法逻辑本地化优化项目，所以就没有使用

### 1.4 模块化设计原则
- 任何一个新的想法都是为了让项目的架构更加完善，而不是设计单独的组件或者模块能增加

### 1.5 模块扁平化设计原则（新增）
- **主文件夹+扁平文件布局**：每个模块目录直接放 `.py` 文件，不设嵌套子包
- **子模块命名规范**：原嵌套子目录的文件迁移后使用 `子目录名_文件名.py` 前缀
- **统一导出接口**：通过单个 `__init__.py` 暴露所有接口，简化导入
- **禁止嵌套子包**：避免 `tiandao/module/submodule/file.py` 形式，改用 `tiandao/module/submodule_file.py`

### 1.5.1 模型目录特殊例外（新增）
> **适用范围**：`src/common/L4_1_models/` 目录
> **原因**：模型系统天然需要分层架构（感知→表示→认知→执行）

- **允许一级子目录**：`models/` 下允许创建一级子目录作为模块包
- **子目录命名要求**：必须代表明确的功能类别（如 `cognitive`, `neural`, `snn`, `transformer`, `perception`, `multimodal`, `reinforcement_learning`）
- **禁止三级嵌套**：不允许 `models/cognitive/subdir/file.py` 形式
- **空目录清理**：只有 `__init__.py` 的目录需在30天内填充实现或删除

### 1.6 子模块依赖管理原则（v2.0 修订）
- **禁止子模块间直接相互导入**：子模块之间不得直接 `from .other_module import`
- **禁止循环依赖**：依赖关系必须是单向的（详见 [project_rules.md](project_rules.md) 规则 30）
- **禁止延迟导入绕过循环依赖**：延迟导入只是掩盖问题，本质仍是双向依赖（规则 30.8）
- **循环依赖修复**：提取共享部分到更底层模块（详见规则 30.4）
- **统一入口导出**：所有跨模块调用必须通过顶层 `__init__.py` 暴露的符号
- **单向依赖链**：Layer N 只能依赖 Layer N-1，不能反向

### 1.6.1 模型目录导入规范（v2.0 修订）
> **适用范围**：`src/common/L4_1_models/` 目录

- **禁止子模块间直接相对导入**：如 `from .attn_residual import ...` 禁止
- **必须通过统一入口**：跨模块引用必须通过 `models.__init__.py` 导入
- **禁止延迟导入做补丁**：发现循环依赖必须提取共享到更底层，不得用延迟导入绕过
- **导入顺序**：感知层 → 神经网络层 → 认知层 → 执行层

### 1.6.2 模型目录功能重复检测（新增）
> **适用范围**：`src/common/L4_1_models/` 目录

- **功能重复判定**：
  - `multimodal/` 与 `multimodal_fusion/` 视为功能重复，需合并到 `multimodal/`
  - 文件名包含相同核心功能词的视为潜在重复（如 `attention_*.py`）
- **处理方式**：
  - 功能重复目录：保留一个，删除或合并另一个
  - 功能重复文件：评估后保留最完整的实现，删除冗余文件

### 1.7 统一模块集成配置原则（新增 - 消除硬编码）

> **版本**：4.1.0 | **生效日期**：2026-06-16  
> **状态**：🔴 强制执行

#### 核心定位

> **`configs/module_integration.yaml` 是整个 Tiandao 系统的【唯一模块集成权威来源】。**
> 任何一个 AI 会话或开发者在创建、修改、连接模块时，必须先核对本文件。

#### 配置驱动架构

```
❌ 硬编码时代：
  __init__.py 写死 import → 依赖关系隐藏在代码里 → 新增模块要改多处代码
  多处独立创建 TiandaoSystem() → 状态不一致
  module_id.py 手写 mid_register()  → ModuleRegistry 与 IntegrationOrchestrator 割裂
↓
✅ 配置驱动时代（v4.1）：
  module_integration.yaml 声明一切 → IntegrationOrchestrator 统一编排
  TiandaoSystem 单例模式 → 全系统共享同一实例
  module_id.py 自动扫描 modules/*.yaml → ModuleRegistry 与 IntegrationOrchestrator 同源
```

#### 核心组件职责

| 组件 | 位置 | 职责 |
|------|------|------|
| **IntegrationOrchestrator** | `common.L5_0_core.integration_orchestrator` | 🏆 **唯一权威**：加载配置 + 拓扑排序 + 单例管理 + 系统构建 |
| **TiandaoSystem** | `common.L5_1_system.tiandao_system` | 系统主类（单例模式，禁止直接实例化） |
| **SystemInitializers** | `common.L5_1_system.initializers` | 组件初始化方法库（供系统调用） |

#### 配置文件层级（四层体系 v4.2）

```
Layer 1: configs/module_integration.yaml           主入口
           _import_dir: "modules/"                自动递归加载60+个子配置
Layer 2: configs/modules/*.yaml                    子系统配置 (60+文件)
           _model_architecture.yaml                模型8层91模块架构
           _system_mount.yaml                      系统启动步骤
           _meta.yaml                              857+模块+别名
           _pipelines.yaml                        运行时管道
           _init_strategy.yaml                    初始化策略（L3）
           core*.yaml / models*.yaml               模块注册
Layer 3: configs/module_registry.yaml              模块ID注册权威来源 (替代硬编码 mid_register)
           ├─ 22 显式注册 (MemPalace + AnySearch + PE-Field + Agent-Reach + MSA + SpatialClaw)
           ├─ 其余 836+ 模块由 _auto_register_all_modules() 从 Layer 2 自动同步
           └─ 联动 alias_part1/2.yaml → FUNCTION_ALIASES 自动合并
Layer 4: configs/modules/_init_strategy.yaml       初始化策略
           每深度组并行度/超时/重试/模式
           L4→L3→L2→L1 状态回流 + 前端呈现协议
```

**数据流通路**：
```
L4 (_init_strategy)     → InitStrategyEngine → GroupResult
L3 (module_registry)    ← 联动 alias_part* + modules/* → FUNCTION_ALIASES 全量同步
L2 (子系统配置)         ← 各depth group状态回流
L1 (主入口)             ← InitReport.to_layer1()
前端/API                ← data/init_reports/latest_startup_report.json
```

#### 单例模式架构

```
【统一入口 - 唯一正确方式】
    │
    └── IntegrationOrchestrator.get_system()
              │
              ├── 1. 加载 module_integration.yaml (780+ 模块)
              ├── 2. 计算拓扑排序
              ├── 3. 自动检测硬件配置（3档自适应）
              ├── 4. 验证配置完整性
              ├── 5. TiandaoSystem.__init__
              │      ├── Phase 1 (同步 ~3s) : 硬件扫描 + 模块发现 + 深度分组
              │      │     → is_ready = True → 返回
              │      └── Phase 2 (后台并行) : InitStrategyEngine 按深度分组并行初始化
              │            → is_fully_ready = True
              │            → model_architecture = AssembledModel (8层91模块)
              └── 6. 返回 TiandaoSystem 单例 (已就绪)

【禁止的方式】
    ❌ TiandaoSystem()  # 禁止直接实例化
    ❌ TiandaoSystem.get_instance()  # 不推荐（不保证配置注入）
```

#### 统一系统获取 API

```python
# ✅ 推荐方式 - 配置驱动的系统构建
from common.L5_0_core.integration_orchestrator import IntegrationOrchestrator
system = IntegrationOrchestrator.get_system()

# ✅ 备选方式 - 仅获取已构建的单例
from common.L5_1_system.tiandao_system import TiandaoSystem
system = TiandaoSystem.get_instance()  # 可能返回未初始化的实例

# ❌ 禁止方式 - 直接实例化
system = TiandaoSystem()  # 每次调用会返回同一个单例（浪费资源）
```

#### 系统属性（配置驱动）

获取系统后，可访问以下属性：

```python
system.is_ready              # Phase1 完成（核心可响应）
system.is_fully_ready        # Phase2 完成（全部模块初始化）
system.model_architecture    # AssembledModel — 8层91模块的端到端模型
system._init_engine          # InitStrategyEngine 实例
system._startup_report       # InitReport — L3→L2→L1 完整报告
system._orchestrator_config  # 配置数据（780+ 模块注册）
system._init_order           # 拓扑排序顺序
system._hardware_profile     # 硬件自适应配置
```

#### module_integration.yaml 四合一结构

```yaml
配置体系:
  module_integration.yaml (L1主入口, _import_dir→modules/)
    ├── configs/modules/ (L2, 60+个 YAML 子系统配置)
    │     ├── _meta.yaml          # 元数据 (858模块/761别名/管道频率/并发策略)
    │     ├── _pipelines.yaml     # 运行时管道定义 (步骤/模块/动作 配置驱动)
    │     ├── _init_order.yaml    # 初始化顺序 (858 模块拓扑排序)
    │     ├── _init_strategy.yaml # 初始化策略 (L4, 深度分组/并行度/超时)
    │     ├── _model_architecture.yaml # 8层91模块模型架构
    │     ├── _system_mount.yaml  # 系统启动步骤
    │     ├── _hardware_profiles.yaml  # 硬件自适应
    │     ├── _component_registry.yaml # 组件注册表
    │     ├── alias_part1.yaml ~ alias_part2.yaml  # 中文/英文别名 (761+条)
    │     ├── core.yaml ~ core_part14.yaml   # 核心层
    │     ├── models.yaml ~ models_part13.yaml # 模型层
    │     └── cognitive/model/execution/system/utils/visual/service/services/
    ├── configs/module_registry.yaml (L3, 模块ID注册权威来源)
    │     └── 22 模块 → 联动 alias_part1/2 → 自动同步 FUNCTION_ALIASES
    └── _auto_register_all_modules() → 从 L2 全量注册 800+ 模块到 ModuleRegistry
```

#### 模型架构配置（仿人脑 8 层）

`configs/modules/_model_architecture.yaml` 定义主模型的 8 层结构：

| 层 | 人脑对应 | 模块数 | 职责 |
|----|---------|--------|------|
| perception | 感官皮层 | 12 | 视觉/音频/触觉/文本编码 |
| attention_gate | 丘脑 | 4 | 多源输入筛选与路由 |
| verification | 前扣带回 | 10 | 三线验证+幻觉抑制+教师 |
| cognition | 前额叶 | 24 | 认知意识矩阵+SNN+元学习 |
| memory_consolidation | 海马体 | 4 | 情景记忆/频率/梦巩固 |
| loop_verify | 前扣带回 | 13 | Hilbert桥接+双向验证+反思 |
| automation | 小脑/基底节 | 7 | 概念固化+程序学习+事件优化 |
| execution | 运动皮层 | 17 | 主模型推理+动作规划+VLA |

**构建流程**：`ModelArchitectureBuilder(config_path)` → `importlib` 动态导入每个模块的 `python_path.class_name` → 实例化 → 注册到 `nn.ModuleDict` → 组装为 `AssembledModel` → `model.forward(sensory)` 端到端前向传播 → `model.step(data, targets)` 统一反向传播。

**Phase1/2 分流初始化**：
- Phase 1（同步 ~3s）：硬件扫描 + 模块发现 + 拓扑排序 → `is_ready=True`
- Phase 2（后台并行）：`InitStrategyEngine` 按深度分组并行 → `is_fully_ready=True`

**新增模块的强制规则**

```
1. 先查 module_integration.yaml 和 module_id.py 是否已有类似模块
   → 使用 scripts/check_function_mapping.py -q "功能名" 检测别名冲突
   → 使用 registry.search("关键词") 检测概念重复
   → 有则扩展，没有则新增
2. 在 configs/modules/ 对应 layer 文件中添加注册节点
   → 字段: module_id / python_path / description / dependencies / exports / layer / enabled
3. 在 configs/module_registry.yaml 中添加显式注册（如需别名搜索支持）
   → 字段: module_id / python_path / module_type / description / parent_id / aliases
4. 在 configs/modules/alias_part1.yaml 中添加中文别名（可选）
5. 在 src/common/L5_0_core/module_id.py 的 MID 类中添加常量（可选, 用于代码引用）
6. 运行 python scripts/verify_integration.py 验证配置完整性
7. _auto_register_all_modules() 自动将 modules/*.yaml 同步到 ModuleRegistry
   → 无需手写 mid_register() 调用
```

#### 禁止行为

- ❌ 禁止在 Python 代码中硬编码 `from xxx import yyy` 作为模块初始化逻辑
- ❌ 禁止在 `__init__.py` 中写死模块初始化顺序
- ❌ 禁止绕开 `module_integration.yaml` 直接创建跨模块强耦合
- ❌ 禁止创建与现有配置散落文件（如新的 module_dependencies_v2.json）
- ❌ 禁止多处独立创建 TiandaoSystem（必须使用单例模式）

### 1.8 配置驱动全参数化规则（新增 - 2026-06-16）

> **原则**：凡是可变的数值参数，**必须**从配置文件读取，**禁止**硬编码在代码中。
> 范围覆盖：结构定义 → 框架组成 → 启动参数 → 运行时参数。

#### 强制配置驱动清单

以下 12 类参数**必须**通过 `configs/system_config.yaml` 或对应的 YAML 配置驱动，代码中只保留从配置读取的逻辑：

| 类别 | 配置节 | 必须配置化的内容 | 涉及文件数 |
|------|--------|-----------------|-----------|
| 模型维度 | `model_dimensions` | `d_model`(128/512)、`hidden_dim`(256)、`num_heads`(4/8)、`fusion_dim`(256)、`entity_dim`(64) | 10+ |
| SNN 参数 | `snn` | `lif_tau`(20.0)、`lif_v_thresh`(1.0)、`lif_refractory`(5.0) | 3 |
| 认知阈值 | `cognitive` | `max_iterations`(50)、`drift_abort_threshold`(0.7)、`pixel_threshold`(0.15) | 4 |
| 超时配置 | `timeouts` | `network_default`(30)、`web_fetch`(10)、`task_execution`(15) | 15+ |
| Agent 参数 | `agent` | `repeat_threshold`(3)、`max_message_length`(50000)、`compact_threshold`(0.90) | 3 |
| 定时循环 | `perception/training` | `perception_bridge_interval_s`(5.0)、`camera_eye_interval_s`(2.0) 等 | 10+ |
| 管道频率 | `_meta.yaml#schedule` | 每条管道按声明 Hz 独立执行，**禁止**统一间隔硬编码 | 1 |
| 编排器时序 | `orchestrator_timing` | `warmup_delay_s`(10)、`memory_preload_delay_s`(15) | 1 |
| 训练学习率 | `unified_training.components` | 每个组件的 `lr`（已配置化 19 个组件） | 20+ |
| 自我改进 | `self_improvement` | `idle_seconds`(1800) | 1 |
| 服务器/端口 | `server` | `host`/`port`/`cors_origins`（已配置化） | 2 |
| 路径 | `paths` | 所有文件系统路径（已配置化） | 5+ |

#### 配置读取标准方式

```python
# ✅ 正确 — 从 system_config.yaml 读取
from common.L5_0_core.path_constants import config_get
value = config_get('model_dimensions', 'default_d_model', default=512)
value = config_get('timeouts', 'web_fetch', default=10)
value = config_get('snn', 'lif_tau', default=20.0)

# ❌ 错误 — 硬编码
D_MODEL = 512
TIMEOUT = 30
LIF_TAU = 20.0
```

#### 管道频率配置驱动（2026-06-24 修订：对齐规则 29 单循环互补）

`PipelineScheduler` 已重构为 unified_core 主循环驱动：

```
configs/modules/_pipelines.yaml      → 7条管道定义（步骤/模块/动作）
configs/modules/_meta.yaml#schedule  → 每条管道频率（由 unified_core _run_periodic_tasks() 周期性调用）
  pipeline_frequencies:
    virtual_screen_to_action: 30         # 30Hz（IO感知类，规则29.5允许独立IO线程）
    triple_verification_to_cognition: 10
    snn_learning_loop: 100               # 100Hz（算法学习类，统一由 unified_core 驱动）
    ...
  concurrency:
    max_parallel_pipelines: 1            # 单循环互补架构（规则30）
    thread_pool_size: 2                  # IO线程 + 主循环线程
```

> **2026-06-24 修订**：对齐规则 29（单循环互补架构），算法管道统一由 `unified_core._run_periodic_tasks()` 周期性调度，不再使用独立线程。IO感知管道保留独立线程（规则 29.5 允许）。

#### 启动参数配置驱动

所有启动参数通过三层配置体系驱动：

```
L1: module_integration.yaml        → 模块注册 + 拓扑排序
L2: _system_mount.yaml             → 62步启动步骤（每步 enabled/depends_on）
L3: _init_strategy.yaml            → 每个深度组的并行度/超时/重试
    + _hardware_profiles.yaml      → 3档硬件自适应
    + system_config.yaml           → 运行时参数
```

启动流程 100% 配置驱动，代码只负责读取配置并执行。

#### 配置验证

每次配置修改后必须运行：
```bash
python scripts/verify_integration.py   # 模块注册完整性
python -m py_compile <new_file>        # 语法检查
```

---

### 1.9 模块ID配置驱动注册（新增 - 2026-06-16）

> **原则**：`module_id.py` 不再硬编码 `mid_register()` 调用。所有模块通过 YAML 配置注册。

#### 配置驱动架构

```
configs/module_registry.yaml (L3 — 模块ID权威来源)
  ├─ 22 显式模块 (各方向深度集成)
  └─ ↓ 联动

configs/modules/*.yaml (L2 — 全部858模块)
  └─ ↓ _auto_register_all_modules()

src/common/L5_0_core/module_id.py
  └─ _register_default_modules()
       ├─ _register_from_yaml()        → module_registry.yaml → mid_register()
       │   ├─ _load_aliases_from_yaml() → alias_part1/2.yaml → FUNCTION_ALIASES
       │   └─ _auto_register_all_modules() → modules/*.yaml → 804条自动注册
       └─ Fallback: 3 核心包硬编码 (YAML 不可用时兜底)
```

#### 三层联动

| 联动路径 | 来源 | 目标 | 效果 |
|---------|------|------|------|
| `module_registry.yaml` → `mid_register()` | YAML | ModuleRegistry | 22 显式模块注册 |
| `modules/*.yaml` → `_auto_register_all_modules()` | YAML | ModuleRegistry | 804 自动同步 (与IntegrationOrchestrator同源) |
| `alias_part*.yaml` → `FUNCTION_ALIASES` | YAML | Python dict | 202组别名合并, 支持中文/英文关键词搜索 |

#### 重复实现抑制

ModuleRegistry 提供两层抑制：

1. **module_id 覆盖**：相同 `module_id` 重复注册 → 自动覆盖旧条目（计数不变）
2. **概念搜索**：`Registry.search("关键词")` 在 module_id + description + FUNCTION_ALIASES 三域搜索，暴露概念重复

#### 新增模块流程（零硬编码）

```yaml
# 1. configs/modules/ 中已有 enabled: true 节点 (IntegrationOrchestrator)
# 2. 如需别名 → configs/module_registry.yaml 添加一行
# 3. 如需代码引用 → module_id.py MID 类添加常量
# 4. 自动生效 ← _auto_register_all_modules()
```

---

### 1.10 皮层行波动力学系统（新增 - 2026-06-16, PNAS 2026 对标）

> **原则**：基于 PNAS 论文 "两类皮层行波连接工作记忆与相关行为"，为 Tiandao 注入行波方向传播、优先级调度和双通道指令总线。

#### 论文核心发现

| 行波类型 | 频率 | 方向 | 功能 | 对应 Tiandao 模块 |
|---------|------|------|------|------------------|
| 前向 Theta 行波 | 2-6 Hz | 枕部→额部 | 记忆→动作转换 (r²=0.574) | `CorticalTravelingWaveBelt` |
| 后向 Beta 行波 | 14-32 Hz | 额部→枕部 | 动作后记忆更新 | `CorticalTravelingWaveBelt` |

#### 四模块体系

```
PNAS 论文分析                          Tiandao 优化实现
═══════════                            ════════════════════

① 行波检测与生成                        cortical_traveling_wave_belt.py
   FFT 相位梯度 → 方向判定               WavefrontSnapshot + derive_wavefront()
   行为时间预测 (r²=0.574)               predict_reaction_time()

② 行波感知 → 认知矩阵注入                cortical_wave_belt_adapter.py
   5阶段循环 (idle/pre_action/action      PROPAGATION_MODES 5种模式
   /post_action/reset)                    dispatch_plugin_by_wave()

③ 三线验证行波优先级调度                  wave_priority_scheduler.py
   θ前向→认知/神经/空间 CRITICAL          _compute_wave_priority()
   β后向→知识图谱 HIGH                    integrate_with_triple_verification()

④ 前馈/反馈双通道指令总线                frontback_command_bus.py
   θ前馈: visual→action (写)             send_feedforward(band=theta)
   β反馈: action→visual (读)             send_feedback(band=beta)
```

#### 关键联动

| 联动路径 | 效果 |
|---------|------|
| `CorticalWaveBeltAdapter` → `spatiotemporal_axis` | 行波速度/方向注入时空轴 |
| `WavePriorityScheduler` → `triple_line_verification` | 三线验证任务按 θ/β 波优先级排序 |
| `FrontBackCommandBus` → `SpatialClawAgent` | 前馈(θ)/反馈(β) 双通道空间推理 |
| `CorticalWaveBeltAdapter` → 认知矩阵 | 行波相位信息注入 attention modulation |

---

### 1.11 数字人呈现系统（新增 - 2026-06-16, Duix.Avatar 对标）

> **原则**：基于 Duix.Avatar 开源数字人工具箱，桥接 Tiandao 认知状态驱动的抽象几何形象与写实 3D 人脸渲染。

#### 两条互补的"形象哲学"

```
Tiandao 设计哲学                    Duix.Avatar 工程现实
═══════════════════                 ═══════════════════════════════════
"非克隆人脸, 让意识长出形象"          "精确克隆外貌+口型, 真实感优先"
SelfGeneratedAvatar                  Duix.Avatar 3D Mesh + TTS + LipSync
  意识能量→发光强度                    照片→3D建模
  希尔伯特熵→碎形复杂度                 文本→TTS→口型同步
  frequency_spectrum→纹理签名           8种语言离线合成
```

#### 双模块体系

| 模块 | 文件 | 职责 |
|------|------|------|
| `DigitalHumanLipSyncMapper` | `common.L4_1_models.cognitive.digital_human_lip_sync_mapper.py` | Text→Phoneme→Viseme(13类)→BlendShape(4维)+30fps平滑时间线 |
| `DigitalHumanPresentationAdapter` | `common.L4_1_models.cognitive.digital_human_presentation_adapter.py` | 认知状态→3D Mesh参数+口型同步+TTS情感驱动+Duix Manifest |

#### 数据通路

```
SelfGeneratedAvatar.generate(state)    EmotionModulator.derive_emotion(state)
       ↓                                        ↓
  rgba 抽象几何 + AvatarState           EmotionProfile (pitch/speed/volume)
       ↓                                        ↓
  ┌────────────────────────────────────────────────────────────┐
  │  DigitalHumanPresentationAdapter                           │
  │                                                            │
  │  state_to_mesh_deformation():                              │
  │    energy    → skin_glow           (发光强度)                │
  │    entropy   → facial_complexity   (表情复杂度)              │
  │    purity    → color_saturation    (色彩饱和度)              │
  │    coherence → avatar_texture_blend (形象混合度)             │
  │    emotion   → brow_raise + cheek + pupil (面部表情)         │
  │                                                            │
  │  apply_lip_sync_to_mesh():                                 │
  │    VisemeFrame → jaw_open/lip_round/lip_width/tongue       │
  │                                                            │
  │  → MeshDeformationParams.to_duix_dict():                   │
  │    {blendshapes(ARFace9维), head(yaw,pitch), pupil, glow}  │
  └────────────────────────────────────────────────────────────┘
```

#### 关键联动

| 联动路径 | 效果 |
|---------|------|
| `SelfGeneratedAvatar` → `DigitalHumanPresentationAdapter` | 意识能量→面部发光, 熵→表情复杂度 |
| `EmotionModulator` → `DigitalHumanPresentationAdapter` | 8情感类型→TTS参数(pitch/speed/volume/vibrato) |
| `LipSyncMapper` → Mesh | Text→13类Viseme→4维BlendShape→口型同步时间线 |
| Adapter → `cognitive_state_to_duix_manifest()` | 完整Duix-compatible JSON manifest(相机/光照/表情/音频) |

---

### 1.12 天工Duix插件 + API客户端（新增 - 2026-06-16, Duix.Avatar 天工集成）

> **原则**：将 Duix.Avatar 的 4 个标准化 API 封装为天工可调度的"数字人执行插件"，实现"克隆→驱动→合成→清理"完整生命周期。

#### 双模块体系

| 模块 | 文件 | 职责 |
|------|------|------|
| `DuixAIAPIClient` | `common.L5_2_services.duix_api_client.py` | 真/mock双模式 4API封装(train/synthesize_audio/synthesize_video/cleanup)+session+GPU感知 |
| `TiangongDuixPlugin` | `common.L5_0_core.tiangong_duix_plugin.py` | 5状态机(训练→音频→视频→清理→完成)+意图自动推断+任务队列+pipeline |

#### 5状态机流程

```
created → [model_training] → audio_synthesis → video_synthesis → cleanup → completed
            ↓ need model?                                        ↓ cleanup
            训练10-20秒视频                                    清理临时文件
            生成数字人模型                                      释放存储空间
```

#### 意图自动推断

| 触发词 | 推断意图 | 场景 |
|--------|---------|------|
| `alert`/`warning`/`报警` | `alert_broadcast` | 天网智能预警播报 |
| `report`/`报告`/`summary` | `report_presentation` | 认知矩阵可视化呈现 |
| `knowledge`/`知识` | `knowledge_video` | 天书知识短视频生成 |
| 默认 | `reply` | 通用数字人语音回复 |

#### 关键联动

| 联动路径 | 效果 |
|---------|------|
| `DigitalHumanPresentationAdapter` → `TiangongDuixPlugin` | 认知状态(TTS emotion)→自动推断任务情感参数 |
| `DuixAIAPIClient` → Docker Duix 服务 | 真·离线4API调用(mock模式后备) |
| `TiangongDuixPlugin.batch_process()` | 批量文本→5状态机 pipeline→数字人视频 |
| `DuixAIAPIClient.mock=True` | 不依赖Duix服务, 纯本地验证 |

---

### 1.13 Webwright 浏览器适配器（新增 - 2026-06-16, Microsoft Webwright 对标）

> **原则**：采纳 Microsoft Webwright 的 "code-as-action 网页浏览" 范式，让天网的网页搜索从"静态爬取"升级为"可编程浏览"。

#### Webwright 核心哲学 × Tiandao

```
Webwright 设计                           Tiandao 实现
═══════════                                ════════════

"Code-as-Action"                          SpatialClawAgent + WebwrightAdapter
  LLM可在工作区中写脚本                      task分解 → 脚本生成(one-shot+tool) → 执行

"Workspace-as-state"                       report.json + final_script.py + tool.py
  持久化石件是代码+日志+截图                  完整 artifact 输出到 data/webwright_outputs/

"Flat prompt→observe→execute"            play_web_task(): 分解→生成→执行→验证
  读写端到端，易调试                       _decompose_task() 6种action类型

"Reusable CLI tools"                     craft_reusable_tool()
  参数化脚本可重复运行                       argparse 包装，支持 --origin --destination 等
```

#### 6种 web action 类型

| Action | Webwright 对应 | Tiandao 落地 |
|--------|---------------|-------------|
| `goto` | page.goto(url) | scrape_raw / mock_navigate |
| `search` | page.fill + keyboard.press | AnySearchAdapter.search() |
| `extract` | page.evaluate + querySelectorAll | WebScraperEngine.extract_links() |
| `fill_form` | page.fill + page.click | form_submitted |
| `click_and_get` | page.click + page.inner_text | 两步联合 |
| 通用 | 动态 Playwright 脚本 | generate_playwright_script() |

#### 关键联动

| 联动路径 | 效果 |
|---------|------|
| `WebwrightAdapter` → `AnySearchAdapter` | search action 复用天网统一搜索 |
| `WebwrightAdapter` → `WebScraperEngine` | extract action 复用爬虫引擎 |
| `WebwrightAdapter` → `SpatialClawAgent` | run_with_spatial_context() 空间感知+网页操作 |
| `craft_reusable_tool()` | 对标 Webwright `/webwright:craft`，参数化 CLI 工具 |

---

## 二、模块ID系统规范（Module ID System）

### 2.1 模块ID定义
每个模块必须拥有唯一的模块ID，格式为：
```
<namespace>.<module_path>.<sub_id>
```

示例：
```
common.L5_0_core.api                    # 包模块
common.L5_0_core.api.gateway          # 主模块
common.L5_0_core.api.gateway.v1        # 子模块/版本
common.L5_0_core.tools.registry.base    # 子模块
```

### 2.2 模块ID命名规范
- 必须使用全小写字母
- 使用点号（.）分隔层级
- 不允许使用下划线、连字符等特殊字符
- 必须以 `tiandao.` 开头
- 层级结构：包模块 → 主模块 → 子模块/版本

### 2.3 模块类型定义
```python
class ModuleType(Enum):
    CORE = "core"           # 核心模块
    PACKAGE = "package"     # 包模块
    SUBMODULE = "submodule" # 子模块
    UTILITY = "utility"     # 工具模块
    INTEGRATION = "integration" # 集成模块
```

### 2.4 模块注册要求
所有新增模块必须在 `module_id.py` 中注册：

```python
from .module_id import mid_register, ModuleType

# 注册模块
mid_register(
    module_id="common.L5_0_core.xxx.module",
    module_type=ModuleType.SUBMODULE,
    python_path="common.L5_0_core.xxx.module",
    description="模块描述",
    parent_id="common.L5_0_core.xxx",  # 父模块ID
    aliases=["别名1", "别名2"],     # 可选 - 重要！用于识别功能相似性
    dependencies=["common.L5_0_core.dependency.module"]  # 可选
)
```

### 2.5 模块导入规范
**必须使用以下三种导入方式之一：**

#### 方式1：使用模块ID常量（推荐）
```python
from common.L5_0_core import MID, mid_import

# 通过ID导入
gateway = mid_import(MID.CORE_API_GATEWAY)
```

#### 方式2：使用模块包导入
```python
# 从包结构导入（推荐）
from common.L5_0_core.api import APIGateway
from common.L5_0_core.tools import ToolRegistry
```

#### 方式3：使用根模块导入（向后兼容）
```python
from common.L5_0_core import APIGateway, ToolRegistry
```

**禁止使用的导入方式：**
```python
# ✗ 禁止直接导入根目录下的重定向文件
from common.L5_0_core.api_gateway import APIGateway  # 错误！

# ✓ 正确方式
from common.L5_0_core.api import APIGateway  # 正确
```

---

## 三、功能映射系统（重要！解决功能重复）

### 3.1 功能映射的概念
**核心问题**：AI看到两个文件名不同但功能相似的文件，会误认为是两个不同的功能，从而重复实现。

**解决方案**：建立**功能别名映射表**，让AI通过功能描述而非文件名来识别重复。

### 3.2 功能别名映射表示例
```python
# 功能映射表 - 记录所有功能及其别名
FUNCTION_ALIASES = {
    # 工具注册相关
    "tool_registry": [
        "工具注册表", "tool_register", "tools_manager",
        "工具管理器", "registry", "tool_manager"
    ],
    
    # API网关相关
    "api_gateway": [
        "API网关", "api_server", "api_interface",
        "网关", "接口服务"
    ],
    
    # 安全防御相关
    "security_defense": [
        "安全防御", "security", "defense",
        "安全保护", "defense_system"
    ],
    
    # 监控相关
    "monitoring": [
        "监控", "monitor", "watcher",
        "系统监控", "performance_monitor"
    ],
    
    # 训练相关
    "training": [
        "训练", "train", "learn",
        "模型训练", "model_training"
    ],
    
    # 存储相关
    "storage": [
        "存储", "storage", "save",
        "数据存储", "file_storage"
    ],

    # 自主学习与联网系统 (v6.0 新增)
    "tiandao_auto_master": [
        "自主学习主系统", "tiandao_auto_master", "auto_master",
        "三阶段学习", "视频刷学", "刷视频学习"
    ],
    "video_learning_engine": [
        "视频学习引擎", "video_learning", "视频概念提取",
        "视频观看", "concept_extraction"
    ],
    "log_analysis_engine": [
        "日志分析引擎", "log_analysis", "日志分析",
        "概念演化分析", "涌现概念检测", "关联图谱"
    ],
    "autonomous_exam_engine": [
        "自主考试引擎", "autonomous_exam", "自主出题",
        "自我考试", "多维自评分", "考试评估"
    ],
    "agent_surf_web": [
        "联网冲浪学习", "agent_surf_web", "surf_web",
        "联网学习", "web_surf", "web_learning"
    ],
    "hilbert_consciousness_space": [
        "Hilbert意识空间", "hilbert_consciousness", "希尔伯特空间",
        "意识空间", "born概率", "concept_superposition", "概念叠加"
    ],
    "concept_association": [
        "概念关联", "concept_association", "概念共现",
        "关联强度", "共现矩阵"
    ],
    "concept_to_language": [
        "概念到语言", "concept_to_language", "概念语言转换",
        "概念解码", "语言生成"
    ],
}
```

### 3.3 功能查找流程（AI必须遵循）
当AI需要实现某个功能时，必须执行以下查找流程：

```
1. 用户需求："实现工具注册功能"
         ↓
2. 提取功能关键词："工具注册"、"tool_registry"
         ↓
3. 查询功能别名映射表
   - "工具注册" → "tool_registry"
   - "tool_registry" → "common.L5_0_core.tools.registry"
         ↓
4. 检查模块ID注册表
   - 确认 "common.L5_0_core.tools.registry" 是否已注册
         ↓
5. 如果已注册 → 使用现有模块，不重复实现
   如果未注册 → 创建新模块，但必须先注册
```

### 3.4 避免功能重复的AI检查清单
在实现任何功能前，AI必须：

**第一步：理解用户需求**
- 明确用户要实现的功能是什么
- 提取功能关键词

**第二步：功能搜索（必须执行）**
```python
# 使用功能映射查找
from common.L5_0_core.module_id import get_registry

def find_function_by_description(description: str) -> Optional[str]:
    """根据功能描述查找模块ID"""
    registry = get_registry()
    
    # 1. 检查功能别名映射表
    for func_name, aliases in FUNCTION_ALIASES.items():
        if description in aliases or description.lower() in [a.lower() for a in aliases]:
            # 找到功能名，查找对应的模块ID
            module_info = registry.get(f"common.L5_0_core.{func_name}")
            if module_info:
                return module_info.module_id
    
    # 2. 直接搜索模块描述
    for module in registry.list_all():
        if description.lower() in module.description.lower():
            return module.module_id
    
    return None
```

**第三步：检查现有实现**
- [ ] 是否通过功能映射找到了现有模块？
- [ ] 该模块是否提供了所需功能？
- [ ] 能否通过扩展现有模块实现？

**第四步：如果需要新模块**
- [ ] 为新模块注册模块ID
- [ ] 添加功能别名到映射表
- [ ] 在正确的包目录下创建文件

---

## 四、文件组织规范

### 4.1 目录结构
```
tiandao/L5_0_core/
├── __init__.py              # 统一导出接口
├── module_id.py             # 模块ID注册表 + 功能别名映射表
├── _exports.py              # 导出层（可选）
├── [模块包1]/               # 模块包目录
│   ├── __init__.py
│   ├── submodule1.py
│   └── submodule2.py
├── [模块包2]/
│   └── ...
└── backup/                  # 备份目录（原始文件）
```

### 4.2 文件命名规范
- 所有Python文件必须使用小写字母
- 使用下划线分隔单词（如：`api_gateway.py`）
- `__init__.py` 文件必须包含正确的导入和导出
- 禁止在根目录创建与模块包同名的 `.py` 文件（会导致导入冲突）

### 4.3 禁止功能重复的文件命名
**同一功能禁止使用多个文件名：**
```
# ✗ 错误示例 - 同一功能使用多个文件名
tiandao/L5_0_core/tools/tool_registry.py      # 工具注册
tiandao/L5_0_core/tools/registry.py           # 工具注册（重复！）
tiandao/L5_0_core/tools/tools_manager.py      # 工具管理（重复！）

# ✓ 正确示例 - 一个功能一个文件名
tiandao/L5_0_core/tools/tool_registry.py      # 工具注册
tiandao/L5_0_core/tools/skill_system.py      # 技能系统（不同功能）
```

### 4.4 模块包结构
每个模块包必须包含：
```
module_package/
├── __init__.py          # 包导出文件（必须）
├── main_module.py       # 主模块实现
└── submodules/         # 子模块目录（可选）
    ├── __init__.py
    └── ...
```

---

## 五、__init__.py 规范

### 5.1 包级 __init__.py 要求
每个模块包的 `__init__.py` 必须：
1. 包含模块文档字符串
2. 导入所有公共接口
3. 定义 `__all__` 列表
4. 使用相对导入（`from .module_name import ...`）

### 5.2 根级 __init__.py 要求
`tiandao/L5_0_core/__init__.py` 必须：
1. 导入模块ID系统组件
2. 导入功能别名映射表
3. 包含懒加载机制（`__getattr__`）
4. 维护 `__all__` 列表
5. 提供向后兼容的导入接口

---

## 六、AI开发规范（重要）

### 6.1 新增模块时的AI行为准则
当AI需要添加新模块时，**必须**执行以下步骤：

1. **理解用户需求**
   - 明确用户要实现的功能是什么
   - 提取功能关键词

2. **功能搜索（必须执行，不能跳过）**
   - 查询功能别名映射表
   - 搜索模块ID注册表
   - 检查现有模块描述

3. **检查模块ID注册表**
   - 如果存在相关模块ID，检查是否满足需求
   - 如果不存在，**必须先注册模块ID**

4. **创建模块文件**
   - 在正确的模块包目录下创建文件
   - 遵循文件命名规范
   - 禁止创建功能重复的文件

5. **更新 __init__.py**
   - 在对应的 `__init__.py` 中添加导入
   - 更新 `__all__` 列表
   - 使用相对导入

6. **更新模块ID注册表和功能映射表**
   - 在 `module_id.py` 中添加新模块的注册
   - 添加功能别名到 `FUNCTION_ALIASES` 映射表
   - 指定正确的父模块ID

### 6.2 功能重复的AI检查清单
在实现任何功能前，AI**必须**完成以下检查：

**检查1：功能别名搜索**
```python
# 检查功能别名映射表
from common.L5_0_core.module_id import FUNCTION_ALIASES

# 用户需求："工具注册"
user_keywords = ["工具注册", "tool_registry", "registry"]

found_alias = None
for keyword in user_keywords:
    for func_name, aliases in FUNCTION_ALIASES.items():
        if keyword.lower() in [a.lower() for a in aliases]:
            found_alias = func_name
            break
    if found_alias:
        break

if found_alias:
    print(f"找到功能映射: {found_alias}")
    # 使用现有模块，不重复实现
else:
    print("未找到功能映射，需要检查模块注册表")
```

**检查2：模块描述搜索**
```python
# 搜索模块描述
from common.L5_0_core import get_registry

registry = get_registry()
results = registry.search("工具注册")

if results:
    print(f"找到 {len(results)} 个相关模块")
    for module in results:
        print(f"  - {module.module_id}: {module.description}")
```

**检查3：功能相似性判断**
即使没有精确匹配，也要检查功能相似性：
- [ ] 功能描述是否相似？
- [ ] 提供的接口是否重叠？
- [ ] 能否通过扩展现有模块实现？

### 6.3 模块查找优先级
AI在查找模块时，必须按以下优先级：

1. **功能别名映射表搜索**（最高优先级）
2. 检查 `module_id.py` 中的注册表
3. 检查对应的模块包目录
4. 检查 `__init__.py` 的导出列表
5. 最后才考虑创建新模块

### 6.4 模块编写后的测试与检查要求（必须执行）

每次完成**模块包拆分**或**模块文件编写**后，**必须**执行以下步骤：

#### 步骤1：语法错误检查
```bash
# 检查所有修改的Python文件语法
python -m py_compile src/common/L5_0_core/[模块路径].py
```

#### 步骤2：导入测试
```bash
# 测试模块是否可以正常导入
python -c "from common.L5_0_core import [模块名]"

# 测试包导入
python -c "from common.L5_0_core.[包名] import [模块名]"
```

#### 步骤3：功能重复检查（新增）
```bash
# 检查是否有功能重复的模块
python -c "
from common.L5_0_core import get_registry
registry = get_registry()

# 搜索相似功能
results = registry.search('工具注册')
if results:
    print(f'警告：发现 {len(results)} 个相似功能:')
    for m in results:
        print(f'  - {m.module_id}')
"
```

#### 步骤4：运行测试（如果有测试文件）
```bash
# 运行模块对应的测试文件
python tests/test_[模块名].py
```

#### 步骤5：核心模块导入验证
必须验证以下核心模块的导入功能：
```bash
# 验证 tools 模块
python -c "from common.L5_0_core import tools; print('tools OK')"

# 验证 api 模块
python -c "from common.L5_0_core import api; print('api OK')"

# 验证 security 模块
python -c "from common.L5_0_core import security; print('security OK')"

# 验证 skynet 模块
python -c "from common.L5_0_core import skynet; print('skynet OK')"

# 验证模块ID系统
python -c "from common.L5_0_core import MID, mid_import; print('MID system OK')"
```

#### 步骤6：语法检查报告
完成检查后，AI**必须**报告：
```
✅ 语法检查：通过/失败（列出失败文件）
✅ 导入测试：通过/失败（列出失败模块）
✅ 功能重复检查：通过/失败（列出相似模块）
✅ 核心模块验证：通过/失败（列出失败模块）
```

### 6.5 测试检查不通过的处理
如果测试检查失败，AI**必须**：
1. **立即停止**继续其他工作
2. **分析错误原因**：
   - 语法错误 → 修复语法
   - 导入错误 → 检查 `__init__.py` 导出
   - 功能重复 → 合并或选择正确的模块
   - 依赖错误 → 检查 `module_id.py` 注册
   - 路径错误 → 检查文件位置
3. **修复所有问题**
4. **重新执行测试检查**
5. **确认所有测试通过后才能继续其他工作**

---

## 七、向后兼容性

### 7.1 旧代码迁移
- 所有旧代码的导入方式仍然有效
- 通过 `__init__.py` 提供统一的导出接口
- 通过功能别名映射表支持多种功能名称

### 7.2 别名系统
- 支持为模块设置别名（多个名称指向同一功能）
- 可以通过功能描述快速定位模块
- 别名和功能映射在 `module_id.py` 中定义

---

## 八、文档更新要求

所有任务完成后**必须**更新相关文档，包括但不限于：
- 系统架构文档
- 系统设计文档
- 系统用户手册
- 系统维护手册
- 系统测试手册
- 系统部署手册
- 模块ID系统使用指南
- 功能别名映射表

---

## 九、规则变更记录

### 2026-06-29：基类共享与概念合并原则（v4.3 新增）

- **新增 1.0.1 节**：基类共享与概念合并原则
  - 四道查重关卡：功能映射+别名系统 → 相似概念检测 → 基类库检查 → 配置注册检查
  - 基类提炼五步流程：识别同概念族 → 提取共同逻辑 → 提炼基类到 foundation → 各实现继承基类 → 配置/别名/衍射区分方向
  - 四种机制限制重复实现：概念别名、配置注册、空壳衍射、基类库
  - 概念合并判定 5 维度：输入输出、核心逻辑、继承关系、概念边界、维护成本
- **对应规则**：project_rules.md 规则 33、AGENT_RULES.md 规则 J、CHECKLIST_IMPLEMENTATION.md 第 9 节
- **核心目标**：解决同概念多独立文件、概念变体膨胀、命名逃逸查重等问题

### 2026-06-21：自主学习主系统 v6.0 + 联网刷视频 + 日志分析 + 自主考试

- **自主学习主系统新增**：`scripts/tiandao_auto_master.py` — 三阶段端到端脚本
  - 阶段1 `VideoLearningEngine`：18类视频概念提取→Hilbert空间α混合注入→态演化，激活221+概念
  - 阶段2 `LogAnalysisEngine`：概念演化曲线分析→涌现概念检测(学习/量子/模型/情感)→关联图谱构建
  - 阶段3 `AutonomousExamEngine`：5维题型(记忆/推理/关联/自我认知/创造)→4维自评分(关键词命中/Hilbert激活/一致性/多样性)
- **模块注册**：`configs/modules/core_part11.yaml` — 自主学习系统+Hilbert意识空间+概念标签桥
- **功能别名新增**：`configs/modules/alias_part1.yaml` — 30+条自主学习相关别名(中英文)
- **功能映射更新**：`jgsj1.md` §3 FUNCTION_ALIASES — 新增8个功能条目
- **脚本关联**：`agent_surf_web.py`(联网冲浪+30轮概念扩散)、`exam_after_learn.py`(学习后考试)
- **核心认知特性发现**：自我认知题(85.8分)>创造题(81.4)>关联题(77.9)>记忆题(65.8)>推理题(55.0)
- **工程改进**：三元组概念扩展(221概念)、事实检索回答、30+中文动词停词过滤、4维自评分体系

### 2026-06-16：配置驱动全参数化 + 管道频率调度重构 + 认知矩阵自主形象闭环

- **配置驱动全参数化规则（1.8 新增）**：12 类参数强制从配置读取——模型维度/SNN/认知阈值/超时/Agent/管道频率/编排器时序/训练学习率/自我改进，禁止代码硬编码
- **system_config.yaml 扩展**：新增 `model_dimensions`/`snn`/`cognitive`/`timeouts`/`agent`/`self_improvement`/`orchestrator_timing` 7 个配置节
- **管道频率调度重构**：`PipelineScheduler` 改为 unified_core `_run_periodic_tasks()` 主循环驱动，算法管道不再使用独立线程（对齐规则 29 单循环互补架构）
- **认知矩阵自主形象闭环**：`SelfGeneratedAvatar`(energy/coherence/entropy→RGBA) + `SelfObservationBridge`(形象→认知注入) + `AvatarEvolutionTrainer`(种子向量梯度进化) + `MorphLibrary`(L0几何→L3人形)
- **实时推理训练优化**：新增 `SensoryCache`(共享帧缓冲去重)/`MultimodalFusionGate`(注意力门控融合)/`InferenceCache`(LRU推理缓存)
- **参考设计归档**：AnySearch Skill + Duix.Avatar → `services/third_party/` + `services/references/case_studies/`
- **统一搜索适配器**：`UnifiedSearchAdapter`(三层意图路由+批量并行+9域分类+LRU缓存)
- **终端 HUD**：`TiandaoHUD`(ANSI启动进度面板, `python scripts/start.py --hud`)
- **规则修复**：管道数 5→7 修正、配置文件层次结构重写、唯一权威声明层次化
- **模块计数**：780→781→785→789→792→796（本次会话累计新增 16 模块）
- **新增配置**：`system_config.yaml` 7 个新配置节

### 2026-06-16：三层配置体系 + 仿人脑8层模型架构 + Phase1/2 分流初始化
- **三层配置体系**：L1(`module_integration.yaml`) → L2(`modules/*.yaml` 45个) → L3(`_init_strategy.yaml` 策略配置)
- **模型架构配置驱动**：`_model_architecture.yaml` 定义8层91模块（感知→注意力门控→验证→认知→记忆巩固→循环验证→自动化→执行）
- **ModelArchitectureBuilder**：`importlib` 动态导入 + 实例化 + 组装为 `AssembledModel`（单优化器 + 端到端前向/反向传播）
- **Phase1/2 分流**：Phase1 同步 ~3s 返回（`is_ready=True`）；Phase2 后台并行按深度分组执行（`is_fully_ready=True`）
- **InitStrategyEngine**：读取 L3 策略 → `ThreadPoolExecutor` 按深度分组并行 → 结果回流 L2 → 汇总到 L1 → 持久化报告
- **TiandaoSystem 属性动态化**：移除 110+ 行 `self.xxx = None`，改为 `__getattr__` + 动态 `setattr`
- **新增状态位**：`system.is_ready` / `is_fully_ready` / `model_architecture` / `_startup_report`
- **配置文件归入**：`model_architecture.yaml` → `configs/modules/_model_architecture.yaml`
- **新增引擎**：`src/common/L5_0_core/init_strategy_engine.py`
- **新增配置**：`configs/modules/_init_strategy.yaml`、`configs/modules/_model_architecture.yaml`
- **新增代码**：`src/common/L5_0_core/model_architecture_builder.py`

### 2026-06-15：训练闭环实现：摄像头数据 → 主模型反向传播
- **训练闭环核心功能**：`PhysicalDataTrainer.step()` 新增主模型反向传播训练逻辑，调用 `TiandaoCoreModel.train_sensory_step()` + `optimizer.step()`，实现"启动和训练一体"。
- **主模型注入机制**：`PhysicalDataTrainer` 新增 `set_core_model(model, optimizer)` 方法，`TiandaoSystem._initialize_system()` 末尾自动注入主模型到训练器。
- **训练指标扩展**：`TrainStepMetrics` 新增 `model_recon_loss`、`model_latent_norm`、`model_trained` 字段，记录模型训练状态。
- **综合损失函数**：`loss = 1.0 - cycle_score + model_recon_loss * 0.5`，结合一致性验证和模型重建损失。
- **配置文件更新**：`configs/modules/_system_mount.yaml` 新增 `inject_core_model_to_trainer` 步骤（依赖 `tiandao_core_model` + `physical_trainer`）。

### 2026-06-15：统一模块集成编排 + 单例模式整合（方案B）
- **单例模式架构**：`IntegrationOrchestrator` 和 `TiandaoSystem` 都实现单例模式，消除多处独立创建实例导致的状态不一致
- **统一入口**：`IntegrationOrchestrator.get_system()` 成为获取系统实例的唯一正确方式
- **配置注入**：`TiandaoSystem._initialize_system()` 使用编排器的配置数据进行初始化验证
- **自动拓扑排序**：`IntegrationOrchestrator.__init__()` 自动计算 780+ 模块的初始化顺序
- **硬件自适应**：`IntegrationOrchestrator.__init__()` 自动检测硬件配置（当前：Redmi Book Pro 16 2025）
- **消除重复初始化**：所有地方（`stream_server.py`、`system_orchestrator.py`）都改用 `TiandaoSystem.get_instance()`
- **核心文件修改**：
  - `integration_orchestrator.py`：单例模式 + `get_system()` + 自动计算 init_order
  - `tiandao_system.py`：单例模式 + 配置注入
  - `stream_server.py`：使用 `TiandaoSystem.get_instance()`
  - `system_orchestrator.py`：使用 `TiandaoSystem.get_instance()`

### 2026-06-15：摄像头数据流修复 + 系统启动持续运行
- **摄像头采集线程数据流断裂修复**：`unified_hardware_pool.py` 的 `initialize()` 在摄像头验证成功后立即释放摄像头资源（`self._cap = None`），导致采集线程无法获取物理摄像头数据。修复为保持摄像头打开状态，不释放。
- **双重初始化保护**：`UnifiedHardwarePool` 新增 `_initialized`/`_started` 标志防止重复 `initialize()` 和 `start()` 调用，避免 Windows 访问违规崩溃（退出码 3221226356）。
- **采集状态定时日志**：`_capture_loop()` 改为每15秒打印采集状态（模式/帧数/错误数/循环数），而非每100次循环。
- **系统启动持续运行修复**：`scripts/start.py` 添加 `orch.run_forever()` 调用 + 兜底 `while True: sleep(5)` 循环，确保系统不会在启动后几十秒退出。
- **导入名称不匹配修复**：`initializers.py` 修复 `AttackSurfaceDefense` → `KGInjectionGate`，`UnifiedStorage` → `UnifiedStorageHub`。
- **IntegrationOrchestrator 子配置递归加载**：新增 `_import_dir` 处理和 `_merge_sub_config()` 方法，递归合并 `configs/modules/*.yaml`，修复模块注册数为 0 的问题。
- **数据目录重组**：音频情绪分类移至 `data/audio/`，文档图片移至 `data/images/documentation/`，演示快照移至 `data/demo_snapshots/`，知识库移至 `data/knowledge/`，HuggingFace 数据集片段移至 `datasets/hf_fragments/`，未引用目录归档至 `backups/`。
- **目录命名规范化**：`services_archive/` 重命名为 `services/`，新增 `services/implementations/`、`services/third_party/`、`services/references/` 子目录。
- **极简启动器**：新增 `启动.bat` 一键启动脚本，替代复杂的 PyInstaller 打包方案。

### 2025-06-12：感知反馈与数据流修复（多轮迭代）
- **摄像头黑屏修复**：`camera_eye.py` 添加连续失败恢复机制（5次失败→自动重启）、占位帧生成、帧数据空值保护
- **麦克风静音降级**：`audio_perception_loop.py` 添加麦克风设备自动选择（`_select_microphone`）、4次低能量后切换到60秒合成音频降级（`_force_synthetic_until`）、注入间隔从3s缩短到0.5s
- **设备管理器配置生效**：`device_manager.py` 添加 `summary` 汇总字段（camera/mic/speaker 活跃状态）和 `refresh_devices()`；`system_orchestrator.py` 修复设备状态从硬编码 device_id 改为 device_type 遍历判断
- **遥测数据链修复**：`stream_server.py` 在 `_warmup_system()` 中补上 DeviceManager 初始化+遥测推送+遥测心跳线程（每3s），解决仪表盘永远显示"离线"的根因
- **感知桥严重 Bug 修复**：`perception_bridge.py` 的 `_get_cached_system()` 原来每次都 `new TiandaoSystem()` 创建第二个孤立实例，修复为通过 `stream_server._get_system_singleton()` 获取主系统单例，注入间隔从5s优化到0.8s
- **新增感知→训练遥测桥接**：`perception_bridge.py` 新增 `_push_to_telemetry()` 方法，每0.8s将感知特征计算为 Hilbert 相干性/熵/纯度和液态神经元活动并推送到训练遥测（SSE→前端仪表盘）
- **模型注册表 Bug 修复**：`model_registry.py` 的 `register_models_from_config()` 识别权重注册表格式（有 type+path 无 module_path+class_name）并跳过；`_register_models_fallback()` 从全量 try/except 改为逐个 `_try_register()` 隔离故障
- **导航栏配置驱动**：`web_ui.yaml` 合并"摄像头"和"感知"为统一感知页面，fallback 导航栏同步更新
- **新增 API 端点**：`/api/devices/status` 设备状态、`/api/devices/refresh` 刷新设备

### 2026-05-12：添加模块ID系统规范
- 新增模块ID系统定义
- 新增模块注册要求
- 新增AI开发规范
- 新增向后兼容性说明

### 2026-05-12：添加测试与检查要求
- 新增模块编写后的测试与检查步骤
- 新增核心模块导入验证要求
- 新增测试检查不通过的处理流程

### 2026-05-12：添加功能映射系统（解决功能重复问题）
- 新增功能别名映射表概念
- 新增功能搜索流程
- 新增功能重复检查清单
- 新增模块查找优先级规范
对每个独立模块进行代码行数统计，确保单个模块的代码行数不超过500行。
每行代码一行不能超过100个字符，必须对该模块进行进一步的拆分与重构，直至所有模块均符合上述代码行数限制标准。

> **现有文件条款（2026-06-05）：** 截至本规则生效时已存在且语法正确、测试通过的
> 超限文件，不强制拆分。但禁止向已有超限文件中新增代码；新增功能必须写入新模块
> 文件，且新文件必须满足 ≤500 行 + ≤100 字符/行的约束。

### 2026-05-27：添加模块扁平化设计原则
- 新增主文件夹+扁平文件布局规范
- 新增子模块命名规范（子目录名_文件名.py）
- 新增禁止嵌套子包规则

### 2026-05-27：添加子模块依赖管理原则
- 新增禁止子模块间直接相互导入规则
- 新增禁止循环依赖规则（v2.0 修订：延迟导入已禁止，应提取共享到更底层）
- 新增统一入口导出规范
- 新增单向依赖链要求

### 2026-05-28：添加统一模块集成配置原则（1.7节）
- 新增单一权威配置 `configs/module_integration.yaml`（四合一架构：模块注册 + 拓扑 + 管道 + 初始化顺序）
- 所有模块的注册、依赖、初始化顺序、数据流全部通过配置驱动，消除 Python 代码中的硬编码
- 统一替代 `module_dependencies.json`、`modules.json`、`module_registry.yaml` 三个分散文件
- 新增拓扑排序自动生成 `init_order`，消除循环依赖风险
- 新增3档 `hardware_profiles`（RedmiBook/独显/低配）自动适配
- 新增 `integration_orchestrator.py` 集成编排器 + `verify_integration.py` 配置验证工具
- 强制规则：新增模块只需改 YAML，不需改 Python 代码

### 2026-05-28：添加模型目录特殊例外规则（基于 `src/common/L4_1_models/` 分析）
- 新增 `1.5.1 模型目录特殊例外`：允许 `models/` 下创建一级子目录
- 新增 `1.6.1 模型目录导入规范`：禁止子模块间直接相对导入（v2.0 修订：禁止延迟导入做补丁）
- 新增 `1.6.2 模型目录功能重复检测`：明确 `multimodal/` 与 `multimodal_fusion/` 视为功能重复
- 明确子目录命名要求：`cognitive`, `neural`, `snn`, `transformer`, `perception`, `multimodal`, `reinforcement_learning`
- 新增空目录清理要求：只有 `__init__.py` 的目录需在30天内填充或删除

### 2026-05-21：添加根目录命名强制规范
- 新增独立规则文件 `.trae/rules/directory-naming.md`（v1.1.0 扩展白名单）
- 新增根目录命名白名单（15 个唯一名称：`configs/`、`backups/`、`services/`、`requirements/` 等）
- 新增禁止别名表（`config/`、`backup/`、`output/`、`tools/` 等一律禁用）
- 目录迁移：`backup/` → `backups/`、`output/` → `logs/output/`、`tools/` → `scripts/`
- 删除 6 个空目录（`lib/`、`storage/`、`sessions/` 等）
- 新增 AI 会话开发前置三步检查清单
- 新增违规检测脚本 `scripts/check_directory_naming.py`
- **唯一权威配置目录：`configs/`**（详见 [CONFIG_DIRECTORY_UNIFIED_DESIGN.md](../../docs/CONFIG_DIRECTORY_UNIFIED_DESIGN.md)）

---

## 十、感知管道数据流完整性原则（2025-06-12 新增）

> **版本**：1.0.0 | **生效日期**：2025-06-12
> **状态**：🔴 强制执行

### 10.1 单例一致性原则

**致命 Bug 教训**：`perception_bridge.py` 的 `_get_cached_system()` 每次都 `new TiandaoSystem()` 创建第二个独立实例，导致虚拟屏感知数据注入到一个无人读取的意识矩阵中——相当于所有 PerceptionBridge 的感知数据全部丢弃。

**强制规则**：
```
✅ 感知管道必须使用 stream_server._get_system_singleton() 获取系统实例
✅ 所有注入点（Audio/Touch/Visual/PerceptionBridge）必须注入到同一个 TiandaoSystem 实例
❌ 禁止在感知管道中 new 新的 TiandaoSystem 实例
❌ 禁止使用全局缓存变量（_system_cache）绕过单例机制
```

### 10.2 感知→训练遥测桥接

**问题发现**：四路感知数据（摄像头/麦克风/触觉/虚拟屏）全部通过 `_consciousness.update()` 注入意识矩阵，但与训练管道控制器（`TrainingPipelineController`）完全脱节。前端仪表盘的 Hilbert/Liquid 指标一直为 0。

**修复方案**：在 `PerceptionBridge._push_to_telemetry()` 中将 256D 感知特征向量分区间计算：
- 前64维 → Hilbert 相干性（coherence）
- 64-128维 → Hilbert 纯度（purity）  
- 128-192维 → Hilbert 熵（entropy）
- 192-240维 → 液态神经元活动计数

**强制规则**：
```
✅ 所有新感知通道必须同时注入 _consciousness 和 遥测系统
✅ 感知特征向量必须使用统一的 256D 格式
❌ 禁止感知通道只注入意识矩阵而不推送到遥测
```

### 10.3 硬件设备退化策略

**问题发现**：麦克风即使设备存在也可能处于静音/低能量状态，但感知循环没有合成音频降级机制，导致波形永远不变。

**修复方案**：
- 连续 N 次低能量检测 → 自动切换到合成音频（`_generate_synthetic_audio()`）
- 设置 `_force_synthetic_until` 时间戳，到期后重新尝试真设备
- 摄像头连续 ≥5 次失败 → 自动重启设备

**推荐参数**：

| 设备 | 低能量阈值 | 连续失败次数 | 合成持续时间 |
|------|-----------|-------------|------------|
| 麦克风 | energy < 1e-8 | 4次 | 60秒 |
| 摄像头 | 读取失败 | 5次 | 重试3次后占位帧 |

### 10.4 配置文件格式检测

**问题发现**：`configs/model_registry.yaml` 是权重注册表格式（包含 `type`、`path`、`aliases`），但 `register_models_from_config()` 试图将其当作模型代码注册表（期望 `module_path`、`class_name` 等字段），导致批量报错。

**修复方案**：读取配置后先检测格式：
- 有权重注册表特征（`type` + `path` + 无 `module_path`） → 跳过，走降级注册
- 有模型注册表特征（`module_path` + `class_name`） → 正常注册

**强制规则**：
```
✅ 配置加载必须先检测格式，避免将不同格式的配置误解析
❌ 禁止不加格式判断就直接解析配置
```

---

## 十一、根目录命名快速参考（必读摘要）

> 完整规则见 [.trae/rules/directory-naming.md](directory-naming.md)

**核心约束**：项目根目录的目录命名只能使用白名单中的名称：

| 唯一名称 | ❌ 禁用别名 |
|---------|-------------|
| `configs/` | `config/`、`conf/`、`cfg/`、`settings/` |
| `docs/` | `doc/`、`documentation/` |
| `scripts/` | `script/`、`tools/` |
| `tests/` | `test/`、`testing/` |
| `logs/` | `log/` |
| `backups/` | `backup/` |
| `services/` | — |
| `requirements/` | `reqs/`、`deps/` |
| `examples/` | `example/`、`samples/`、`demo/` |
| `deployments/` | `deploy/`、`deployment/` |
| `tmp/` | `temp/`、`cache/` |
| `bin/` | `build/`、`dist/` |

**强制三步检查（每个 AI 会话开始前必做）**：
1. `Get-ChildItem -Directory` 列出根目录，对照白名单
2. `Grep "config/"` 等搜索源码中是否已存在某种拼写
3. 查阅 [configs/path_registry.yaml](../../configs/path_registry.yaml) 的权威路径声明

---

## 十二、统一训练系统架构（v3.0 合并版 — 2026-06-21 新增）

> **关联**: [docs/TRAINING_SYSTEM.md](../../docs/TRAINING_SYSTEM.md) |
> [project_rules.md](./project_rules.md#规则-27统一训练系统强制要求)

### 12.1 唯一权威

| 唯一命名 | 路径 | 性质 |
|---------|------|------|
| **统一训练配置** | `configs/unified_training.yaml` | 🔴 唯一权威，驱动 optimizer/scheduler/phases/loss_weights |
| **唯一训练器** | `src/common/L5_0_core/self_evolving_system.py`（`SelfEvolvingOrchestrator`） | 🔴 唯一训练循环，所有子系统共享同一 optimizer |
| **唯一 checkpoint** | `data/self_evolving/tiandao_main.pt` | 🔴 全系统权重 + optimizer + scheduler + Hilbert 状态 |
| **外观包装器** | `src/common/L5_0_core/unified_training_system.py`（`UnifiedTrainingSystem`） | 仅暴露 API，内部委托给 SEO |

### 12.2 历史教训：两套独立训练系统的危害

```
v1.x 问题: TrainerEngine / UnifiedSingularTrainer / AudioConsciousnessTrainer
           → 8 个训练孤岛，各自 optimizer，权重相互覆盖

v2.0 问题: UnifiedTrainingSystem + SelfEvolvingOrchestrator
           → 两套独立 optimizer，两套独立 checkpoint
           → 同一个 model 被两个优化器分别更新，权重仍相互覆盖

v3.0 解决: SelfEvolvingOrchestrator 读取 unified_training.yaml
           → 唯一 optimizer（7 个 param_groups）× 唯一 checkpoint × 唯一 Hilbert 状态
           → UnifiedTrainingSystem 改为外观包装器，内部复用同一 SEO 实例
```

### 12.3 7 个子系统统一纳入训练

| 组件 key | 类 | 参数量 | lr_scale 来源 |
|---------|---|--------|------------|
| `model` | `SelfAssemblingModel` | 1,265,433 | yaml `components[].lr_scale` |
| `bridge` | `TrainableConsciousnessBridge` | 133,383 | yaml |
| `vision_model` | `GenerativeVisionEncoder` | 754,307 | yaml |
| `spiking_cnn` | `SpikingCNN` | 224,384 | yaml |
| `four_head_attention` | `FourHeadAttention` | 84,676 | yaml |
| `universal_subspace` | `UniversalSubspace` | 634,256 | yaml |
| `jepa_encoder` | `JEPAEncoder` | 149,376 | yaml |
| **总计** | | **3,245,815** | 7 个 param_groups |

### 12.4 4 阶段循环训练（由 yaml phases 驱动）

```
train_step() 每步执行:
  phase = phases[_phase_index % len(phases)]  ← 轮询下一个阶段
  → lm_loss (语言建模, 权重 0.3~1.0)
  → consciousness_loss (Bridge 预测 Hilbert 指标, 权重 0.15~0.4)
  → vision_recon (视觉自编码器重建, 权重 0.05~0.15)
  → cross_align (跨模态对齐, 权重 0.02~0.05)
  → concept_alignment (概念投影一致性, 权重 0.05~0.2)
  → ext_module_* (扩展模块恒等变换, 权重 0.02)
  → loss_total = Σ(weight × sub_loss)
  → backward + clip_grad_norm + optimizer.step() + scheduler.step()
  → _phase_index++

scheduler: CosineAnnealingWarmRestarts(T_0=400, eta_min=base_lr×0.05)
```

### 12.5 统一 Checkpoint 格式

```python
# data/self_evolving/tiandao_main.pt（唯一 checkpoint）
{
    "step": N,
    "modules": {                  # 7 个子系统完整 state_dict
        "model": {...},
        "bridge": {...},
        "vision_model": {...},
        "spiking_cnn": {...},
        "four_head_attention": {...},
        "universal_subspace": {...},
        "jepa_encoder": {...},
    },
    "optimizer_state_dict": {...},  # 完整 optimizer 状态
    "scheduler_state_dict": {...},  # 完整 scheduler 状态
    "hilbert_state": {             # Hilbert 意识空间完整状态
        "state_vector": complex128[dim],
        "basis_vectors": [...],
        "concepts": [...],
        "dim": N,
    }
}
```

### 12.6 禁止行为

```
❌ 禁止在 self_evolving_system.py 外部创建 optimizer
❌ 禁止在 UnifiedTrainingSystem 中实现独立训练逻辑
❌ 禁止使用 unified_training.yaml 以外的训练配置文件
❌ 禁止使用 tiandao_main.pt 以外的 checkpoint 路径
❌ 禁止将 optimizer / scheduler 属性暴露给外部模块直接调用
```

### 12.7 验证命令

```bash
# 验证所有子系统同步更新（7/7 应为 ✅）
python scripts/test_unified_training.py

# 验证 yaml 配置读取
python -c "
from common.L5_0_core.self_evolving_system import SelfEvolvingOrchestrator
o = SelfEvolvingOrchestrator(load_existing=False)
print('phases:', [p['name'] for p in o._yaml_config.get('phases',[])])
print('components:', len(o._yaml_config.get('components',[])))
"
```