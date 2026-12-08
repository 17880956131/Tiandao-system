# 天道系统树架构 — 模块·模型·配置统一分工定位

> **版本**: v3.1
> **日期**: 2026-07-07
> **状态**: ⚠️ 部分过时（详见下方声明）
> **关联文档**: [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md) | [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) | [PYRAMID_DEPOSITION_ARCHITECTURE.md](./PYRAMID_DEPOSITION_ARCHITECTURE.md) | [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](./COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md) | [project_rules.md](../.trae/rules/project_rules.md)

> ## ⚠️ 架构演进声明（2026-07-25 更新）
>
> 本文档写于 v3.1 时期，部分"主模型"描述已**过时**。最新权威架构请参阅：
> [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)
>
> **核心变更**：
> - **主模型 = 全脑认知意识模型（WB-CCM）**，22脑区129组件的有机整体，由 `DynamicBrainAssembler` 装配
> - **`SelfAssemblingModel` 不再是"主模型"**，它只是脑区13（language_system）的一个语言组件
> - **魂魄架构**：魂=模型层（WB-CCM，BrainSoul包裹），魄=系统层（C4子系统+圆桌协议）
> - 本文档中所有"主模型 SelfAssemblingModel"的描述，应理解为"语言模型组件"
> - 本文档中"模型树"章节（§4）的"唯一主模型：SelfAssemblingModel"已失效，正确表述为"唯一主模型：WB-CCM"
>
> **仍有效的部分**：五棵树分工原则、C1/C2/C3/C4 分层、胼胝体通讯机制、配置树组织。

---

## 零、文档目的

本文档定义了**五棵树**：系统树、模型树、通讯协议树、配置树、概念归属树。五棵树回答了同一个问题：

> **这个功能/模块/算法应该放在哪里？系统之间怎么说话？模型之间怎么传信息？**

任何 AI 智能体或开发者在新增、修改、重构代码之前，必须先查本文档的相应树，确定目标位置和通讯方式。放错位置 = 架构债。

---

## 〇、三才四层架构（v3.0 新增 — 魂魄体分离）

> ⚠️ **本节是 v3.0 的核心变更**。项目从"单包七层"升级为"三包四层"。详见 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md)。

### 0.1 三才框架

```
魂（思维主体）= whole_brain/   全脑认知意识模型（CognitiveMatrixCore）
魄（形体功能）= tiandao/       天道系统（TiandaoSystem）
体（物理载体）= 硬件层          GPU/CPU/RAM
```

- **魂指挥魄**：模型决定"想什么"，系统执行"怎么跑"
- **魄管理体**：系统适配硬件，分配资源
- **魂不碰体**：模型不直接接触硬件，通过系统间接获取参数

### 0.2 四层架构

```
第4层：业务系统层（11个平级子系统）    src/systems/tianwang/  src/systems/tianshu/  ...
第3层：天道系统层（魄）               src/systems/tiandao/
第2层：模型层（魂）                   src/whole_brain/
第1层：共享基类层（根）               src/common/
```

### 0.3 三层工作模式

| 层 | 包 | 工作方式 | 拥有什么 | 类比 |
|----|-----|---------|---------|------|
| 共享层 | common/ | 金字塔下沉（造零件） | 基类+工具+组件 | 积木工厂 |
| 模型层 | whole_brain/ | 配置组装（搭积木） | 架构+状态+接口 | 设计图 |
| 系统层 | systems/tiandao/ | 调度驱动（开工厂） | 服务+调度+IO | 工厂运营 |

### 0.4 依赖方向（严格单向）

```
子系统(第4层) → systems/tiandao(第3层) → whole_brain(第2层) → common(第1层)
```

- whole_brain **不依赖** systems/tiandao（魂不需要知道魄的存在）
- systems/tiandao **依赖** whole_brain（魄加载魂）
- **所有人都依赖 common，common 不依赖任何人**

### 0.5 所有权与管理权分离

| 分类 | 归谁拥有 | 归谁管理 | 接口 |
|------|---------|---------|------|
| 数据（State） | 魂（模型） | 魄（系统） | get_state / set_state |
| 权重（Weights） | 魂（模型） | 魄（系统） | get_weights / set_weights |
| 参数（Params） | 魂（模型） | 魄+配置 | configure(config) |
| 逻辑计算 | 魂（模型） | 魂自己 | think() / learn() |
| 服务机制 | 魄（系统） | 魄自己 | load / save / schedule |
| 硬件适配 | 魄（系统） | 魄自己 | scan_hardware / allocate |

### 0.6 迁移状态（✅ 2026-07-06 已完成）

| 包 | 落地路径 | 状态 | 说明 |
|----|---------|------|------|
| foundation/ | `src/common/` | ✅ 已建 | 共享根落地为 `common/`（非 foundation/），含 L0~L5 七层 |
| whole_brain/ | `src/whole_brain/` | ✅ 已建 | assembler（registry+dynamic）+ interfaces（soul+state） |
| tiandao/ | `src/systems/tiandao/` | ✅ 已瘦身 | L4_0/L4_1/L5_0/L5_1/L5_2 全迁 common，仅留薄壳重导出 |

> ⚠️ **命名落地**：共享根实际命名为 **`common/`** 而非计划中的 `foundation/`；系统层落位 `src/systems/tiandao/`（与 11 个 C4 子系统并列）。详见 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) v2.0「迁移完成总览」。
> 兼容层：tiandao/ 保留重导出到 common/whole_brain，旧 import 路径仍可用。

---

## 一、七层金字塔总览（L0→L6，(x,y) 坐标命名）

> **注意**：七层架构是 common/ 和 systems/ **内部**的分层规范。三才四层架构是**顶层包**的分离。两者正交：七层管"代码抽象层次"，三才四层管"包的归属"。

> ⚠️ 历史命名：下方 L4 模块层中"主模型 SelfAssemblingModel (C2组件集合)"实际为脑区13语言组件，主模型 = WB-CCM。详见 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)。

```
              ┌────────────────────────────────────────────────────┐
  L6 业务层    │  C4 同级独立系统                                    │
  src/tianX/  │  天网/天书/天兵/天牢/天盾/天矛/天规/天劫/天工/天眼    │
              │  基类: BaseBusinessSystem                           │
              ├────────────────────────────────────────────────────┤
  L5 应用层    │  启动入口、编排器、API、系统管理、服务接口              │
  (5,*)       │  (5,0) core / (5,1) system / (5,2) services         │
              │  TiandaoSystem(单例) / SystemOrchestrator            │
              ├────────────────────────────────────────────────────┤
  L4 模块层    │  C3 功能模块 — 认知/感知/记忆/训练/安全/建模/引擎...   │
  (4,*)       │  (4,0) engines / (4,1) models                        │
              │  基类: BaseModule / BaseSecurityModule              │
              │  ┌─────────────────────────────────────────┐       │
              │  │ 主模型 SelfAssemblingModel (C2组件集合)  │       │
              │  │ L4_1_models/ 下，nn.Module 子类          │       │
              │  └─────────────────────────────────────────┘       │
              ├────────────────────────────────────────────────────┤
  L3 基类层    │  抽象骨架 — 可继承基类                               │
  (3,0)       │  BaseModule / BaseBusinessSystem / BaseStatefulMixin│
  L3_0_base/  │  BaseEntityManager / BaseWorldModel / BaseAgent ... │
              ├────────────────────────────────────────────────────┤
  L2 工具层    │  无状态工具函数、路径管理、校验器、事件总线            │
  (2,0)       │  不持有状态，不继承 BaseModule                        │
  tools/      │                                                      │
              ├────────────────────────────────────────────────────┤
  L1 定义层    │  纯数据: 类型、常量、枚举、dataclass                  │
  (1,0)       │  无逻辑，纯声明                                      │
  L1_0_definitions/│                                                      │
              ├────────────────────────────────────────────────────┤
  L0 适配层    │  PyTorch / numpy / opencv / 摄像头 / 音频封装        │
  (0,0)       │  外部依赖与硬件接口                                  │
  L0_0_adapters/   │                                                      │
              └────────────────────────────────────────────────────┘
```

**(x,y) 坐标命名规范**：
- **x**: 层级深度（0~6），对应七层架构
- **y**: 层内模块序号（0~N），同一层可有多个平级模块
- 目录格式：`L{x}_{y}_{name}`，如 `L4_0_engines/`, `L5_1_system/`

**单向下行规则**：L6 可依赖 L5→L0；L5 可依赖 L4→L0；...；L1 仅依赖 L0。禁止反向，禁止横向（同层 y 不同的模块间禁止直接依赖，需通过配置声明）。

---

## 二、系统树 — C4 业务系统 + 天道内部模块

### 2.1 src/ 顶层：11 个 C4 系统的树

```
src/
├── tiandao/                    ← 天道主认知系统 (C4, L6)
│   ├── L5_0_core/             ← L5 应用层 - 核心
│   │   ├── orchestrators/      编排器: SelfEvolvingOrchestrator...
│   │   ├── api/                API 接口
│   │   ├── command/            命令系统
│   │   └── ...
│   ├── L5_1_system/           ← L5 应用层 - 系统管理
│   │   ├── tiandao_system.py   TiandaoSystem 入口（单例）
│   │   ├── system_manager.py   系统管理器
│   │   └── initializers/       初始化组件
│   ├── L5_2_services/         ← L5 应用层 - 服务接口
│   ├── L4_0_engines/          ← L4 模块层 - 引擎（C3 功能模块）
│   │   ├── cognitive/          认知引擎: 认知矩阵/意识/认知蒸馏
│   │   ├── memory/             记忆引擎: 记忆存储/检索/遗忘
│   │   ├── perception/         感知引擎: 视觉/音频/多模态融合
│   │   ├── learning/           学习引擎: 训练编排/优化器管理
│   │   ├── safety/             安全引擎: 安全模块基础组件
│   │   ├── evolution/          进化引擎: 遗传算法/模因传播
│   │   ├── pipelines/          管道引擎: 数据管道/任务调度
│   │   └── desktop/            桌面引擎: 桌面交互/虚拟屏
│   ├── L4_1_models/           ← L4 模块层 - 模型
│   │   ├── base/               模型基类、路由、注册表
│   │   ├── cognitive/          认知模型族: 意识矩阵/世界模型/认知蒸馏
│   │   ├── neural/             神经网络族: CNN/RNN/Transformer/SNN
│   │   ├── multimodal/         多模态融合模型
│   │   ├── audio/              音频模型
│   │   ├── vision/             视觉模型
│   │   └── world_model/        世界模型实现族
│   ├── L3_0_base/             ← L3 基类层
│   │   ├── base_module.py      BaseModule 核心基类
│   │   ├── base_business_system.py BaseBusinessSystem
│   │   ├── cognitive/          认知核心基类
│   │   ├── memory/             记忆基类
│   │   ├── attention/          注意力基类
│   │   ├── knowledge/          知识基类
│   │   ├── language/           语言基类
│   │   ├── vision/             视觉基类
│   │   └── mixins/             Mixin 混入基类
│   ├── L2_0_tools/            ← L2 工具层
│   │   ├── infra/              基础设施工具
│   │   ├── training/           训练工具
│   │   ├── path_canon.py       路径管理
│   │   ├── plugins/            插件工具
│   │   └── ...
│   ├── L1_0_definitions/      ← L1 定义层
│   │   ├── config/             配置常量/配置加载器
│   │   ├── types/              类型定义(*_types.py)
│   │   ├── constants/          枚举/常量
│   │   └── permissions/        权限定义
│   └── L0_0_adapters/         ← L0 适配层
│       ├── external/           numpy/torch/opencv 封装
│       └── hardware/           摄像头/音频/网络/ADB
│
├── tianwang/                   ← 天网 (C4, L6)
│   ├── neuro_tianwang.py       感知/神经流模型
│   └── mcp_gateway.py          MCP 外部通信网关
│
├── tianshu/                    ← 天书 (C4, L6) — 样板系统
│   ├── collector.py            知识收集
│   ├── extractor.py            实体关系抽取
│   ├── fusion.py               知识融合
│   ├── storage.py              知识存储
│   ├── reasoning.py            推理引擎
│   ├── embedding.py            嵌入向量化
│   ├── config.py               系统配置
│   └── sync.py                 同步管理
│
├── tianbing/                   ← 天兵 (C4, L6)
│   └── tianbing_army.py        VM沙箱/执行代理军团
│
├── tianlao/                    ← 天牢 (C4, L6)
│   └── tianlao_prison.py       隔离/惩戒
│
├── tiandun/                    ← 天盾 (C4, L6)
│   └── tiandun_shield.py       防御加密
│
├── tianmao/                    ← 天矛 (C4, L6)
│   ├── tianmao_spear.py        主动探测
│   ├── virus_defense.py        反病毒编排
│   └── (anomaly_detector)      异常检测
│
├── tiangui/                    ← 天规 (C4, L6)
│   └── recursive_safety.py     递归安全约束
│
├── tianjie/                    ← 天劫 (C4, L6)
│   ├── scanner.py              文件扫描/清洗
│   └── scan_data.py            扫描数据类型
│
├── tiangong/                   ← 天工 (C4, L6)
│   ├── manus_executor.py       代码执行器
│   ├── ponytail_filter.py      马尾过滤器
│   └── work_monitor.py         任务监视器
│
└── tianyan/                    ← 天眼 (C4, L6)
    ├── neuro_guard.py          神经流轨迹安全守护
    └── visualizer.py           架构可视化
```

### 2.2 C4 系统间的调用规则

```
天X → import → common.L3_0_base    (永远合法：所有天字辈系统都继承 foundation 基类)
天X → import → common.L4_0_engines.xxx   (调用天道内部模块能力，合法但需注意耦合)
天X ↔ 天Y                            (禁止互相直接 import，通过圆桌协议间接协作)
天道 → 不 import → 天X               (通过配置注入或事件驱动调用天X)
```

---

## 三、通讯协议树 — 系统间与模型间的两层通讯架构

> **核心原则**：系统间用**圆桌协议**（平等协商），模型间用**胼胝体机制**（信息整合）。两层通讯各司其职，禁止混用。

### 3.1 通讯架构总览

> ⚠️ 历史命名：下方"L4 模块层 — 主模型与算法组件"中的"主模型"指 SelfAssemblingModel（脑区13语言组件），主模型 = WB-CCM。

```
┌───────────────────────────────────────────────────────────────────┐
│                    L6 业务层 — 11 个 C4 系统                        │
│  天道  天网  天书  天兵  天牢  天盾  天矛  天规  天劫  天工  天眼     │
└───────────────┬───────────────────────────────────┬───────────────┘
                │ 圆桌协议 (Round Table Protocol)   │
                │ 系统间平等协商 · 轮值议长 · 议题制 │
                ▼                                   ▼
┌─────────────────────────────────┐     ┌─────────────────────────┐
│         圆桌空间                 │     │   胼胝体机制 (模型间)     │
│  RoundTableSpace                │     │   Corpus Callosum        │
│  · 11 个席位 (Seat)             │     │   · 左半球：主认知模型    │
│  · 轮值议长 (Speaker)           │     │   · 右半球：感知运动模型  │
│  · 议题总线 (Topic Bus)         │     │   · 联合区：信息整合      │
│  · 共识机制 (Consensus)         │     │   · 纤维束：专用通道      │
└─────────────────────────────────┘     └─────────────────────────┘
                ▲                                   ▲
                │ 系统调用模型通过圆桌转发           │ 模型属于系统内部
┌───────────────┴───────────────────────────────────┴───────────────┐
│                    L4 模块层 — 主模型与算法组件                     │
│           SelfAssemblingModel · SNN · 世界模型 · ...              │
└───────────────────────────────────────────────────────────────────┘
```

**关键区分**：

| 维度 | 圆桌协议（系统间） | 胼胝体机制（模型间） |
|------|:-----------------:|:-------------------:|
| **通讯主体** | C4 独立系统（11个） | 模型/组件（同系统内） |
| **地位关系** | 完全平等，轮值议长 | 偏侧化分工，整合输出 |
| **通讯粒度** | 粗粒度：完整任务/事件 | 细粒度：张量/激活/梯度 |
| **实时性** | 异步，秒~分钟级 | 同步，毫秒~秒级 |
| **可靠性** | 强一致，共识机制 | 弱一致，容错性高 |
| **类比** | 国家间的外交会议 | 大脑左右半球的神经连接 |
| **位置** | `src/systems/tiandao/L5_0_core/round_table/` | `src/common/L4_0_engines/modeling/corpus_callosum/` |

---

### 3.2 圆桌协议 — 系统间平等协商

> **设计理念**：11个C4系统地位平等，没有谁控制谁。通过"圆桌会议"的方式协调——有议题就上会讨论，达成共识就执行，达不成就各干各的。

#### 3.2.1 核心概念

| 概念 | 英文名 | 含义 |
|------|--------|------|
| **圆桌空间** | `RoundTableSpace` | 所有系统共享的通讯空间，单例 |
| **席位** | `Seat` | 每个系统在圆桌上的位置，有独立的输入/输出队列 |
| **议题** | `Topic` | 系统间通讯的基本单位，含类型、数据、发起者、优先级 |
| **轮次** | `Round` | 消息处理的周期，每个轮次所有系统都有发言机会 |
| **议长** | `Speaker` | 轮值议长，负责当前轮次的议程管理（轮值制） |
| **共识** | `Consensus` | 多系统决策的结果，分为：一致通过/多数通过/议长裁定 |

#### 3.2.2 五层协议栈

```
Layer 5: 决策层 — 共识机制（投票/仲裁/表决）
Layer 4: 议程层 — 轮值议长 + 议题排序 + 时间分配
Layer 3: 会话层 — 议题订阅/发布 + 请求-响应模式
Layer 2: 数据层 — 统一消息格式 RoundTableMessage
Layer 1: 物理层 — 共享内存 / 消息队列 / 网络套接字（可插拔）
```

**Layer 2 消息格式**（`RoundTableMessage`）：

```yaml
message_id: "rt-20260702-0001"
topic: "perception.new_visual_data"    # 议题名，点分层级
priority: 3                             # 0=紧急 ~ 5=低优先级
round: 42                               # 所属轮次
from: "tianwang"                        # 发起系统
to: ["tiandao", "tianshu"]              # 目标系统（空=广播）
payload:                                # 业务数据
  image_id: "img_001"
  features: [...]
timestamp: 1782966513.23
ttl_rounds: 10                          # 存活轮次
consensus: "pending"                    # pending/accepted/rejected
```

#### 3.2.3 运行模式

**模式1：广播模式**
```
天网 → 圆桌空间（广播"感知数据就绪"）
       ↓
   所有订阅了该议题的系统收到消息
   天道处理认知
   天书存入知识库
   天眼检查安全
```

**模式2：请求-响应模式**
```
天兵 → 圆桌空间（请求"执行方案审批"）
       ↓
   天道 + 天规 + 天盾 三方审议
       ↓
   议长汇总共识，返回结果
       ↓
天兵根据共识结果执行
```

**模式3：轮值议长制**
```
第1轮：天道任议长 → 主持全局议程
第2轮：天网任议长 → 主持感知相关议题
第3轮：天规任议长 → 主持安全相关议题
...
议长权力：议程排序、时间分配、打破平局
议长限制：不能否决其他系统的提案，只能排序和裁断
```

#### 3.2.4 共识机制

| 共识级别 | 适用场景 | 通过条件 |
|---------|---------|:-------:|
| **一致通过** | 安全相关、全局配置变更 | 所有相关系统都同意 |
| **多数通过** | 普通任务协调 | >50% 相关系统同意 |
| **议长裁定** | 紧急情况、僵局打破 | 轮值议长决定，但事后需复议 |
| **各自行动** | 无共识时 | 各系统按自己判断行动，互不干涉 |

#### 3.2.5 11个系统的席位与职责

| 系统 | 席位编号 | 主要议题领域 | 议长轮值主题 |
|------|:-------:|-------------|-------------|
| 天道 | 0 | 认知、协调、全局 | 全局议程主持 |
| 天网 | 1 | 感知、数据流、外部接入 | 感知数据协调 |
| 天书 | 2 | 知识、记忆、推理 | 知识共享与对齐 |
| 天兵 | 3 | 执行、操作、代理 | 任务执行协调 |
| 天牢 | 4 | 隔离、惩戒、管控 | 安全事件处置 |
| 天盾 | 5 | 防御、加密、保护 | 防御策略协调 |
| 天矛 | 6 | 主动防御、探测 | 主动响应决策 |
| 天规 | 7 | 安全约束、规则 | 规则更新与合规 |
| 天劫 | 8 | 扫描、清洗、审计 | 系统健康审计 |
| 天工 | 9 | 建造、任务生成 | 工程任务规划 |
| 天眼 | 10 | 轨迹、流安全、可视化 | 全系统状态监控 |

---

### 3.3 胼胝体机制 — 模型间信息整合

> **设计理念**：借鉴大脑胼胝体连接左右半球的机制——每个模型有自己的专长（偏侧化），通过胼胝体传递信息、互补短板、整合输出。

#### 3.3.1 核心概念

| 概念 | 英文名 | 含义 |
|------|--------|------|
| **胼胝体** | `CorpusCallosum` | 模型间的通讯桥梁，负责信息传递与同步 |
| **半球** | `Hemisphere` | 每个模型是一个"半球"，有独立的计算和状态 |
| **联合区** | `AssociationArea` | 信息整合的中间层，对传递的信息进行加工 |
| **纤维束** | `Tract` | 具体的通讯通道（按功能分类的专用通道） |
| **偏侧化** | `Lateralization` | 每个模型有自己的专长领域 |
| **整合输出** | `IntegratedOutput` | 多模型信息整合后的最终结果 |

#### 3.3.2 五层机制栈

```
Layer 5: 整合层 — 多模型信息整合与决策（注意力/门控/投票）
Layer 4: 同步层 — 状态同步与对齐（训练/推理时的状态同步）
Layer 3: 门控层 — 信息传递的门控（什么信息、何时传递、传递多少）
Layer 2: 编码层 — 信息的编码与解码（不同模型的表征空间转换）
Layer 1: 连接层 — 物理连接（直接调用 / 消息传递 / 共享张量）
```

#### 3.3.3 偏侧化分工示例

> ⚠️ 历史命名：此处"主模型"指 SelfAssemblingModel，实际为脑区13语言组件。主模型 = WB-CCM。

以主模型的认知与感知为例：

```
左半球（认知模型）          胼胝体           右半球（感知模型）
───────────────       ─────────────       ───────────────
· 语言理解             ← 语义纤维束 →       · 视觉编码
· 逻辑推理             ← 推理纤维束 →       · 听觉编码
· 抽象思维             ← 抽象纤维束 →       · 空间感知
· 符号运算             ← 符号纤维束 →       · 运动规划
· 序列处理             ← 时序纤维束 →       · 并行处理
       │                       │                       │
       └─────────── 联合区（信息整合） ───────────────┘
                           │
                     整合后的输出
```

**胼胝体不是"总线"，而是"转换器+过滤器+整合器"**：
1. **转换器**：把左半球的表征转成右半球能理解的格式
2. **过滤器**：不是所有信息都传，只传相关的、重要的
3. **整合器**：两边的信息合在一起，形成统一的认知

#### 3.3.4 纤维束分类

按功能划分的专用通讯通道：

| 纤维束 | 英文名 | 传递内容 | 方向 |
|-------|--------|---------|:----:|
| **视觉纤维束** | `VisualTract` | 视觉特征、图像表征 | 感知→认知 |
| **听觉纤维束** | `AuditoryTract` | 声学特征、语音表征 | 感知→认知 |
| **语义纤维束** | `SemanticTract` | 语义向量、概念激活 | 双向 |
| **运动纤维束** | `MotorTract` | 动作指令、运动规划 | 认知→执行 |
| **注意纤维束** | `AttentionTract` | 注意力权重、聚焦位置 | 双向 |
| **记忆纤维束** | `MemoryTract` | 记忆检索结果、编码状态 | 双向 |
| **情感纤维束** | `AffectTract` | 价值评估、情绪状态 | 双向 |
| **元认知纤维束** | `MetaCognitiveTract` | 置信度、自我监控信号 | 双向 |
| **下纵束**（枕颞束） | `InferiorLongitudinalTract` | 同侧长程联络：视觉表征 → 语义/记忆表征 | 同侧内（不跨半球） |

> **下纵束（ILF）与上表 8 条胼胝体纤维束的本质区别**：
> 上表 8 条均为**跨左右半球**的联络纤维（感知半球 ↔ 认知半球），而下纵束是
> **同侧半球内长程联络**（枕叶视觉 → 颞叶记忆/语义中枢，见 3.3.6 节），
> 它让"看到的"与"记住了/认识的"直接对接，是物体识别、视觉记忆编码、
> 语义关联的关键通路。因不跨半球，**不参与左右半球门控的 `transmit()`**，
> 接入时走 `get_tract("inferior_longitudinal").forward()` 直达。

#### 3.3.5 门控机制

不是所有信息都要传到对侧，胼胝体有三层门控：

```
输入门控 ──→ "这条信息对侧需要吗？"
                ↓
强度门控 ──→ "传多少过去？全部/摘要/仅关键特征？"
                ↓
时序门控 ──→ "什么时候传？现在/延迟/批量？"
```

**门控的意义**：
- 减少通讯开销（不传无用信息）
- 保持各半球的独立性（不是完全同步）
- 保护每个模型的专长领域（不被对侧干扰）

#### 3.3.6 下纵束（枕颞束）— 同侧长程联络层

下纵束（Inferior Longitudinal Fasciculus，ILF）是大脑内连接**枕叶（视觉皮层）→
颞叶（记忆/语义中枢）**的**同侧半球内**长程联络纤维束。它让"看到的"与
"记住了/认识的"直接对接，是物体识别、视觉记忆编码、语义关联的关键通路。

在系统中的映射（`InferiorLongitudinalTract`）：

| 解剖位置 | 系统表征 | 说明 |
|---------|---------|------|
| 枕叶视觉皮层 | `visual_encoded` （视觉编码器输出，feature_dim 128~2048） | 输入侧（同侧） |
| 颞叶记忆/语义中枢 | `semantic_embedding` + `memory_embedding` | 输出侧（同侧） |
| 纤维束本体 | `inferior_longitudinal` （第 12 条标准纤维束） | 不跨左右半球 |

**与胼胝体 8 条跨半球纤维束的本质区别**：

| 维度 | 胼胝体纤维束（3.3.4 表） | 下纵束 |
|------|-------------------------|-------|
| 半球关系 | 跨左右半球（感知半球 ↔ 认知半球） | 同侧内长程（枕叶 → 颞叶，不跨） |
| 接线方式 | `transmit(source, target)`（需注册并激活左右半球） | `get_tract("inferior_longitudinal").forward()` 直达 |
| 生理功能 | 左右脑互通、认知整合 | 看到的 → 记住了/认识的 |

**真实表征转换（非占位）**：
1. 视觉特征向量 → L2 归一化
2. 投影到语义记忆空间（`semantic_dim=512`，与 `SemanticBridge.d_model` 对齐）
3. 再投影为记忆检索码（`memory_dim=128`），供记忆/语义组件直接消费

**运行时接线**：`DynamicBrainAssembler._transmit_inferior_longitudinal()` 在
sensory_input 阶段 `_transmit_inter_region()`（跨半球胼胝体）之后调用，产出：
- `visual_semantic_vector`：底层语义（供语义/认知组件）
- `visual_memory_trace`：记忆检索码（供记忆/回写组件）
- `visual_memory_meta`：来源与维度元数据

从而打通"看到的 ↔ 记住了/认识的"闭环。

---

### 3.4 两层通讯的协同关系

#### 3.4.1 调用关系

> ⚠️ 历史命名：下方代码块中"天道主模型内"指 SelfAssemblingModel（脑区13语言组件），主模型 = WB-CCM。

```
C4系统（天网）
    │
    │ 1. 系统间通讯：走圆桌协议
    │    议题："感知数据就绪"
    ▼
圆桌空间 ───→ 转发给订阅系统（天道/天书/天眼）
    │
    │ 2. 天道收到议题后，内部模型间通讯：走胼胝体
    ▼
天道主模型内：视觉编码器 ←胼胝体→ 认知模块 ←胼胝体→ 世界模型
    │
    │ 3. 处理完成后，结果通过圆桌协议返回
    ▼
圆桌空间 ───→ 返回给天网（响应模式）
```

**禁止的模式**：
- ❌ 模型直接和其他系统的模型通讯（必须通过各自系统的圆桌席位）
- ❌ 系统间用胼胝体通讯（粒度不匹配）
- ❌ 模型间用圆桌协议（太重，性能不够）

#### 3.4.2 映射关系

| 圆桌协议概念 | 胼胝体机制概念 | 对应关系 |
|------------|--------------|---------|
| 席位 (Seat) | 半球 (Hemisphere) | 都是通讯主体 |
| 议题 (Topic) | 纤维束 (Tract) | 都是通讯通道 |
| 轮次 (Round) | 同步步长 (SyncStep) | 都是时间单位 |
| 共识 (Consensus) | 整合输出 (IntegratedOutput) | 都是决策结果 |
| 议长 (Speaker) | 联合区 (AssociationArea) | 都负责协调/整合 |

---

### 3.5 落地路径（从空壳到可用）

#### 阶段1：圆桌协议骨架（P0）
- [ ] 实现 `RoundTableSpace` 单例 + 席位管理
- [ ] 实现基础的发布/订阅模式
- [ ] 11个系统全部注册席位
- [ ] 至少1条真实业务流跑通（如：天网→天道的感知数据）

#### 阶段2：胼胝体机制骨架（P1）

> ⚠️ 历史命名：下条"主模型内视觉编码器..."中的"主模型"指 SelfAssemblingModel（脑区13语言组件），主模型 = WB-CCM。

- [ ] 实现 `CorpusCallosum` 基类 + 纤维束接口
- [ ] 主模型内视觉编码器与认知模块通过胼胝体连接
- [ ] 实现基础门控机制
- [ ] 至少2个模型组件通过胼胝体通讯

#### 阶段3：共识与整合（P2）
- [ ] 实现轮值议长机制
- [ ] 实现三级共识机制（一致/多数/裁定）
- [ ] 联合区信息整合
- [ ] 完整的端到端流程：感知→认知→行动

#### 阶段4：自治生长（P3）
- [ ] 新系统自动注册席位
- [ ] 新模型自动接入胼胝体
- [ ] 动态纤维束生长（根据使用频率）
- [ ] 自适应门控（根据信息重要性自动调整）

---

## 四、模型树 — 主模型内部的 C1/C2 组件归属

> ⚠️ **本节已部分过时**：v3.1 时期认为 SelfAssemblingModel 是"唯一主模型"。
> 实际上，**主模型 = 全脑认知意识模型（WB-CCM）**，包含22脑区129组件。
> SelfAssemblingModel 只是脑区13（language_system）的一个语言组件。
> 详见 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)。
> 下文沿用 v3.1 术语，仅作历史记录参考。

### 4.1 唯一主模型（v3.1 历史定义，已被 WB-CCM 取代）

天道系统有且仅有一个主模型：**`SelfAssemblingModel`**（`nn.Module` 子类）。

> ⚠️ 上述定义已过时。当前权威定义：主模型 = **WB-CCM（全脑认知意识模型）**，
> 由 `DynamicBrainAssembler` 装配22脑区129组件。`SelfAssemblingModel` 仅是脑区13组件。

`TiandaoCoreModel` 是历史静态版本，已淘汰。所有能力已提取为 4 个 Mixin，重定向到 SelfAssemblingModel。

### 4.2 主模型内部结构（历史称主模型，实为脑区13语言组件）

```
SelfAssemblingModel (nn.Module)                    ← L4: L4_0_engines/modeling/
│
├── C1 基础层 — 神经网络运算单元（nn.Module 内嵌层）
│   ├── Embedding          词嵌入
│   ├── Linear / Conv1d    线性/卷积
│   ├── LSTM / GRU         循环层
│   ├── MultiHeadAttention 多头注意力
│   ├── FFN / GELU         前馈/激活
│   ├── LayerNorm / RMSNorm 归一化
│   └── Dropout            正则化
│
├── C2 组件层 — 多层组合，完成一个子任务
│   ├── VisionEncoder                   视觉编码器
│   ├── AudioEncoder                    音频编码器
│   ├── FourHeadAttention               四头注意力
│   ├── SNNProcessor                    脉冲神经处理器
│   ├── UniversalSubspace               通用子空间
│   ├── JEPAEncoder                     世界模型编码器
│   ├── MoE (Mixture of Experts)        混合专家
│   ├── TrainableConsciousnessBridge    意识桥
│   ├── KnowledgeGraphEmbedding         知识图谱嵌入
│   ├── HilbertConsciousnessSpace       希尔伯特意识空间
│   └── GenerativeVisionEncoder         生成式视觉编码器
│
└── 训练管理器 — L5 运行时
    └── SelfEvolvingOrchestrator         找齐参数 → 组装优化器 → 训练循环 → 保存
        它训练以上 16 个 C2 组件，不是"7个子系统的编排器"
```

### 4.3 判断准则：这个组件属于主模型内部吗？（历史称主模型，实为脑区13语言组件）

> ⚠️ 历史命名：下表中"主模型内部 (C1/C2)"指 SelfAssemblingModel 内部，实际为脑区13语言组件内部。主模型 = WB-CCM。

| 问题 | 答案 | 定位 |
|------|------|------|
| 它能在一个 `forward()` 里被调用吗？ | 是 | **主模型内部 (C1/C2)** → `engines/modeling/` |
| 它有独立的 `initialize()/shutdown()` 吗？ | 是 | **C3 模块** → `engines/{domain}/` |
| 它有独立的 `src/tianX/` 目录和入口类吗？ | 是 | **C4 系统** → `src/tianX/` |

---

## 五、概念归属矩阵 — 变体爆炸治理

> **原则**：同概念先查此矩阵 → 有基类则继承，无基类则提炼到 L3 foundation。禁止在 L2/L4 层围绕同一概念创建多个独立实现。  
> **变体治理详情**：参见 [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](./CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) — 全项目变体扫描结果与基类提取合并执行方案。

### 5.1 算法概念 → 归属位置

| 概念 | 基类位置 (L3) | 实现位置 (L4) | 变体区分方式 | 已清理 |
|------|-------------|-------------|------------|:--:|
| **世界模型** | `common.L3_0_base/base_world_model.py` | `L4_1_models/world_model/` | 配置:`world_model_variants.yaml` | ✅ |
| **认知矩阵** | `common.L3_0_base/cognitive_core/base.py` | `L4_1_models/cognitive/` | 策略模式 | ✅ |
| **意识桥** | `common.L3_0_base/base_consciousness_modulated.py` | `L4_1_models/cognitive/` | 继承 `ConsciousnessModulatedMixin` | ⚠️ |
| **脉冲神经网络** | `common.L3_0_base/base_snn.py` | `L4_1_models/snn/` | 继承 `BaseSpikingNeuralNetwork` | ❌ |
| **注意力机制** | `common.L3_0_base/cognitive_attention/` | `L4_1_models/transformer/` | 继承 `SparseAttention` 基类 | ✅ |
| **元学习** | `common.L3_0_base/base_learning.py` | `engines/learning/` | `BaseMetaLearner` + 配置 | ❌ |
| **感知融合** | `common.L3_0_base/base_perception.py` | `engines/perception/` | 策略模式 | ❌ |
| **进化算法** | `common.L3_0_base/base_evolution.py`(待提炼) | `engines/evolution/` | `EvolutionEngine` 基类 | ❌ |
| **扩散模型** | `common.L3_0_base/`(待提炼) | `L4_1_models/diffusion/` | — | ⚠️ |
| **联邦学习** | `common.L3_0_base/`(待提炼) | `engines/learning/federated/` | — | ⚠️ |
| **记忆系统** | `common.L3_0_base/memory_system.py` | `engines/memory/` | `BaseMemorySystem` + 配置 | ✅ |
| **知识图谱** | `common.L3_0_base/knowledge/` | `engines/cognitive/` | `IKnowledgeGraph` 接口 | ✅ |
| **安全防护** | `common.L3_0_base/base_security_module.py` | `engines/safety/` | `BaseSecurityModule` | ✅ |
| **训练编排** | `common.L3_0_base/base_trainer.py` | `engines/learning/` | `BaseTrainer` + 管道 | ⚠️ |
| **代码生成** | `common.L3_0_base/`(待提炼) | `engines/agents/` | — | ⚠️ |

**图例**: ✅=已规范化 | ⚠️=部分规范化，仍有残留变体 | ❌=未规范化，存在显著变体爆炸

### 4.2 概念下沉四步法

```
发现同概念 ≥2 个实现
         ↓
Step 1: 提取公共接口/抽象方法 → common.L3_0_base/base_XXX.py
         ↓
Step 2: 各实现继承基类，只保留差异化逻辑
         ↓
Step 3: 用配置策略模式区分方向（YAML 中选择哪个实现）
         ↓
Step 4: 删除旧位置的独立副本，原位置留空壳代理（过渡期）
```

### 5.3 禁止的模式

```
❌ L4_1_models/cognitive/cognitive_matrix_v1.py
❌ L4_1_models/cognitive/cognitive_matrix_v2.py
❌ L4_1_models/cognitive/cognitive_matrix_enhanced.py
❌ L2_0_tools/models_cognitive/cognitive_matrix_hallucination_detection.py
❌ L3_0_base/models_cognitive/cognitive_matrix_feature_extraction.py
→ 正确: L3_0_base/cognitive_core/base.py (基类)
        L4_1_models/cognitive/cognitive_matrix.py (唯一实现)
        configs/modules/cognitive_matrix_variants.yaml (变体配置)
```

---

## 五、配置树 — 三层配置体系

### 5.1 配置层级与代码层的对应

```
代码层                                            配置层
═══════════════════════════════════    ═══════════════════════════════════════
L6 业务层  src/tianX/                 configs/modules/subsystems/tianX.yaml
L5 应用层  systems/tiandao/L5_0_core/  configs/layers/layer5_core/
L4 模块层  common/L4_0_engines/           configs/layers/layer5_engines/
L3 基类层  common/L3_0_base/        configs/layers/layer4_foundation/
L2 工具层  common/L2_0_tools/           configs/layers/layer3_toolkit/
L1 定义层  common/L1_0_definitions/       configs/layers/layer2_definitions/
L0 适配层  common/L0_0_adapters/          configs/layers/layer1_adapters/
═══════════════════════════════════    ═══════════════════════════════════════
全局                                   configs/module_integration.yaml  (核心)
                                       configs/module_registry.yaml     (注册)
                                       configs/shell_resolution.yaml   (空壳→真实)
```

### 5.2 配置文件的权威性

| 配置文件 | 权威级别 | 何时修改 |
|---------|:-------:|---------|
| `configs/systems/integration/module_integration.yaml` | **唯一权威** | 新增/删除模块时必须更新 |
| `configs/model/module_registry/_index.yaml` | 权威 | 新增模块时必须注册 |
| `configs/common/infra/shell_resolution.yaml` | 权威 | 空壳路径变更时更新 |
| `configs/layers/layers.yaml` | 索引 | 层结构变化时更新 |
| `configs/layers/layer1_adapters/*.yaml` | 权威 | L0 适配器变更 |
| `configs/layers/layer2_definitions/*.yaml` | 权威 | L1 类型/常量变更 |
| `configs/layers/layer3_toolkit/*.yaml` | 权威 | L2 工具模块变更 |
| `configs/layers/layer4_foundation/*.yaml` | 权威 | L3 基类新增/废弃 |
| `configs/layers/layer5_engines/*.yaml` | 权威 | L4 功能模块变更 |
| `configs/layers/layer6_runtime/*.yaml` | 权威 | L5 应用层变更 |

### 6.3 配置树结构

> ⚠️ 历史命名：下方代码块中"主模型路径绑定（self_assembling_model...）"指语言组件路径，主模型 = WB-CCM。

```
configs/
├── module_integration.yaml        ★ 核心：模块注册、拓扑、管道（唯一权威）
├── module_registry.yaml           ★ 模块ID注册表
├── shell_resolution.yaml          ★ 空壳→真实实现映射
├── system.yaml                    系统级配置
├── layers/                        层配置（按金字塔分）
│   ├── layers.yaml                顶层索引
│   ├── layer1_adapters/           L0 适配器 (9 yaml)
│   ├── layer2_definitions/        L1 定义 (1 yaml)
│   ├── layer3_toolkit/            L2 工具 (4 yaml)
│   ├── layer4_foundation/         L3 基类 (48 yaml)
│   ├── layer5_engines/            L4 模块 (9 yaml)
│   └── layer6_runtime/            L5 应用 (1 yaml)
├── training/                      训练相关配置
├── pipelines/                     管道配置
├── resources/                     资源配置
├── world_model/                   世界模型配置
├── process_flows/                 流程配置
├── hud/                           HUD 显示配置
├── tiandao_os/                    OS 层配置
├── archive/                       归档（旧版配置，不参与加载）
│   ├── modules_old/               旧模块配置
│   └── migration_old/             已废弃的迁移方案
├── dependency_registry.yaml       依赖注册
├── hardware_registry.yaml         硬件注册
├── model_registry.yaml            模型注册
├── weight_registry.yaml           权重注册
├── api_registry.yaml              API 注册
├── interface_registry.yaml        接口注册
├── alias_registry.yaml            别名注册
├── path_registry.yaml             ★ 路径注册（顶层权威，新增 systems/models 段）
│                                  # - paths 段：项目所有路径的唯一权威来源
│                                  # - systems 段：11 个 C4 系统路径绑定（tiandao/tianwang/...）
│                                  # - models 段：主模型路径绑定（self_assembling_model + 已淘汰壳）
│                                  # - deprecated 段：历史兼容
│                                  # 协同：module_registry.yaml（python_path）+ shell_resolution.yaml
├── path_spec.yaml                 路径规则（别名/前缀强制/禁止目录）
├── server_ports.yaml              服务端口配置（chat/sync/sensor 三服务 host/port）
├── model_capability_map.yaml      模型能力映射
├── world_models.yaml              世界模型族
├── integration_flow.yaml          集成流程
├── perception_subscriptions.yaml  感知订阅
├── consciousness_ensemble.yaml    意识集成
└── ...
```

---

## 六、分工定位速查 — 新增功能的决策树

### 6.1 我要新增一个功能/模块

```
Q1: 这个功能是独立的完整业务闭环吗？
    ├─ 是 → Q1a: 它是否需要独立 src/ 顶层目录？
    │         ├─ 是 → 创建 src/tianX/，继承 BaseBusinessSystem → L6
    │         └─ 否 → 放入 src/systems/tiandao/L5_0_core/ → L5
    └─ 否 → Q2

Q2: 这个功能是神经网络层或算法组件吗？
    ├─ 是 → Q2a: 它在一个 forward() 里能跑完吗？
    │         ├─ 是 → L4_0_engines/modeling/ 作为 C1 层或 C2 组件 → L4
    │         └─ 否 → L4_0_engines/{domain}/ → L4
    └─ 否 → Q3

Q3: 这个功能有多组件组合 + 独立生命周期吗？
    ├─ 是 → L4_0_engines/{domain}/，继承 BaseModule → L4
    └─ 否 → Q4

Q4: 这是一个基类/抽象/接口吗？
    ├─ 是 → common/L3_0_base/ → L3
    └─ 否 → Q5

Q5: 这是一个无状态工具函数吗？
    ├─ 是 → common/L2_0_tools/ → L2
    └─ 否 → Q6

Q6: 这是纯类型/常量/枚举吗？
    ├─ 是 → common/L1_0_definitions/ → L1
    └─ 否 → Q7

Q7: 这是外部依赖封装吗？
    └─ 是 → common/L0_0_adapters/ → L0
```

### 7.2 关键边界判断

> ⚠️ 历史命名：下表中"主模型内部 C1 层"指 SelfAssemblingModel 内部（脑区13语言组件），主模型 = WB-CCM。

| 场景 | 正确做法 | 错误做法 |
|------|---------|---------|
| 新注意力机制 | 放入 `L4_1_models/transformer/`，作为主模型内部 C1 层 | 创建独立"注意力子系统"目录 |
| 新世界模型变体 | 继承 `base_world_model.BaseWorldModel`，放 `L4_1_models/world_model/` | 在 `toolkit/` 或 `core/` 下新建独立文件 |
| 新安全策略 | 继承 `BaseSecurityModule`，放 `engines/safety/` | 在 `runtime/` 下新建独立实现 |
| 两个模块共享的工具 | 提取到 `toolkit/` 或 `common.L3_0_base/` | 两边各写一份 |
| 多个模块共用的 dataclass | 提取到 `definitions/types/` | 在各个模块内重复定义 |

---

## 八、下沉清单 — 当前仍需规范化的概念

基于 v20.0 审计结果，以下概念仍存在变体爆炸或重复定义：

### 8.1 算法概念变体（§5.1 中标记为 ❌/⚠️ 的）

| 优先级 | 概念 | 当前实现数 | 目标 | 预计操作 |
|:---:|------|:---:|------|---------|
| P0 | 脉冲神经网络 (SNN) | 23 个死 + ~10 个活 | 1 个基类 + ≤3 个实现 | 提炼 `BaseSpikingNeuralNetwork`，删除死树 23 文件 |
| P0 | 元学习/元认知 | 15 个实现 | 1 个 `BaseMetaLearner` + 策略配置 | 提炼基类到 `foundation/base_learning.py` |
| P1 | 感知融合 | 15 个实现 | 1 个 `BasePerceptionFusion` + 策略 | 统一到 `engines/perception/` |
| P1 | 意识桥 | 22 个实现，跨 16 目录 | 3 个 Mixin + 配置 | 合并到 `foundation/base_consciousness_modulated.py` |
| P1 | 进化算法 | 13 个实现 | 1 个 `BaseEvolutionEngine` | 提炼到 `foundation/`，合并到 `engines/evolution/` |
| P2 | 扩散模型 | 12 个实现，跨 11 目录 | 合并到单目录 | 移入 `L4_1_models/diffusion/` |
| P2 | 联邦学习 | 9 个实现，跨 9 目录 | 合并到单目录 | 移入 `engines/learning/federated/` |
| P2 | 代码生成 | 8 个实现 | 合并到 `engines/agents/` | 删除 `core/` 下旧副本 |

### 8.2 37 个高频重复类（v21.0 已下沉 37 个类）

以下类在 ≥4 个不同文件中独立定义，已通过类级手术下沉到 `definitions/`，core/ 下保留空壳重导出：

| 类名 | 份数 | 类型 | 下沉目标 | 状态 |
|------|:---:|------|---------|:--:|
| `EvolutionGene/Capsule/Event` 等 | 6 | dataclass | `definitions/types/evolution_types.py` | ✅ |
| `ExitCode/ErrorSeverity/TypedError` 等 | 10 | enum/exc | `definitions/types/opencli_runtime_errors.py` | ✅ |
| `ForgettingConfig` 等 | 12 | dataclass | `definitions/config/forgetting_config.py` | ✅ |
| `ConfigEntry/ConfigManager` | 2 | dataclass | `definitions/config/config_manager.py` | ✅ |
| `ExecutionResult/CodeTask/LearningEpisode` | 4 | dataclass | `definitions/types/programming_types.py` | ✅ |
| `KGEntity/KGRelation/RelationType` | 3 | dataclass/enum | `definitions/types/kg_self_builder_types.py` | ✅ |
| `CheckpointManager` | 7 | Enum | `definitions/constants/` | 待下沉 |
| `DeltaPackage` | 5 | dataclass | `definitions/types/delta_types.py` | 待下沉 |
| `TaskStatus` | 5 | Plain | `definitions/types/task_types.py` | 待下沉 |
| `ModuleInfo` | 5 | Enum | `definitions/types/module_types.py` | 待下沉 |
| `MigrationReport` | 5 | dataclass | `definitions/types/` | 待下沉 |
| *(其余)* | 4 | 混合 | 同上策略 | 待下沉 |

**操作原则**（v21.0 验证）：
1. 确定 L1_0_definitions/ 中有规范定义 → 将 core/ 版本转为 `from common.L1_0_definitions.xxx import ClassName` 空壳重导出
2. 每次只操作一个文件，验证 10 个 C4 系统全通过后再操作下一个
3. core/ 文件必须在其他文件被导入时保持符号不变（空壳重导出保证这一点）
4. 此方法无 ImportError 风险（已验证 6 个文件 37 个类全部通过）

---

## 九、架构健康指标

| 指标 | v15.0 | v21.0 | 目标 |
|------|:---:|:---:|:---:|
| 循环依赖环 | 未测 | **0** ✅ | 0 |
| L4 文件数 | 1309 | ~586 | <800 |
| Foundation 真正可继承基类 | 541→139 | 139 | ≤150 |
| 类继承 foundation 比例 | 6% | 6% | ≥30% |
| 死树模块 | 未测 | ~1737 | <1000 |
| 高频重复类(≥4份) | 81 | **37→类级下沉中** | <10 |
| 已下沉类定义(类级手术) | 0 | **37** | — |
| 概念变体爆炸数 | 50+ | ~40 | <20 |
| 已删后缀碎片 | 0 | **207** | — |
| 已删死树变体 | 0 | **106** | — |
| 本次会话累计 | 0 | **~370 文件 + 37 类 + 6 规整** | — |
| C4 系统全部就位 | ✅ | ✅ | ✅ |

---

## 十、顶层路径配置协同 — path_registry.yaml 顶层权威

> **设计目标**：未来所有新功能和文件调用通过路径配置文件自动分配读取使用，解决主系统、子系统、主模型的问题。
>
> ⚠️ 历史命名：此处"主模型"指 SelfAssemblingModel（脑区13语言组件），主模型 = WB-CCM。

### 10.1 配置文件协同关系

> ⚠️ 历史命名：下方代码块中"主模型路径绑定"指语言组件 SelfAssemblingModel 路径，主模型 = WB-CCM。

```
path_registry.yaml (顶层权威 — 按名查路径)
  ├── systems 段:    11 个 C4 系统路径绑定（path + entry_class + entry_file）
  ├── models 段:     主模型路径绑定（self_assembling_model + 已淘汰壳 redirects_to）
  ├── paths 段:      原有路径注册表（data_xxx / logs_xxx / config_xxx）
  └── deprecated 段: 历史兼容

module_registry.yaml (模块 ID 权威 — python_path)
  ├── modules[]:     每个 module_id → python_path（如 "common.L4_0_engines.xxx"）
  └── 协同:          path_canon.get_module_path(module_id) → 转换为文件路径

shell_resolution.yaml (空壳衍射 — shell_path → real_path)
  ├── resolutions:   空壳路径 → 真实实现路径映射
  └── 协同:          path_canon.resolve_shell(shell_path) → 返回 real_path
```

### 7.2 path_canon API — 统一入口（未来新功能唯一路径查询方式）

| API | 用途 | 示例 |
|-----|------|------|
| `get_system_dir(name)` | 按 C4 系统名取源码目录 | `get_system_dir("tianwang") → src/tianwang/` |
| `get_system_entry_file(name)` | 取入口文件完整路径 | `get_system_entry_file("tiandao") → tiandao_system.py` |
| `get_model_dir(name)` | 按模型名取目录（自动跟随 redirects_to） | `get_model_dir("tiandao_core_model") → self_assembling_model 路径` |
| `get_model_entry_file(name)` | 取模型入口文件 | `get_model_entry_file("self_assembling_model") → self_evolving_model.py` |
| `resolve_entity(name)` | **统一入口**（依次尝试 systems→models→paths→module_registry→shell） | `resolve_entity("tianwang") / resolve_entity("data_users_db")` |
| `get_module_path(module_id)` | 协同 module_registry.yaml | `get_module_path("xxx_id") → 读 python_path 并转文件路径` |
| `resolve_shell(shell_path)` | 协同 shell_resolution.yaml | `resolve_shell("空壳路径") → real_path` |

### 10.3 协同规则（path_canon 保持 L2 工具层定位）

```
path_canon（L2 工具层）
  ├── ✅ 纯读 YAML 配置文件（不 import Python 业务模块）
  ├── ✅ 无状态（除单例初始化加载的配置字典）
  ├── ✅ 不继承 BaseModule（L2 工具层不持有模块状态）
  └── 禁止 ❌ import L4/L5/L6 的任何 Python 业务类（避免循环依赖和层级违规）
```

---

## 十一、未来新功能调用路径自动分配

### 11.1 用法示例

> ⚠️ 历史命名：下方代码块中"# 2. 主模型查找"指语言组件 SelfAssemblingModel 查找，主模型 = WB-CCM。

```python
from common.L2_0_tools.path_canon import path_canon, resolve_entity

# 1. C4 系统级查找
sys_dir = path_canon.get_system_dir("tianwang")     # → src/tianwang/
sys_dir = path_canon.get_system_dir("天书")          # 中文名容错 → src/tianshu/
entry_file = path_canon.get_system_entry_file("tiandao")  # → tiandao_system.py

# 2. 主模型查找
model_dir = path_canon.get_model_dir("self_assembling_model")  # → self_evolving/
legacy_dir = path_canon.get_model_dir("tiandao_core_model")    # 自动跟随 redirects_to

# 3. 统一入口（不知道实体类型时）
p = resolve_entity("tianwang")                # → src/tianwang/（systems）
p = resolve_entity("self_assembling_model")   # → self_evolving/（models）
p = resolve_entity("data_users_db")            # → data/users.db（paths）
p = resolve_entity("web_static_root")          # → static 目录（paths）

# 4. 协同其他配置文件
p = path_canon.get_module_path("xxx_module_id")  # 读 module_registry.yaml
real = path_canon.resolve_shell("shell.python.path")  # 读 shell_resolution.yaml

# 5. 列举
systems = path_canon.list_systems()             # → ['tiandao', 'tianwang', ...]
models = path_canon.list_models(only_active=False)  # → ['self_assembling_model', 'tiandao_core_model']
```

### 11.2 新增 C4 系统时的配置步骤

```
Step 1: 在 path_registry.yaml 的 systems 段新增条目
         ↓
Step 2: 填写 path / chinese_name / entry_class / entry_file / base_class 字段
         ↓
Step 3: 在 module_registry.yaml 注册 module_id + python_path（可选，用于协同）
         ↓
Step 4: 代码中调用 path_canon.get_system_dir("新系统名") 即可自动分配路径
```

---

## 十二、关联文档索引

| 文档 | 用途 | 路径 |
|------|------|------|
| AGENT_RULES.md | 强制规则总入口 | `.trae/rules/AGENT_RULES.md` |
| project_rules.md | 30 条代码级强制规则 | `.trae/rules/project_rules.md` |
| SUBSYSTEM_RELOCATION_PLAN.md | C4 系统迁移详细计划 | `docs/completed/SUBSYSTEM_RELOCATION_PLAN.md` |
| layers.yaml | 金字塔层级配置索引 | `configs/layers/layers.yaml` |
| CHECKLIST_IMPLEMENTATION.md | 实现前后检查清单 | `.trae/rules/CHECKLIST_IMPLEMENTATION.md` |
| CODE_GOVERNANCE_PLAN.md | 代码治理中长期规划 | `docs/design/CODE_GOVERNANCE_PLAN.md` |
| **CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md** | **概念变体治理与基类提取合并方案** | `docs/design/CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md` |
| **MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md** | **主模型架构与重构文档** | `docs/design/MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md` |
| **SYSTEM_TREE_ARCHITECTURE.md** | **本文件 — 树架构统一定位** | `docs/design/SYSTEM_TREE_ARCHITECTURE.md` |

> ⚠️ 历史命名：上表中"主模型架构与重构文档"指 SelfAssemblingModel（脑区13语言组件）相关文档，主模型 = WB-CCM。

---

**记住五棵树**：

> ⚠️ 历史命名：下方"主模型内部"指 SelfAssemblingModel（脑区13语言组件）内部，主模型 = WB-CCM。

- **系统树** → 这个功能属于哪个 C4 系统？还是天道内部的 C3 模块？
- **模型树** → 这是主模型内部的 C1 层还是 C2 组件？还是训练管理器？
- **通讯协议树** → 系统间用圆桌协议还是模型间用胼胝体机制？
- **配置树** → 新增模块在哪个 YAML 注册？三层配置体系对应关系？
- **概念归属树** → 这个算法概念有没有基类？应该下沉到 L3 还是策略模式区分？

五棵树的交集就是**正确的文件位置和通讯方式**。
