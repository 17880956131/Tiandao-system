# 天道系统 Code Wiki

> ⚠️ **本文档已过时（v2.1.0 / 2026-06-26）**
>
> **权威版本请参阅**：[CODE_WIKI_CURRENT.md](CODE_WIKI_CURRENT.md)（v3.0.0 / 2026-07-28）
>
> 新版本已对齐三才四层架构（Soul/Body/Vessel 分离）、四级概念分级体系（C1-C4）、
> 10 大天字号 C4 业务系统清单、WB-CCM 全脑认知意识模型等最新代码结构。
>
> 本文件保留以兼容旧链接，后续维护请直接编辑 `CODE_WIKI_CURRENT.md`。

---

> **历史元信息**（v2.1.0）：
> **文档版本**：v2.1.0
> **更新日期**：2026-06-26
> **文档状态**：已批准
> **维护者**：天道系统架构组
> **关联规范**：[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、[CONFIG_DRIVEN_ARCHITECTURE.md](CONFIG_DRIVEN_ARCHITECTURE.md)

---

## 目录

1. [项目定位](#1-项目定位)
2. [模型-系统分离原则](#2-模型-系统分离原则)
3. [仓库概览](#3-仓库概览)
4. [五层金字塔架构](#4-五层金字塔架构)
5. [启动与运行链路](#5-启动与运行链路)
6. [主要模块职责](#6-主要模块职责)
7. [关键类与函数说明](#7-关键类与函数说明)
8. [配置、依赖与注册体系](#8-配置依赖与注册体系)
9. [数据流与核心管道](#9-数据流与核心管道)
10. [运行方式](#10-运行方式)
11. [测试、验证与维护命令](#11-测试验证与维护命令)
12. [开发导航](#12-开发导航)
13. [已知架构约束](#13-已知架构约束)
14. [相关阅读](#14-相关阅读)
15. [变更记录](#15-变更记录)

---

## 1. 项目定位

天道系统是一个以 **五层金字塔架构** 为核心的通用人工智能系统仓库。项目目标不是单点模型或单个应用，而是把硬件感知、数据采集、世界模型、认知推理、执行闭环、安全防御、持续学习、自我进化和多端交互整合为一个配置驱动的系统。

### 1.1 核心特征

| 维度 | 说明 |
|---|---|
| 系统类型 | Python 主导的多模块 AI 系统，包含 Web、桌面、移动端客户端 |
| 架构范式 | 五层金字塔架构 + 配置驱动模块集成 + 单向依赖 + 基类统一 |
| 核心入口 | `tiandao.main.main()` → `TiandaoSystem()` → 配置驱动初始化 |
| 模块规模 | `src/systems/tiandao/` 下约 1500+ 个 Python 文件 |
| 集成配置 | `configs/systems/integration/module_integration.yaml` 统一管理模块注册、拓扑、管道 |
| 核心目录 | `src/`、`configs/`、`data/`、`docs/`、`scripts/`、`tests/`、`client/`、`deployments/` |

### 1.2 设计哲学（五句话核心原则）

```
1. 不创建独立模块 — 优化现有、扩展现有、合并重复
2. 单向依赖 — 上层依赖下层，禁止反向，禁止循环
3. 基类统一 — tiandao.L3_0_foundation 是所有模块的根，不要自己重复发明
4. 依赖优先 — 遇到阻塞先解决依赖，再继续主线，禁止单线死磕
5. 模型-系统分离 — 算法组件是主模型的一部分，同级系统各自独立
```

---

## 2. 模型-系统分离原则

> **核心澄清**：本项目最容易混淆的概念就是"子系统"。算法组件≠子系统。

### 2.1 四级概念分级体系（C = Concept Level，禁止越级命名）

| 级别 | 名称 | 英文 | 定义 | 示例 |
|------|------|------|------|------|
| C1 | 层 | Layer | 单一神经网络运算单元 | Embedding层、Attention层、Conv层、FFN层 |
| C2 | 组件 | Component | 多个层组合，完成一个子任务，无独立生命周期 | 视觉编码器、SNN处理器、四头注意力、知识图谱嵌入 |
| C3 | 模块 | Module | 多个组件组合，有独立生命周期，继承 BaseModule | 认知模块、记忆模块、感知模块、推理模块 |
| C4 | 系统 | System | 独立顶层包/独立入口，完整输入输出闭环 | 天道、天网、天书、天兵、天牢、天盾、天矛、天规、天劫、天工、天眼 |

**命名约定**：天字命名 = C4同级独立系统。天道内部模块用功能描述命名，不用天字。

**判断口诀**：
- 叫"天X" → C4 同级独立系统
- 叫"XX模块" → C3 天道内部模块
- 能在一个 forward 里走完的 → 层或组件
- 有自己 initialize/shutdown 生命周期的 → 模块
- 有自己独立 `src/tianX/` 目录的 → 系统

### 2.2 同级独立系统清单（11 个C4系统）

| 系统 | 中文 | 路径 | 定位 | 级别 | 状态 |
|------|------|------|------|------|------|
| **Tiandao** | **天道** | `src/systems/tiandao/` | 主认知系统 | C4 系统 | ✅ 已存在 |
| **Tianwang** | **天网** | `src/systems/tianwang/` | 感知/视觉/网络 | C4 系统 | ✅ 已迁移 |
| **Tianshu** | **天书** | `src/systems/tianshu/` | 知识图谱与推理 | C4 系统 | ✅ 已独立 |
| Tianbing | 天兵 | `src/systems/tianbing/` | VM沙箱/执行代理 | C4 系统 | ⏳ 待迁移 |
| Tianlao | 天牢 | `src/systems/tianlao/` | 隔离/记忆/梦境 | C4 系统 | ⏳ 待迁移 |
| Tiandun | 天盾 | `src/systems/tiandun/` | 防御/加密 | C4 系统 | ⏳ 待迁移 |
| Tianmao | 天矛 | `src/systems/tianmao/` | 反病毒 | C4 系统 | ⏳ 待迁移 |
| Tiangui | 天规 | `src/systems/tiangui/` | 规则/安全约束 | C4 系统 | ⏳ 待迁移 |
| Tianjie | 天劫 | `src/systems/tianjie/` | 清洗/扫描 | C4 系统 | ⏳ 待迁移 |
| Tiangong | 天工 | `src/systems/tiangong/` | 执行/建造/任务监视 | C4 系统 | ⏳ 待迁移 |
| Tianyan | 天眼 | `src/systems/tianyan/` | 神经流轨迹监控/安全守护/可视化 | C4 系统 | ✅ 已迁移 |

### 2.3 主模型架构归属图

所有算法/神经网络组件，本质上都归属于**主模型架构**，不是独立系统：

```
TiandaoSystem（C4 系统）
  └─ 语言模型组件（SelfAssemblingModel，脑区13，非主模型）
       ├─ Embedding 层 ........................ (C1 层)
       ├─ VisionEncoder 视觉编码器 ............. (C2 组件)
       ├─ AudioEncoder 音频编码器 .............. (C2 组件)
       ├─ FourHeadAttention 四头注意力 ......... (C2 组件)
       ├─ SNNProcessor 脉冲神经处理器 .......... (C2 组件)
       ├─ UniversalSubspace 通用子空间 ......... (C2 组件)
       ├─ JEPAEncoder 世界模型编码器 ........... (C2 组件)
       ├─ TrainableConsciousnessBridge 意识桥 .. (C2 组件)
       ├─ MoE 混合专家 ......................... (C2 组件)
       ├─ KnowledgeGraph 知识图谱 .............. (C2 组件)
       └─ LM Head 语言模型头 ................... (C1 层)
```

### 2.4 SelfEvolvingOrchestrator 的真实定位

- ❌ 不是"7个子系统的编排器"
- ✅ 是**训练管理器**（类似 HuggingFace Trainer）
- 它的工作：找齐所有可训练参数 → 组装优化器 → 跑训练循环 → 保存 checkpoint
- 它训练的 16 个 components → 都是主模型的组件（C2），不是"子系统"（C4）

---

## 3. 仓库概览

### 3.1 顶层目录

| 路径 | 职责 |
|---|---|
| `src/systems/tiandao/` | Python 源码根目录，五层金字塔架构的主体代码 |
| `src/systems/tianshu/` | 天书（Tianshu）— 知识图谱与推理系统（与天道同级的独立系统） |
| `configs/` | 统一配置目录，包含模块集成、路径、API、权重、硬件等注册表 |
| `data/` | 运行时数据、知识图谱、状态、示例数据、数据库和生成物 |
| `docs/` | 项目架构、用户指南、安全、部署、设计规范等文档 |
| `scripts/` | 检查、验证、安装、测试、诊断和演示脚本 |
| `tests/` | 单元测试、系统测试、集成测试和性能测试 |
| `client/` | Web、Desktop、Mobile、Android 等多端客户端 |
| `deployments/` | API 服务、部署管理、生产启动相关脚本 |
| `services/` | 独立服务进程（聊天服务、同步服务、传感器服务、用户认证） |
| `requirements/` | pip 依赖分组配置 |
| `logs/` | 日志和运行输出目录 |
| `examples/` | 示例代码和演示脚本 |

### 3.2 `src/systems/tiandao/` 五层金字塔分布

| 层级 | 目录 | 文件数（约） | 职责摘要 |
|---|---|---:|---|
| Layer 1 | `adapters/` | 15 | 外部依赖封装与硬件适配（PyTorch, numpy, opencv, 摄像头, 音频等） |
| Layer 2 | `definitions/` | 44 | 纯数据定义、常量、类型、权限配置、版本信息 |
| Layer 3 | `toolkit/` | 70 | 无状态工具函数、通用算法、路径管理、校验器、事件总线 |
| Layer 4 | `foundation/` | 18 | 基类、抽象类、接口定义、mixins（所有模块的根） |
| Layer 5 | `engines/` | 1357 | 具体模块实现（认知、感知、记忆、推理、训练、建模等） |
| Layer 6 | `runtime/` | 34 | 应用层：启动入口、API、编排、系统管理、安全防御 |

> **注意**：五层金字塔架构实际包含 6 个目录（adapters→definitions→toolkit→foundation→engines→runtime），
> 其中 adapters 是第 0 层（外部依赖封装），runtime 是第 5 层（应用层）。

---

## 4. 五层金字塔架构

### 4.1 架构总览

```
        Layer 5: runtime（应用层）— 系统入口、API、编排、安全
        ═══════════════════════════════════════════════
        Layer 4: engines（模块层）— 具体功能实现
             ↑
        Layer 3: foundation（基类层）— tiandao.L3_0_foundation（抽象骨架）
             ↑
        Layer 2: toolkit（工具层）— 辅助函数、工具模块
             ↑
        Layer 1: definitions（定义层）— 类型定义、常量、枚举（纯数据）
             ↑
        Layer 0: adapters（适配层）— 外部依赖封装（numpy, torch, yaml — pip install）
```

### 4.2 单向依赖规则（硬约束）

| 层级 | 可依赖 | 禁止依赖 |
|------|--------|----------|
| adapters (L0) | 无（仅外部库） | L1_0_definitions/toolkit/foundation/engines/runtime |
| definitions (L1) | adapters | L2_0_tools/foundation/engines/runtime |
| toolkit (L2) | adapters, definitions | L3_0_foundation/engines/runtime |
| foundation (L3) | adapters, definitions, toolkit | L4_0_engines/runtime |
| engines (L4) | adapters, definitions, toolkit, foundation | runtime |
| runtime (L5) | 所有下层 | 无 |

**核心教训**：分层必须同时定义正向归属和负向依赖禁止。只定义每层"应该放什么"，
未定义"不能依赖什么"，会导致网状循环依赖。

### 4.3 各层详细说明

#### Layer 0: adapters — 外部依赖封装

**职责**：封装所有第三方库和硬件接口，提供统一的适配层。

- `adapters/hardware/` — 硬件适配器（摄像头、音频、传感器、网络、ADB、HDC、iOS）
- 自身不依赖任何项目内模块
- 所有硬件交互必须通过此层

#### Layer 1: definitions — 数据定义层

**职责**：纯数据定义、常量、类型、配置结构、权限级别。

- `definitions/config/` — 配置数据结构定义
- `definitions/constants/` — 路径常量、系统常量
- `definitions/types/` — 数据类、枚举、类型别名（40+ 种类型定义）
- `definitions/permissions/` — 权限级别与验证器
- `definitions/version.py` — 版本管理（从 VERSION.md 读取）
- 只能依赖 adapters，禁止 import 任何上层模块

#### Layer 2: toolkit — 工具层

**职责**：无状态工具函数、通用算法、路径管理、校验器、事件总线。

- `toolkit/path/` — 路径管理与解析
- `toolkit/math/` — 数学工具（李群等）
- `toolkit/dynamic_importer.py` — 动态导入
- `toolkit/event_bus.py` — 事件总线
- `toolkit/config_validator.py` — 配置验证
- `toolkit/safe_import.py` — 安全导入
- `toolkit/path_manager.py` — 路径管理器
- `toolkit/resource_loader.py` — 资源加载器
- 只能依赖 L0_0_adapters/definitions，禁止 import L3_0_foundation/engines/runtime

#### Layer 3: foundation — 基类层

**职责**：所有模块的根基类、抽象接口、Mixins。像 pip 包一样的本地依赖库。

**核心基类**：

| 基类 | 文件 | 职责 |
|---|---|---|
| `BaseModule` | `foundation/base_module.py` | 所有模块的根基类（生命周期、统计、钩子） |
| `BaseStage` | `foundation/base_stage.py` | 流水线阶段基类 |
| `BaseTrainer` | `foundation/base_trainer.py` | 训练器基类 |
| `BasePerception` | `foundation/base_perception.py` | 感知模块基类 |
| `BaseEnsemble` | `foundation/base_ensemble.py` | 集成投票基类 |
| `BaseModelEnsemble` | `foundation/base_model_ensemble.py` | 模型集成基类 |
| `BaseVisionEncoder` | `foundation/vision_encoder.py` | 视觉编码器基类 |
| `BaseToolRegistry` | `foundation/tool_registry.py` | 工具注册表基类 |
| `BaseMemorySystem` | `foundation/memory_system.py` | 记忆系统基类 |
| `BaseCognitiveCore` | `foundation/cognitive_core.py` | 认知核心基类 |
| `StepContext` | `foundation/base_context.py` | 步骤上下文 |
| `StepResult` | `foundation/base_context.py` | 步骤结果 |
| `ModuleMixin` | `foundation/base_mixin.py` | 模块 Mixin 基类 |
| `ModuleComposer` | `foundation/base_composer.py` | 模块组合器 |

**Mixins**：
- `LazyInitMixin` — 懒加载混合
- `HistoryMixin` — 历史记录混合

> 所有模块都应该从 foundation 层 import 基类，而不是在各自模块中重复定义。

#### Layer 4: engines — 模块层

**职责**：具体功能实现，是系统最大的一层。包含 22 个功能域。

**功能域划分**：

| 功能域 | 目录 | 模块数（约） | 核心职责 |
|---|---|---:|---|
| 认知 | `engines/cognitive/` | 116 | 注意力、记忆、感知、推理、意识、波监控 |
| 建模 | `engines/modeling/` | 505 | 神经网络、Transformer、SNN、世界模型、视觉模型 |
| 基础设施 | `engines/infra/` | 131 | 存储、注册、监控、日志、补丁、恢复、验证 |
| 智能体 | `engines/agents/` | 18 | Agent 运行时、策略、子智能体、执行器 |
| 数据 | `engines/data/` | 21 | 数据加载、数据集、预处理、自适应数据加载器 |
| 进化 | `engines/evolution/` | 15 | 进化算法、基因库、变异、适应度、连续学习 |
| 硬件 | `engines/hardware/` | 11 | 计算后端、设备管理、硬件池、硬件感知编码 |
| 安全 | `engines/safety/` | 13 | 对齐、守卫、安全防御、权限、病毒防御 |
| 桌面 | `engines/desktop/` | 10 | 虚拟桌面、HUD、天阶、操作系统交互 |
| 知识 | `engines/knowledge/` | 8 | 知识图谱、知识蒸馏、知识学习 |
| 语言 | `engines/language/` | 12 | 文本编码、分词、TTS、拼音、多模态 |
| 流水线 | `engines/pipelines/` | 22 | 数据管道、执行管道、空间认知、神经管道 |
| 插件 | `engines/plugins/` | 15 | 插件系统、插件SDK、各类插件 |
| 推理 | `engines/inference/` | 5 | 推理引擎、推理缓存、搜索适配 |
| 研究 | `engines/research/` | 10 | 液态神经元、SANA、OMO、MSA 等前沿研究 |
| STC | `engines/stc/` | 35 | 标准模板建造系统、自动化、硬件设计 |
| 通信 | `engines/communication/` | 3 | 分布式通信 |
| API | `engines/api/` | 5 | API 注册表、流服务器、知识库集成 |
| 感知 | `engines/vision/` | 5 | 视觉 IO、特征提取 |

> 只能依赖 L0_0_adapters/definitions/toolkit/foundation，禁止 import runtime。

#### Layer 5: runtime — 应用层

**职责**：系统入口、API 服务、编排器、安全防御、系统管理。

| 子模块 | 职责 |
|---|---|
| `runtime/system/` | 系统主类 TiandaoSystem、初始化器、生命周期管理 |
| `runtime/` | 集成编排器、自进化编排器、统一训练编排器、系统管理器 |
| `runtime/security/` | AI 安全防御、行为分析、完整性验证、告警系统 |
| `runtime/command/` | 命令系统 |
| `runtime/agent/` | Agent 运行时 |
| `runtime/api/` | API 层 |
| `runtime/skynet/` | 天网（Skynet）子系统 — 向后兼容代理，实际代码在 `src/systems/tianwang/` |

---

## 5. 启动与运行链路

### 5.1 系统启动流程

```
用户命令 → python -m tiandao.main
  ↓
main.py → 委托到 scripts/start.py
  ↓
IntegrationOrchestrator.get_system() 【统一入口】
  ├─ 加载 module_integration.yaml 配置
  ├─ 自动扫描并注册未注册的模块
  ├─ 验证配置完整性
  ├─ 创建 TiandaoSystem 单例
  └─ 注入配置数据到系统
  ↓
TiandaoSystem.__init__()
  ├─ Phase 1: 最小同步路径（~3s）
  │   ├─ 硬件扫描
  │   ├─ 集成编排器配置加载
  │   ├─ 模块发现
  │   ├─ 读取 system_mount 配置
  │   └─ 拓扑排序初始化步骤
  └─ Phase 2: 后台并行初始化
      └─ 按拓扑顺序逐步初始化各模块
```

### 5.2 核心入口点

| 入口 | 文件 | 说明 |
|---|---|---|
| 主入口 | `src/systems/tiandao/main.py` | CLI 入口，委托到 scripts/start.py |
| 系统类 | `src/common/L5_1_system/tiandao_system.py` | TiandaoSystem 单例 |
| 编排器 | `src\common\L5_2_services\orchestrators\integration_orchestrator.py` | IntegrationOrchestrator 配置驱动构建 |
| 包入口 | `src/systems/tiandao/__init__.py` | 稳定入口，版本代理，延迟加载 |

### 5.3 初始化阶段

**Phase 1 — 快返路径（同步，~3秒）**：
1. 硬件扫描与能力检测
2. 集成编排器配置加载
3. 模块发现与注册
4. 读取 system_mount 配置
5. 拓扑排序确定初始化顺序

**Phase 2 — 完整初始化（后台并行）**：
1. 按拓扑顺序逐步初始化各模块
2. 模块间连接与管道搭建
3. 权重加载与模型预热
4. 健康检查与验证

---

## 6. 主要模块职责

### 6.1 认知模块组 (engines/cognitive/)

| 模块 | 核心文件 | 职责 |
|---|---|---|
| 认知核心 | `cognitive/core.py` | CognitiveCore - 认知状态管理（觉醒度、注意力、能量、连贯性） |
| 记忆系统 | `cognitive/memory.py` | 记忆存取、蒸馏、精炼、优化、预加载 |
| 注意力 | `cognitive/attention.py` | 注意力机制、稀疏注意力 |
| 感知 | `cognitive/perception/` | 感知模式、感官缓存、火源检测 |
| 推理 | `cognitive/reasoning.py` | 推理引擎 |
| 认知循环 | `cognitive/cognitive_loop.py` | 认知主循环 |
| 波监控 | `cognitive/cognitive_wave_monitor.py` | 脑波监测与分析 |
| 认知蒸馏 | `cognitive/cognitive_distillation.py` | 认知蒸馏 |
| 处理器 | `cognitive/processor.py` | 认知处理器 |

### 6.2 建模模块组 (engines/modeling/)

| 子域 | 核心模块 | 职责 |
|---|---|---|
| 基础模型 | `models/base/` | 模型接口、工厂、注册、配置管理 |
| 神经网络 | `models/neural/` | CNN、RNN、Transformer、MLP、脑核心、运动皮层 |
| 脉冲神经网络 | `models/snn/` | LIF神经元、脉冲编码、SpikingCNN、SNN处理器 |
| 认知模型 | `models/cognitive/` | 100+ 认知模型（世界模型、注意力、记忆、推理等） |
| 世界模型 | `models/jepa/`、`models/world_model/` | JEPA世界模型、预测编码 |
| 视觉模型 | `perception/vision_encoder.py` | 视觉编码器、特征提取 |
| 多模态 | `models/multimodal/` | 多模态融合、跨模态对齐 |
| 主干模型 | `models/core/tiandao_core_model.py` | SelfAssemblingModel 语言模型组件（脑区13，非主模型；TiandaoCoreModel 已淘汰，re-export 兼容） |
| 模型管理 | `model/` | 模型注册、切换、桥接、演化、导出 |
| 权重管理 | `weights/` | 权重加载、存储、迁移、精炼、自动加载 |
| 预测器 | `predictor/` | 分支预测、投机执行 |

### 6.3 基础设施模块组 (engines/infra/)

| 模块 | 职责 |
|---|---|
| 存储 | `storage/` — 统一存储、存储层、存储管理器 |
| 注册 | `registry/` — 自动注册服务 |
| 监控 | `monitoring/`、`modules/module_health_reporter.py` — 健康监控 |
| 日志 | `logging/log_refinery.py` — 日志精炼 |
| 补丁 | `patching/patch_manager.py` — 补丁管理 |
| 恢复 | `recovery/failure_rescue_buffer.py` — 故障恢复 |
| 验证 | `validation/output_validator.py` — 输出验证 |
| 热重载 | `hot_reload/` — 热更新与热交换 |
| 沙箱 | `sandbox/` — 代码执行沙箱 |
| 心跳 | `heartbeat/heartbeat_engine.py` — 心跳引擎 |
| 弹性 | `resilience/system_resilience.py` — 系统弹性 |
| 命令总线 | `command/frontback_command_bus.py` — 前后端命令总线 |

### 6.4 系统管理模块组 (runtime/)

| 模块 | 核心类 | 职责 |
|---|---|---|
| 系统主类 | `TiandaoSystem` | 系统单例、生命周期管理、配置驱动初始化 |
| 集成编排器 | `IntegrationOrchestrator` | 配置加载、拓扑排序、系统构建 |
| 自进化编排器 | `SelfEvolvingOrchestrator` | 统一训练管理器、自进化、16个模型组件联合训练 |
| 系统管理器 | `SystemManager` | 系统管理接口 |
| AI安全防御 | `AISecurityDefense` | 安全防御、行为分析、完整性验证 |

---

## 7. 关键类与函数说明

### 7.1 系统核心类

#### TiandaoSystem

**文件**：`src/common/L5_1_system/tiandao_system.py`

系统主类，单例模式。负责整个系统的生命周期管理。

```python
# 正确获取方式（推荐）
from tiandao.L5_0_core.integration_orchestrator import IntegrationOrchestrator
system = IntegrationOrchestrator.get_system()

# 备选方式（可能返回未初始化的实例）
from tiandao.L5_0_core.system.tiandao_system import TiandaoSystem
system = TiandaoSystem.get_instance()
```

**关键方法**：
- `initialize()` — 初始化系统
- `shutdown()` — 关闭系统
- `reset()` — 重置系统状态
- `is_healthy()` — 健康检查

**关键属性**：
- `module_registry` — 模块注册表
- `_orchestrator_config` — 编排器配置
- `_init_order` — 初始化顺序（拓扑排序）

#### IntegrationOrchestrator

**文件**：`src\common\L5_2_services\orchestrators\integration_orchestrator.py`

集成编排器 — "系统的系统"。配置驱动架构的核心。

**核心职责**：
1. 加载 `module_integration.yaml` 及子配置
2. 验证配置完整性（模块注册、依赖、拓扑、管道）
3. 拓扑排序计算初始化顺序
4. 硬件自适应配置
5. 构建并管理 TiandaoSystem 单例
6. 提供 `get_system()` 统一入口

**关键方法**：
- `get_system()` — 获取 TiandaoSystem 单例（推荐入口）
- `get_instance()` — 获取编排器单例
- `load_config()` — 加载配置
- `validate_config()` — 验证配置完整性
- `compute_init_order()` — 计算拓扑排序
- `build_system()` — 构建系统
- `detect_hardware_profile()` — 检测硬件配置

### 7.2 基类层关键类

#### BaseModule

**文件**：`src/common/L3_0_base/base/module/module.py`

所有模块的根基类。提供统一的生命周期管理。

**关键方法**：
- `initialize()` → bool — 初始化模块（调用 `_initialize()`）
- `shutdown()` → bool — 关闭模块（调用 `_shutdown()`）
- `reset()` → bool — 重置模块状态（调用 `_reset()`）
- `is_healthy()` → bool — 健康检查
- `get_stats()` → ModuleStats — 获取统计信息
- `register_hook(hook_name, callback)` — 注册钩子

**子类应重写**：
- `_initialize()` — 具体初始化逻辑
- `_shutdown()` — 具体关闭逻辑
- `_reset()` — 具体重置逻辑
- `_is_healthy()` — 具体健康检查逻辑

**Mixins**：
- `LazyInitMixin` — 懒加载，重写 `_lazy_init()`
- `HistoryMixin` — 历史记录，调用 `_init_history(max_size)`

#### StepContext / StepResult

**文件**：`src/common/L1_0_definitions/types/step_types.py`

统一的步骤上下文和结果格式，用于模块间无缝组合。

```python
@dataclass
class StepContext:
    """步骤上下文 - 所有 step() 方法的统一输入"""
    timestamp: float
    inputs: Dict[str, Any]
    state: Dict[str, Any]
    config: Dict[str, Any]

@dataclass
class StepResult:
    """步骤结果 - 所有 step() 方法的统一输出"""
    success: bool
    outputs: Dict[str, Any]
    metrics: Dict[str, float]
    errors: List[str]
```

### 7.3 认知核心类

#### CognitiveCore

**文件**：`src/common/L3_0_base/cognitive/core.py`

核心认知处理器，管理认知状态。

**关键属性**：
- `cognitive_state` — 认知状态字典（awareness, attention, energy, coherence）
- `attention_history` — 注意力历史记录

**关键方法**：
- `update_state(visual_state, audio_state, text_state)` — 更新认知状态
- `get_state()` — 获取当前状态
- `get_attention_history(window)` — 获取注意力历史
- `reset()` — 重置状态

### 7.4 统一训练系统

#### SelfEvolvingOrchestrator

**文件**：`src/common/L5_2_services/orchestrators/self/evolving/orchestrator/__init__.py`

统一训练管理器（类似 HuggingFace Trainer）— 配置驱动的统一训练入口。

> **重要澄清**：这里训练的不是"7个子系统"，而是**主模型的 16 个可训练组件**。
> 所有算法组件本质上都是主模型架构的一部分，不是独立系统。
> 详见 [project_rules.md](../.trae/rules/project_rules.md) 规则 32。

**核心职责**：
1. 硬件探测与模型自组装（SelfAssemblingModel）
2. 加载 `configs/services/training/unified/unified_training.yaml` 统一训练配置
3. 组装优化器，统一管理 16 个可训练组件的参数
4. 5 阶段循环训练（感知→语言→验证→知识→梦境）
5. 权重叠加与日志重放
6. Checkpoint 保存与恢复

**16 个可训练组件（主模型的一部分，不是独立系统）**：

| 组别 | 组件名 | 级别 | 说明 |
|---|---|---|---|
| 感知编码器 | vision_encoder, audio_encoder, touch_encoder | C2 组件 | 多模态感知编码 |
| 对齐层 | align_fc, fusion_weight | C1 层 | 模态对齐与融合 |
| 核心模型 | model (SelfAssemblingModel) | C3 模块 | 核心语言模型，硬件自适应动态装配 |
| 意识+验证 | consciousness_bridge, hilbert_bridge | C2 组件 | 意识空间桥接 |
| 知识+创意 | knowledge_graph, brainstorm_engine | C2 组件 | 知识与创意引擎 |
| 微型编码器 | lite_encoder, lite_predictor | C2 组件 | 轻量编码/预测 |
| 梦境时间 | dream_time_model | C2 组件 | 梦境时间膨胀 |

**5 个训练阶段循环**：
1. `perception_projection` — 感知编码→投影对齐
2. `core_language` — 核心语言模型训练
3. `verification_hilbert` — 三线验证 + Hilbert空间调制
4. `knowledge_injection` — 知识图谱注入 + 创意桥接
5. `dream_exploration` — 梦境时间膨胀探索

**统一 Checkpoint 格式**（`data/self_evolving/tiandao_main.pt`）：
```python
{
    "step": N,                         # 全局步数
    "modules": { ... },                # 16个模型组件完整 state_dict
    "optimizer_state_dict": { ... },   # AdamW 完整状态
    "scheduler_state_dict": { ... },   # CosineAnnealingWarmRestarts 状态
    "hilbert_state": { ... },          # Hilbert 意识空间完整状态
}
```

### 7.5 版本管理

**文件**：`src/common/L1_0_definitions/version.py`

从 `VERSION.md` 读取唯一权威版本，所有代码从此文件导入。

**关键导出**：
- `VERSION` — 版本号字符串（如 "3.0.0"）
- `VERSION_MAJOR/MINOR/PATCH` — 版本号各部分
- `VERSION_TUPLE` — 版本元组
- `CODENAME` — 版本代号
- `BUILD_DATE` — 构建日期
- `CAPABILITY_TAGS` — 能力标签列表（130+ 项）
- `BREAKTHROUGH_FEATURES` — 突破性特性

**关键函数**：
- `get_version_info() → dict` — 获取完整版本信息
- `check_compatibility() → dict` — 检查兼容性
- `print_banner()` — 打印启动横幅

---

## 8. 配置、依赖与注册体系

### 8.1 配置体系

#### 配置结构（ConfigStack 叠加规则）

```
configs/
├── module_integration.yaml      # 主入口（最高优先级）
├── modules/                     # 子配置目录（按文件名排序加载）
│   ├── _meta.yaml               # 元数据
│   ├── _system_mount.yaml       # 系统挂载点
│   ├── _pipelines.yaml          # 管道定义
│   ├── _hardware_profiles.yaml  # 硬件配置
│   ├── _init_order.yaml         # 初始化顺序
│   ├── cognitive.yaml           # 认知模块
│   ├── core_*.yaml              # 核心模块（多个）
│   ├── models_*.yaml            # 模型模块（多个）
│   └── services.yaml            # 服务模块
├── path_registry.yaml           # 路径注册表
├── module_registry.yaml         # 模块注册表
├── shell_resolution.yaml        # 空壳衍射配置
├── alias_registry.yaml          # 别名注册表
└── ...                          # 其他配置
```

**叠加优先级**：
1. 子文件目录 `modules/*.yaml`（低优先级，按文件名排序）
   - `_priority` 整数越大优先级越高
2. 主文件 `module_integration.yaml`（最高优先级，覆盖子文件）

#### 核心配置文件

| 配置文件 | 用途 | 重要性 |
|---|---|---|
| `module_integration.yaml` | 模块集成配置主入口（唯一权威） | 🔴 最高 |
| `module_registry.yaml` | 模块ID注册 | 🔴 高 |
| `path_registry.yaml` | 权威路径声明 | 🔴 高 |
| `shell_resolution.yaml` | 空壳→真实实现映射 | 🔴 高 |
| `hardware_registry.yaml` | 硬件注册 | 🟡 中 |
| `weight_registry.yaml` | 权重文件注册 | 🟡 中 |
| `api_registry.yaml` | API端点注册 | 🟡 中 |

### 8.2 模块注册体系

#### ModuleID 系统

**文件**：`engines/infra/module_id.py`

- MID 类：模块ID常量
- ModuleRegistry：模块注册表
- FUNCTION_ALIASES：功能别名映射（已提取到 `function_aliases_data.py`）
- 自动注册：`_auto_register_all_modules()` 自动扫描注册

**模块ID格式**：`tiandao.{layer}.{domain}.{module}`

示例：
- `tiandao.L4_0_engines.cognitive.memory`
- `tiandao.L4_0_engines.modeling.models.transformer`

#### 空壳衍射系统

**文件**：`engines/infra/shell/shell_resolution_manager.py`

解决并行开发时的空壳问题：存根空壳 → 真实实现的衍射映射。

**配置**：`configs/common/infra/shell_resolution.yaml`

**使用方式**：
```python
from tiandao.L4_0_engines.infra.shell.shell_resolution_manager import get_shell_manager, resolve_shell_path
mgr = get_shell_manager()
real_path = mgr.resolve("tiandao.L4_1_models.iit_integration")
# → "tiandao.L4_1_models.cognitive.iit_integration"
```

### 8.3 依赖管理

#### 外部依赖

**文件**：`requirements/base.txt`

核心依赖分组：
- **基础**：numpy, scipy, pandas, pyyaml, requests, psutil
- **ML/AI**：torch, torchvision, transformers, accelerate, scikit-learn, onnxruntime
- **计算机视觉**：opencv-python, Pillow, pytesseract
- **桌面控制**：pyautogui
- **音频**：sounddevice
- **可视化**：matplotlib, seaborn, plotly, networkx
- **Web/API**：flask, flask-cors, flask-socketio, aiohttp
- **安全**：cryptography
- **工具**：tqdm, click, colorama, python-dotenv, safetensors
- **硬件加速（可选）**：numba

#### 内部依赖（单向依赖规则）

使用 `scripts/architecture_audit.py` 检查单向依赖合规性。

---

## 9. 数据流与核心管道

### 9.1 核心管道（5+ 条全局管道）

| 管道 | 频率 | 职责 |
|---|---|---|
| `virtual_screen_to_action` | 30Hz | 虚拟屏→动作闭环（主感知-行动环） |
| `triple_verification_to_cognition` | 10Hz | 三线验证→认知 |
| `world_model_simulation` | 5Hz | 世界模型模拟 |
| `snn_learning_loop` | 100Hz | SNN学习循环 |
| `knowledge_graph_loop` | 5Hz | 知识图谱循环 |
| `end_to_end_training` | on_trigger | 端到端训练 |
| `consciousness_integrated` | 2Hz | L0感知→L1量子→L2验证→L3NLG→L4记忆→L5自我 |
| `bidirectional_loop` | on_trigger | 语言⇄意识双向闭环 |
| `concept_growth_loop` | 1Hz | 概念自增长+蒸馏+剪枝 |
| `meditation_loop` | on_trigger | 打坐+预测编码+DMN执我检测 |
| `multimodal_bidirectional_loop` | on_trigger | 多模态+意识⇄语言双向闭环 |
| `online_training_loop` | on_trigger | 联网数据采集→训练→意识演推 |

### 9.2 核心处理流程

```
虚拟屏输入
  ↓
多模态输入（三线认证机制）
  ↓
感知预处理 → 特征提取
  ↓
认知意识矩阵（核心处理）
  ├─ 注意力分配
  ├─ 记忆检索
  ├─ 推理决策
  └─ 意识状态更新
  ↓
验证 + 模拟验证 + 世界模型预测
  ↓
多模态输出生成
  ↓
虚拟屏操作 / 动作执行
```

### 9.3 统一训练数据流

```
configs/unified_training.yaml
  ↓
SelfEvolvingOrchestrator
  ├─ _unified_init_optimizer() → 7 个 param_groups 统一 AdamW
  ├─ train_step() → 6 个子 loss 加权求和 → 单一 backward
  └─ save_checkpoint() → data/self_evolving/tiandao_main.pt
```

---

## 10. 运行方式

### 10.1 环境准备

```bash
# 安装依赖
pip install -r requirements/base.txt

# 验证环境
python -c "from tiandao.L1_0_definitions.version import print_banner; print_banner()"
```

### 10.2 启动命令

```bash
# 全链启动（推荐）
python -m tiandao.main

# 集成测试
python -m tiandao.main test

# 全链：test → diagnose → start
python -m tiandao.main full

# 训练
python -m tiandao.main train --steps 50

# 诊断
python -m tiandao.main diagnose

# 帮助
python -m tiandao.main --help
```

### 10.3 程序化使用

```python
# 推荐方式 - 配置驱动的系统构建
from tiandao.L5_0_core.integration_orchestrator import IntegrationOrchestrator
system = IntegrationOrchestrator.get_system()

# 获取版本信息
from tiandao.L1_0_definitions.version import get_version_info
info = get_version_info()

# 使用稳定入口
from tiandao import loop, kg_builder, code_verifier
```

### 10.4 客户端

| 客户端 | 路径 | 技术栈 |
|---|---|---|
| Web | `client/web/` | HTML/CSS/JS (纯前端) |
| Desktop | `client/desktop/` | Electron |
| Mobile | `client/mobile/` | Flutter |
| Android | `client/android/` | Java/Gradle |
| Terminal | `client/terminal/` | Python + WebSocket |

### 10.5 服务端

| 服务 | 文件 | 职责 |
|---|---|---|
| 聊天服务 | `services/chat_server.py` | WebSocket 聊天服务 |
| 同步服务 | `services/sync_server.py` | 数据同步服务 |
| 传感器服务 | `services/sensor_server.py` | 传感器数据服务 |
| 用户认证 | `services/user_auth.py` | 用户认证服务 |

---

## 11. 测试、验证与维护命令

### 11.1 集成验证（最常用）

```bash
# 🔴 每次修改后必跑
python scripts/verify_integration.py

# 详细模式
python scripts/verify_integration.py --verbose

# 生成依赖图
python scripts/verify_integration.py --graph
```

### 11.2 语法与导入检查

```bash
# 语法检查
python -m py_compile <文件路径>

# 测试模块导入
python -c "from tiandao.xxx import YYY; print('OK')"

# 延迟导入检测（AST级）
python scripts/detect_lazy_imports.py

# 循环依赖检测
python scripts/detect_circular_deps.py
```

### 11.3 功能查重

```bash
# 查询功能映射
python scripts/check_function_mapping.py -q "关键词"

# 列出所有功能
python scripts/check_function_mapping.py -l

# 检查重复实现
python scripts/check_duplicate_functions.py
```

### 11.4 单向依赖检查

```bash
# 检查单向依赖合规性
python scripts/check_unidirectional.py

# 精确检查
python scripts/check_unidirectional_precise.py
```

### 11.5 模块注册验证

```bash
# 模块ID注册验证
python -c "from tiandao.L4_0_engines.infra.module_id import get_registry; r=get_registry(); print(len(r.list_all()))"

# 别名命中
python -c "r=get_registry(); print(len(r.search('关键词')))"
```

### 11.6 空壳衍射检查

```bash
# 衍射统计
python -c "from tiandao.L4_0_engines.infra.shell.shell_resolution_manager import get_shell_manager; m=get_shell_manager(); print(m.get_stats())"

# 衍射路径查询
python -c "from tiandao.L4_0_engines.infra.shell.shell_resolution_manager import resolve_shell_path; print(resolve_shell_path('tiandao.L4_1_models.iit_integration'))"

# 检查未解决的存根
python -c "from tiandao.L4_0_engines.infra.shell.shell_resolution_manager import get_shell_manager; m=get_shell_manager(); u=m.list_unresolved(); print(f'{len(u)} 条未解决' if u else '✅ 全部已解决')"
```

### 11.7 文件大小检查

```bash
# 检查所有核心文件大小
python scripts/check_file_size.py --dir src/systems/tiandao/engines --max 500
```

### 11.8 构建系统

```bash
# 推荐方式 - 配置驱动的系统构建
python -c "from tiandao.L5_0_core.integration_orchestrator import IntegrationOrchestrator; s = IntegrationOrchestrator.get_system(); print('OK')"

# 测试单例模式
python -c "from tiandao.L5_0_core.system.tiandao_system import TiandaoSystem; s1 = TiandaoSystem.get_instance(); s2 = TiandaoSystem.get_instance(); print('单例:', s1 is s2)"
```

---

## 12. 开发导航

### 12.1 新增功能流程

```
Step 1: 功能查重
  python scripts/check_function_mapping.py -q "功能关键词"
  ↓ 找到了？→ 扩展已有实现
  ↓ 没找到 → 继续

Step 2: 确定层级
  根据功能确定属于哪一层（Layer 1-5）
  ↓

Step 3: 基类检查
  检查 common.L3_0_base 是否已存在合适基类
  有 → from common.L3_0_base import BaseXXX
  无 → 考虑是否提炼新基类到 common.L3_0_base
  ↓

Step 4: 配置注册
  在 configs/module_integration.yaml 中注册模块
  ↓

Step 5: 写代码
  单文件 ≤ 500 行
  每行 ≤ 100 字符
  继承基类，不重复造轮子
  ↓

Step 6: 验证
  python -m py_compile <文件>
  python scripts/detect_lazy_imports.py
  python scripts/verify_integration.py
```

### 12.2 代码规范速查

| 规则 | 说明 |
|---|---|
| 文件行数 | 新文件 ≤ 500 行，旧文件 ≤ 1000 行 |
| 每行字符 | ≤ 100 字符 |
| 导入位置 | 所有 tiandao 导入在文件顶层，禁止函数内延迟导入 |
| 导入方式 | 使用绝对导入 `from tiandao.xxx import yyy` |
| 基类使用 | 从 `tiandao.L3_0_foundation` 导入，不重复定义 |
| 配置驱动 | 参数从配置文件读取，禁止硬编码路径/参数 |
| 单向依赖 | 只能向下依赖，不能向上，不能横向 |
| 命名规范 | 文件名小写+下划线，类名大驼峰 |
| 补丁文件 | 扩展用 `原名_扩展名_patch.py`，不用 `_v2.py` / `_new.py` |

### 12.3 错误分类与处理

遇到错误时，先分类，再决定怎么做：

| 错误类型 | 分类 | 该干什么？ |
|---------|------|-----------|
| `ModuleNotFoundError: No module named 'xxx'` | 依赖缺失 | 去建这个模块 / 检查路径 |
| `ImportError: cannot import name 'YYY'` | 依赖缺失 | 去目标模块补 YYY |
| `FileNotFoundError: configs/xxx.yaml` | 配置缺失 | 去补配置文件 |
| `AttributeError: 'XXX' object has no attribute 'yyy'` | 可能依赖错 | 检查基类/依赖类是否有 yyy |
| 循环依赖（A import B, B import A） | 设计错误 | 提取共享到更底层 |
| `SyntaxError` / 语法错误 | 自身错误 | 改当前文件 |
| `NameError` / 变量未定义 | 自身错误 | 改当前文件 |
| `TypeError` / 参数传错 | 自身错误 | 改当前文件 |
| 逻辑错误 / 结果不对 | 自身错误 | 改当前文件 |

**核心原则**：依赖错了 → 立即切换到修依赖，修完再回来。禁止单线死磕。

---

## 13. 已知架构约束

### 13.1 硬约束

1. **单向依赖**：Layer N 只能 import Layer N-1 及以下，禁止反向，禁止循环
2. **基类统一**：所有模块从 `common.L3_0_base` 继承基类，不重复定义
3. **配置驱动**：模块注册、依赖、管道均在 YAML 中声明，禁止代码硬编码
4. **文件行数**：新文件 ≤ 500 行，旧文件 ≤ 1000 行
5. **无独立算法线程**：所有算法作为 unified_core 互补组件，由主循环统一驱动
6. **无延迟导入**：所有 tiandao 导入在文件顶层，禁止函数内延迟导入
7. **单循环互补架构**：`step(ctx)` / `wire(core)` 同步接口，不用 threading.Thread

### 13.2 软约束

1. 目录深度不超过 5 层
2. 文件名只表达"是什么"，目录表达"属于谁"和"在哪一层"
3. `__init__.py` 只暴露对外接口，内部实现细节不暴露
4. 优先扩展现有模块，不创建新的独立模块
5. 重复实现先提炼基类，再让子类继承

---

## 14. 相关阅读

| 文档 | 路径 | 说明 |
|---|---|---|
| 项目架构规则 | `.trae/rules/jgsj1.md` | 架构设计原则 + 模块ID系统 |
| 项目强制规则 | `.trae/rules/project_rules.md` | 30+ 条强制规则 |
| 实现检查清单 | `.trae/rules/CHECKLIST_IMPLEMENTATION.md` | 实现前后检查清单 |
| 通用强制规则 | `.trae/rules/AGENT_RULES.md` | AI 智能体通用规则 |
| 个人开发规则 | `.trae/rules/personal_rules.md` | 类型注解 + 代码质量 |
| 目录设计 | `docs/DIRECTORY_DESIGN.md` | 目录设计规范 |
| 配置驱动架构 | `docs/design/CONFIG_DRIVEN_ARCHITECTURE.md` | 配置驱动架构说明 |
| 训练系统 | `docs/design/TRAINING_SYSTEM.md` | 统一训练系统说明 |
| 安全系统 | `docs/AI_SECURITY_SYSTEM.md` | AI安全系统说明 |
| 部署指南 | `docs/DEPLOYMENT.md` | 部署说明 |
| 用户指南 | `docs/USER_GUIDE.md` | 用户使用指南 |
| 设计模式 | `docs/design/DESIGN_PATTERNS.md` | 设计模式说明 |

---

## 15. 变更记录

| 版本 | 日期 | 变更内容 |
|------|------|---------|
| v2.1.0 | 2026-06-26 | 重大澄清：新增"模型-系统分离原则"章节；明确四级概念分级体系（层/组件/模块/系统）；修正"7个子系统"为"16个模型组件"；明确天网/天书为与天道同级的独立系统；SelfEvolvingOrchestrator 定位修正为训练管理器；更新所有章节编号 |
| v2.0.0 | 2026-06-26 | 重大更新：适配五层金字塔架构（adapters→definitions→toolkit→foundation→engines→runtime）；新增 22 个功能域说明；更新核心类说明；新增依赖优先原则；新增错误分类速查表；更新所有命令路径 |
| v1.2.0 | 2026-06-14 | 补充九层架构细节、模块组职责、配置体系说明、管道列表 |
| v1.1.0 | 2026-06-10 | 新增数据流说明、验证命令、开发导航 |
| v1.0.0 | 2026-06-01 | 初始版本 - 项目概览、架构说明、核心类 |

---

**最后更新**：2026-06-26
**维护者**：天道系统架构组
