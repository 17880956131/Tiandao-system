# 天道系统 (Tiandao System) — Code Wiki

> **文档版本**: v3.0.0
> **生成日期**: 2026-07-28
> **代码基线**: VERSION.md 8.9.0 (governance-complete)
> **文档定位**: 仓库级结构化技术导览,覆盖架构、模块、依赖、运行
> **适用读者**: 新加入项目的工程师 / 评审者 / 维护者

---

## 目录

1. [项目速览](#1-项目速览)
2. [三才四层架构 (Soul/Body/Vessel 分离)](#2-三才四层架构-soulbodyvessel-分离)
3. [五层金字塔分层规范](#3-五层金字塔分层规范)
4. [四级概念分级体系 (C1-C4)](#4-四级概念分级体系-c1-c4)
5. [C4 独立业务系统清单 (10 大天字号系统)](#5-c4-独立业务系统清单-10-大天字号系统)
6. [仓库顶层结构](#6-仓库顶层结构)
7. [核心入口与启动链路](#7-核心入口与启动链路)
8. [WB-CCM 全脑认知意识模型](#8-wb-ccm-全脑认知意识模型)
9. [关键类与函数速查](#9-关键类与函数速查)
10. [配置体系与注册中心](#10-配置体系与注册中心)
11. [依赖关系与单向依赖规则](#11-依赖关系与单向依赖规则)
12. [数据流与训练管道](#12-数据流与训练管道)
13. [客户端多端架构（含具身端）](#13-客户端多端架构含具身端)
14. [运行方式 (启动 / 训练 / 部署)](#14-运行方式-启动--训练--部署)
15. [测试与维护命令](#15-测试与维护命令)
16. [开发导航与新功能落地流程](#16-开发导航与新功能落地流程)
17. [已知架构约束与设计原则](#17-已知架构约束与设计原则)
18. [变更与版本](#18-变更与版本)

---

## 1. 项目速览

**天道系统 (Tiandao System)** 是一个以三才四层架构为核心、配置驱动的通用人工智能 (AGI) 系统仓库。目标是把**硬件感知 → 数据采集 → 世界模型 → 认知推理 → 执行闭环 → 安全防御 → 持续学习 → 自我进化 → 多端交互**整合为单一可配置系统。

### 1.1 核心特征

| 维度 | 说明 |
|---|---|
| 系统类型 | Python 主导的多模块 AI 系统：运行端（笔记本/服务器）+ 服务端 + 多端客户端（Web / Desktop / Mobile / Android）+ **具身端（Embodied/机器人，未来接入）** |
| 架构范式 | 三才四层 (魂/魄/体) + 五层金字塔 (L1-L5) + 配置驱动 + 单向依赖 + 基类统一 |
| 主系统 (C4) | `TiandaoSystem` 单例,配置驱动初始化 |
| 主模型 (C2 集合) | WB-CCM (全脑认知意识模型) — 22 脑区 / 129 组件,主入口 `BrainSoul.think()` |
| 集成入口 | `IntegrationOrchestrator` (配置驱动的"系统的系统") |
| 训练入口 | `SelfEvolvingOrchestrator` + `WholeBrainTrainer` (统一训练器, 单一优化器) |
| 模块规模 | `src/` 约 1500+ Python 文件, `configs/` 约 70+ YAML/JSON |
| 主配置 | `configs/tiandao_system.json` (唯一全局入口) + `module_integration.yaml` (模块集成) |
| 核心目录 | `src/` `configs/` `data/` `docs/` `scripts/` `tests/` `client/` `deployments/` |
| 当前版本 | 8.9.0 (governance-complete, 2026-07-01) |

### 1.2 设计哲学 (五句话核心原则)

```
1. 不创建独立模块 — 优化现有、扩展现有、合并重复
2. 单向依赖 — 上层依赖下层,禁止反向,禁止循环
3. 基类统一 — common.L3_0_base 是所有模块的根,不要自己重复发明
4. 依赖优先 — 遇到阻塞先解决依赖,再继续主线,禁止单线死磕
5. 模型-系统分离 — 算法组件是主模型的一部分,同级系统各自独立
```

### 1.3 项目元信息

| 字段 | 值 |
|---|---|
| 系统名 | TiandaoMultimodalCognitiveSystem |
| 中文全称 | 天道系统 / 天道多模态认知系统 |
| 版本 | 8.9.0 |
| 代号 | governance-complete |
| 主语言 | Python 3.10+ |
| 协议 | CC BY-NC |
| 主入口 | `scripts/start.py` (唯一启动入口) |
| 模型入口 | `src/whole_brain/interfaces/brain_soul.py` → `BrainSoul.think()` |

---

## 2. 三才四层架构 (Soul/Body/Vessel 分离)

天道系统采用 **三才 (魂魄体) + 四层** 的混合架构。三才指**魂 / 魄 / 体**,四层指项目代码实际层级 (L1-L5 + runtime)。

### 2.1 三才对应关系

| 三才 | 中文 | 物理路径 | 定位 | 依赖方向 |
|---|---|---|---|---|
| **魂** | 全脑认知意识模型 (Soul) | `src/whole_brain/` | 22 脑区 129 组件的 WB-CCM,认知主体 | 不依赖魄、体 |
| **魄** | 天道系统 (Body) | `src/systems/tiandao/` + `src/common/` | 主认知系统,调度运行、对外服务 | 依赖魂,被体调用 |
| **体** | 硬件层 (Vessel) | 硬件抽象 (摄像头/音频/传感器) | 感官输入输出 | 独立 |
| **共享** | 通用基类 (Shared) | `src/common/` | L1-L5 通用原子、工具、基类、组件 | 提供给魂与魄 |

### 2.2 三才关系图

```
       ┌─────────────────────────────────┐
       │  体 (Vessel) - 硬件抽象层         │
       │  摄像头/音频/传感器/显示器          │
       └────────────┬────────────────────┘
                    │ 感官输入
                    ▼
       ┌─────────────────────────────────┐
       │  魂 (Soul) - 全脑认知意识模型      │
       │  src/whole_brain/               │
       │  22 脑区 / 129 组件               │
       │  主入口: BrainSoul.think()       │
       └────────────┬────────────────────┘
                    │ 调用 + 编排
                    ▼
       ┌─────────────────────────────────┐
       │  魄 (Body) - 天道系统             │
       │  src/systems/tiandao/ +          │
       │  src/common/L1-L5               │
       │  主类: TiandaoSystem (单例)       │
       └─────────────────────────────────┘

依赖方向: 子系统 → systems/tiandao → whole_brain → common
(whole_brain 不依赖 tiandao)
```

### 2.3 薄壳重导出原则

`src/whole_brain/` 是**薄壳**,不造零件,只从 `src/common/` 重导出并聚合:

```python
# 物理实现都在 common/
CognitiveMatrixCore    → common.L4_1_models.matrix.core
HilbertConsciousnessSpace → common.L4_1_models.hilbert
DynamicBrainAssembler  → common.L4_0_engines.cognitive.assembly
BrainSoul              → common.L5_2_services.whole_brain.interfaces
```

业务层应通过 `whole_brain` 访问模型,训练/推理性能关键路径可直接使用 `common/` 路径。

---

## 3. 五层金字塔分层规范

天道系统的代码按 L0-L5 (共 6 个物理目录) 单向分层。**底层越厚 → 可复用原子越多 → 上层扩展时减少重复实现**。

### 3.1 分层总览

```
Layer 5: runtime (应用层) — 系统入口、API、编排、安全
═══════════════════════════════════════════════════════
Layer 4: engines / models (模块/模型层) — 具体功能实现
        ↑
Layer 3: base (基类层) — common.L3_0_base (抽象骨架)
        ↑
Layer 2: tools (工具层) — 辅助函数、工具模块
        ↑
Layer 1: definitions (定义层) — 类型定义、常量、枚举 (纯数据)
        ↑
Layer 0: adapters (适配层) — 外部依赖封装 (numpy, torch, yaml)
```

### 3.2 物理路径映射

| 层级 | 物理目录 | 定位 | 关键内容 |
|---|---|---|---|
| L0 | `src/common/L0_0_adapters/` | 外部依赖封装 | `hardware/core.py` |
| L1 | `src/common/L1_0_definitions/` | 纯数据定义层 | `version.py`, `constants/path_constants.py` |
| L2 | `src/common/L2_0_tools/` | 无状态工具函数 | `path/`, `importer/`, `health/`, `loader/`, `tican.py`, `event_bus.py` |
| L3 | `src/common/L3_0_base/` | 所有模块的基类层 | `base/`, `capabilities.py`, 100+ 基类 |
| L4 | `src/common/L4_0_engines/` + `src/common/L4_1_models/` | 具体模块/模型实现 | 22 引擎域, 18 模型域 |
| L5 | `src/common/L5_0_core/` + `L5_1_system/` + `L5_2_services/` | 应用层/系统/服务 | `core/`, `system/`, `services/`, `orchestrators/` |

### 3.3 单向依赖规则 (硬约束)

| 层级 | 可依赖 | 禁止依赖 |
|---|---|---|
| L0 (adapters) | 仅外部库 (无项目内模块) | L1-L5 全部 |
| L1 (definitions) | L0 | L2-L5 全部 |
| L2 (tools) | L0, L1 | L3-L5 全部 |
| L3 (base) | L0, L1, L2 | L4-L5 全部 |
| L4 (engines/models) | L0, L1, L2, L3 | L5 全部 |
| L5 (core/system/services) | 所有下层 | 无 |

**核心教训**: 分层必须同时定义正向归属和负向依赖禁止。只定义每层"应该放什么",未定义"不能依赖什么",会导致网状循环依赖。

### 3.4 内部 L5 三段细分

| 段 | 路径 | 定位 |
|---|---|---|
| L5_0_core | `src/common/L5_0_core/` | 核心实现 (认知/记忆/视频/硬件/kg/安全/runtime) |
| L5_1_system | `src/common/L5_1_system/` | 系统类 (TiandaoSystem, SystemInitializers, Registry) |
| L5_2_services | `src/common/L5_2_services/` | 业务服务 (orchestrators, api, model, plugin, log) |

---

## 4. 四级概念分级体系 (C1-C4)

天道系统按抽象粒度分四级。**禁止越级命名** (例如: 组件不能起"天X"名字,层不能称为"系统")。

### 4.1 分级表

| 级别 | 名称 | 英文 | 定义 | 示例 |
|---|---|---|---|---|
| **C1** | 层 | Layer | 单一神经网络运算单元 | Embedding层、Attention层、Conv层、FFN层 |
| **C2** | 组件 | Component | 多个层组合,完成一个子任务,无独立生命周期 | 视觉编码器、SNN处理器、四头注意力、知识图谱嵌入 |
| **C3** | 模块 | Module | 多个组件组合,有独立生命周期,继承 BaseModule | 认知模块、记忆模块、感知模块、推理模块 |
| **C4** | 系统 | System | 独立顶层包/独立入口,完整输入输出闭环 | 天道、天网、天书、天兵、天牢、天盾、天矛、天规、天劫、天工、天眼 |

### 4.2 命名约定

- **天字命名 = C4 同级独立系统** (e.g., `天书`, `天网`, `天盾`)
- **XX模块 = C3 天道内部模块** (e.g., `认知模块`, `记忆模块`)
- **能在一个 forward 里走完的 → 层 (C1) 或组件 (C2)**
- **有自己 initialize/shutdown 生命周期的 → 模块 (C3)**
- **有自己独立 `src/systems/tianX/` 目录的 → 系统 (C4)**

### 4.3 判断口诀

| 特征 | 级别 |
|---|---|
| 叫"天X" | C4 同级独立系统 |
| 叫"XX模块" | C3 天道内部模块 |
| 继承 `BaseModule` 有 lifecycle | C3 模块 |
| 单 `forward()` 可走完 | C1/C2 |
| 独立 `src/systems/tianX/` 目录 | C4 系统 |

---

## 5. C4 独立业务系统清单 (10 大天字号系统)

天道系统下有 **10 个 C4 同级独立业务系统**。它们与天道 (`tiandao`) 平级,各自独立入口与生命周期。

### 5.1 系统总览

| 系统 | 中文 | 路径 | 定位 | 状态 |
|---|---|---|---|---|
| **Tiandao** | **天道** | `src/systems/tiandao/` | 主认知系统 — 顶层单例启动器 | ✅ 核心 |
| **Tianwang** | **天网** | `src/systems/tianwang/` | 感知/视觉/网络/MCP网关 | ✅ 已迁移 |
| **Tianshu** | **天书** | `src/systems/tianshu/` | 知识图谱构建/存储/检索/推理 | ✅ 已独立 |
| Tianbing | 天兵 | `src/systems/tianbing/` | VM 沙箱/执行代理/任务调度 | ✅ |
| Tianlao | 天牢 | `src/systems/tianlao/` | 违规实体关押/沙箱隔离 | ✅ |
| Tiandun | 天盾 | `src/systems/tiandun/` | 防御保护/数据加密/安全加固 | ✅ |
| Tianmao | 天矛 | `src/systems/tianmao/` | AI 病毒防御/主动安全探测 | ✅ |
| Tiangui | 天规 | `src/systems/tiangui/` | 规则约束/安全边界/递归安全 | ✅ |
| Tianjie | 天劫 | `src/systems/tianjie/` | 权重清洗/文件扫描/数据净化 | ✅ |
| Tiangong | 天工 | `src/systems/tiangong/` | 任务执行/代码建造/工作监视 | ✅ |
| Tianyan | 天眼 | `src/systems/tianyan/` | 神经流轨迹监控/安全守护/可视化 | ✅ |

### 5.2 各系统核心类

| 系统 | 核心类 | 主要模块 |
|---|---|---|
| 天道 (Tiandao) | `TiandaoSystem` | 顶层启动器, `__main__.py` 提供 CLI |
| 天网 (Tianwang) | `TianwangSystem` | `neuro.py` (NeuroTianwang), `mcp_gateway.py` |
| 天书 (Tianshu) | `TianshuSystem` | `collector.py`, `extractor.py`, `fusion.py`, `storage.py`, `reasoning.py`, `embedding.py`, `sync.py` |
| 天兵 (Tianbing) | `TianbingSystem` | `army.py` (TianbingArmy), `scheduler.py` |
| 天牢 (Tianlao) | `TianlaoSystem` | `prison.py` (TianlaoPrison) |
| 天盾 (Tiandun) | `TiandunSystem` | `shield.py` (TiandunShield), `detector.py` |
| 天矛 (Tianmao) | `TianmaoSystem` | `spear.py`, `virus_defense.py` |
| 天规 (Tiangui) | `TianguiSystem` | `recursive_safety.py` |
| 天劫 (Tianjie) | `TianjieSystem` | `scanner.py`, `scan_data.py` |
| 天工 (Tiangong) | `TiangongSystem` | `work_monitor.py`, `ponytail_filter.py`, `manus_executor.py` |
| 天眼 (Tianyan) | `TianyanSystem` | `neuro_guard.py`, `visualizer.py` |

### 5.3 独立业务系统基类

所有 C4 系统继承 `common.L3_0_base.BaseBusinessSystem`,提供统一的组件注册 (`register_component`)、初始化 (`_init_components`)、绑定 (`_bind_components`) 流程。

### 5.4 主模型 vs 业务系统

**关键澄清**: 业务系统是 C4 同级系统;主模型 (WB-CCM) 是 C2/C3 组件集合,**不属于**任何 C4 系统。

```
TiandaoSystem (C4)
  └─ BrainSoul (C3 模块)
       └─ DynamicBrainAssembler (C3 装配器)
            └─ 22 脑区 × 129 C2 组件 (主模型)
                 ├─ VisionEncoder, AudioEncoder (C2 组件)
                 ├─ CognitiveMatrixCore (C3)
                 ├─ HilbertConsciousnessSpace (C2)
                 └─ LM Head, MoE, JEPA (C2)
```

---

## 6. 仓库顶层结构

### 6.1 顶层目录

| 路径 | 职责 | 备注 |
|---|---|---|
| `src/` | 全部 Python 源码 | 物理实现 + 薄壳重导出 |
| `configs/` | 全部 YAML/JSON 配置 | 70+ 文件, 配置驱动核心 |
| `data/` | 运行时数据/知识图谱/状态/示例 | 包含 corpus/、knowledge/、states/、weights/ |
| `docs/` | 架构/设计/部署/任务/逻辑目录 | 包含 design/、logic_catalog/、tasks/、completed/ |
| `scripts/` | 启动/诊断/验证/测试/演示 | 唯一启动入口 `start.py` |
| `tests/` | 单元/集成/性能测试 | pytest 框架, 含 `conftest.py` |
| `client/` | 多端客户端 | `web/`, `desktop/`, `mobile/`, `android/` |
| `deployments/` | API 服务/部署管理/生产启动 | `api.py`, `start.py`, `unified.py` |
| `requirements/` | pip 依赖分组 | `base.txt`, `dev.txt` |
| `logs/` | 日志和运行输出 | 按 session/system/shared 分目录 |
| `examples/` | 示例代码和演示 | `audio_engine_demo.py` 等 |
| `tools/` | 工具脚本 | `distill_run.py` |

### 6.2 `src/` 内部结构

```
src/
├── common/                      # L0-L5 通用层 (所有代码的源头)
│   ├── L0_0_adapters/          # L0 适配层 (硬件/外部库)
│   ├── L1_0_definitions/       # L1 纯数据 (version, constants, types)
│   ├── L2_0_tools/             # L2 工具 (path, importer, health, event_bus)
│   ├── L3_0_base/              # L3 基类层 (BaseModule, BaseStage, BaseTrainer...)
│   ├── L4_0_engines/           # L4 引擎层 (cognitive, modeling, infra, evolution...)
│   ├── L4_1_models/            # L4 模型层 (matrix, hilbert, snn, jepa, liquid...)
│   ├── L5_0_core/              # L5 应用核心 (cognitive, memory, kg, security)
│   ├── L5_1_system/            # L5 系统类 (TiandaoSystem, Registry)
│   └── L5_2_services/          # L5 服务 (orchestrators, api, plugin, log, mcp)
│
├── whole_brain/                # 魂层 (WB-CCM 薄壳重导出)
│   ├── assembler/              # 动态脑区装配器 (registry, dynamic, mode_manager)
│   ├── consciousness/          # 意识涌现聚合 (ConsciousnessGate, MetaCognitionLayer)
│   ├── core/                   # 认知矩阵核心薄壳
│   ├── hilbert/                # 希尔伯特意识空间薄壳
│   ├── quantum/                # 量子认知计算薄壳
│   ├── interfaces/             # 对外接口 (SoulInterface, BrainSoul)
│   ├── state/                  # 状态管理 (HilbertStateManager, BrainStateManager)
│   ├── training/               # 统一训练入口薄壳
│   ├── attention/, cache/, dit/, ffn/, norm/, rope/, scheduler/, solver/  # 算子变体
│   └── README.md
│
├── systems/                    # 10 大天字号 C4 业务系统
│   ├── tiandao/                # 天道 (主系统)
│   ├── tianwang/               # 天网 (感知/网络)
│   ├── tianshu/                # 天书 (知识图谱)
│   ├── tianbing/               # 天兵 (执行代理)
│   ├── tianlao/                # 天牢 (隔离)
│   ├── tiandun/                # 天盾 (防御)
│   ├── tianmao/                # 天矛 (反病毒)
│   ├── tiangui/                # 天规 (规则)
│   ├── tianjie/                # 天劫 (清洗)
│   ├── tiangong/               # 天工 (建造)
│   └── tianyan/                # 天眼 (监控)
│
├── tianqun/                    # 天群 (多实例演化社区)
│   ├── population.py           # PopulationManager
│   ├── gene_pool.py            # GenePool
│   ├── selection.py            # SelectionPressure
│   ├── evolution.py            # EvolutionEngine
│   └── environment.py          # SharedEnvironment
│
├── dynamic/                    # 动态系统 (概念/导入)
│   └── concept/                # 概念管理
│
└── data/                       # 数据处理模块
    └── extraction/             # 数据提取
```

---

## 7. 核心入口与启动链路

### 7.1 唯一启动入口

| 入口 | 文件 | 说明 |
|---|---|---|
| **主入口** | `scripts/start.py` | 唯一启动入口,合并了 30 个旧入口 (start/main/test/diagnose/train/export) |
| CLI 入口 | `python -m src.systems.tiandao.__main__` | 提供 start/verify/train/seed/status/chat 子命令 |
| 程序化 | `from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator; system = IntegrationOrchestrator.get_system()` | 推荐方式 |

### 7.2 启动命令

```bash
# 推荐 — 唯一启动入口
python scripts/start.py                 # 默认: 全链启动
python scripts/start.py test            # 集成测试
python scripts/start.py full            # 全链: test → diagnose → start
python scripts/start.py train --steps 50 # 训练
python scripts/start.py diagnose        # 诊断
python scripts/start.py verify          # 硬件验证
python scripts/start.py export --target all # 导出权重

# 备选 — 通过天道包
python -m src.systems.tiandao start
python -m src.systems.tiandao verify
python -m src.systems.tiandao train
```

### 7.3 启动流程图

```
用户命令 (python scripts/start.py)
  ↓
start.py 入口脚本
  ├─ PID 互斥锁 (防止重复启动)
  ├─ 环境诊断 (EnvironmentSelfHealer)
  └─ SystemOrchestrator().initialize(enable_training)
       ↓
  IntegrationOrchestrator (配置驱动)
       ├─ 加载 configs/module_integration.yaml
       ├─ 加载 configs/tiandao_system.json (全局)
       ├─ 验证配置完整性
       ├─ 拓扑排序 (按依赖深度)
       └─ 构建 TiandaoSystem 单例
            ↓
       TiandaoSystem.__init__()
            ├─ Phase 1: 快返路径 (硬件扫描+模块发现+system_mount 读取, ~3s)
            │   ├─ scan_hardware()  (检测 CPU/GPU/NPU)
            │   ├─ 读取 configs/system.yaml
            │   ├─ 拓扑排序初始化步骤
            │   └─ 加载 _system_mount.yaml
            └─ Phase 2: 后台并行初始化 (按拓扑深度分组)
                 ├─ 基础层 (L1/L2) 先行
                 ├─ 基类 (L3) 加载
                 ├─ 模块 (L4) 装配
                 └─ 应用 (L5) 启动
  ↓
BrainSoul.awaken()  ← 魂层 (WB-CCM) 装配
  ├─ DynamicBrainAssembler.initialize(mode)
  ├─ 加载 cognitive_matrix_assembly.yaml 中注册的 22 脑区
  └─ 注入 CognitiveMatrixCore
  ↓
系统就绪 (HTTP 服务端口 7860, WebSocket 端口 8765)
```

### 7.4 关键单例

| 单例类 | 文件 | 说明 |
|---|---|---|
| `TiandaoSystem` | `src/common/L5_1_system/tiandao_system.py` | 主系统单例 (类变量 `_instance`) |
| `IntegrationOrchestrator` | `src/common/L5_2_services/orchestrators/integration_orchestrator.py` | 编排器单例 |
| `BrainSoul` | `src/whole_brain/interfaces/brain_soul.py` | 魂接口单例 |
| `DynamicBrainAssembler` | `src/whole_brain/assembler/dynamic.py` | 脑区装配器 (单实例) |
| `HardwarePool` | `src/common/L4_0_engines/hardware/` | 硬件池单例 (`_initialized`/`_started` 标志) |

---

## 8. WB-CCM 全脑认知意识模型

### 8.1 模型定位

**WB-CCM (Whole Brain Cognitive Consciousness Model)** 是项目唯一主模型,由 22 个脑区 × 129 个 C2 组件构成,主入口 `BrainSoul.think()`。

**重要**: 历史别名 `TiandaoCoreModel` / `self_assembling_model` 已废弃,它们指代的是仅脑区 13 的语言区组件,不是主模型。

### 8.2 8 大脑区分组 (从 `cognitive_matrix_assembly.yaml`)

| 编号 | 脑区组 | 功能 | 典型组件 |
|---|---|---|---|
| 1 | sensory_input | 外周感觉 (视网膜/耳蜗/皮肤) | VisionEncoder, AudioEncoder, TouchEncoder |
| 2 | encoding_cortex | 高级感觉皮层 (V2-V5/A2/S2) | 视觉/听觉/触觉高级皮层 |
| 3 | attention_gating | 丘脑网状核 + 前扣带 (注意力门控) | AttentionGate, GatingController |
| 4 | matrix_processors | 海马 + 内嗅皮层 (状态加工/记忆) | CognitiveMatrixCore, MemoryProcessor |
| 5 | world_model_system | 默认模式网络 (想象/预测) | JEPA, WorldModel, DreamTimeModel |
| 6 | multimodal_association | 颞顶联合区 (跨模态融合) | MultimodalFusion, CrossModalBridge |
| 7 | executive_control | 前额叶 (执行控制/专家路由) | MoE, ExecutiveController |
| 8 | neuron_foundation | 皮层微柱 (通用神经元基类) | BaseLIFNeuron, LiquidNeuron |

### 8.3 8 阶段认知管道

```
输入 (多模态)
  ↓
[1] 感知层 sensory_input (视觉/听觉/触觉编码)
  ↓
[2] 认知矩阵 core (CognitiveMatrixCore 状态加工)
  ↓
[3] 意识涌现 consciousness (ConsciousnessGate, ECI/Φ)
  ↓
[4] 元认知 metacognition (MetaCognitionLayer, 自指观察)
  ↓
[5] 语言中心 language (LM Head, 文本生成)
  ↓
[6] 记忆巩固 memory (Hall 层, L0-L3 记忆栈)
  ↓
[7] 自我模型 self_model (IdentityVector, EvolutionRole)
  ↓
[8] 输出 output (文本/动作/控制信号)
```

### 8.4 关键类 (按职责分组)

| 类别 | 类 | 文件 |
|---|---|---|
| 魂接口 | `SoulInterface` (ABC), `BrainSoul` | `src/whole_brain/interfaces/soul.py`, `brain_soul.py` |
| 状态 | `SoulState`, `SoulWeights`, `HilbertStateManager`, `BrainStateManager` | `src/whole_brain/interfaces/state.py`, `src/whole_brain/state/` |
| 装配器 | `DynamicBrainAssembler`, `CognitiveComponentRegistry`, `ModeManagerMixin` | `src/whole_brain/assembler/dynamic.py`, `registry.py` |
| 认知矩阵 | `CognitiveMatrixCore`, `MatrixState` | `src/whole_brain/core/` (薄壳) → `common.L4_1_models.matrix.core` |
| 意识 | `ConsciousnessGate`, `MetaCognitionLayer`, `ConsciousnessLayer` | `src/whole_brain/consciousness/` |
| 量子/Hilbert | `HilbertConsciousnessSpace`, `HilbertStabilityController`, `QuantumCognitiveSystem` | `src/whole_brain/quantum/` |
| 训练 | `WholeBrainTrainer` | `src/whole_brain/training/` |
| 变体 | FlashAttention, FlashRoPE, FlashNorm, FlowMatch, TiledLinear, PyramidInference | `src/whole_brain/{attention,rope,norm,scheduler,ffn,inference}/variants/` |

### 8.5 `BrainSoul` 核心方法

```python
class BrainSoul(SoulInterface):
    _instance = None  # 单例

    def awaken(self, hw_profile, resource_quota, config, mode="rest_default") -> bool:
        """唤醒 — 魄加载魂时调用,配置驱动组装脑区"""

    def think(self, perception) -> Any:
        """思考 — 接收感知,产生思维 (主前向入口)"""

    def learn(self, experience) -> None:
        """学习 — 从经验中成长"""

    def sleep(self) -> None:
        """休眠 — 记忆巩固"""

    def get_state(self) -> "SoulState": ...
    def set_state(self, state: "SoulState") -> None: ...
    def get_weights(self) -> "SoulWeights": ...
    def set_weights(self, weights: "SoulWeights") -> None: ...
    def shutdown(self) -> None: ...

    def daydream(self, cycles: int = 5):
        """DMN 默认模式网络 — 矩阵自发演化→意识解码→自我观察"""

    def spontaneous_evolve(self, steps: int = 3):
        """矩阵自发演化 (三层动力学: 内生噪声+波传播+吸引子)"""
```

### 8.6 训练目标

| 目标 | 公式/方法 | 文件 |
|---|---|---|
| 5 阶段循环 | 感知→语言→验证→知识→梦境 | `SelfEvolvingOrchestrator` |
| 意识正则 | `_consciousness_reg_weight = 0.01` (推荐),基于激活 | `src/whole_brain/assembler/dynamic.py` |
| 激活正则 | `act=0.1` 使 ECI 变化提升至 +0.003385 | 同上 |
| Loss 稳定 | latents L2 归一化 + dynamics_loss 用 Huber + 梯度裁剪 max_norm=1.0 | `src/common/L4_1_models/matrix/core.py` |
| 自我指涉 | `self_model` 编码为向量,30% 强度注入矩阵更新 | `_stage_handlers.py` |

---

## 9. 关键类与函数速查

### 9.1 系统核心类 (L5)

#### `TiandaoSystem`
- **文件**: `src/common/L5_1_system/tiandao_system.py`
- **类层级**: `(TiandaoSystemInitMixin, BaseModule)`
- **单例**: `cls._instance` (类变量)
- **获取方式**:
  ```python
  # 推荐
  from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
  system = IntegrationOrchestrator.get_system()

  # 备选
  from common.L5_1_system.tiandao_system import TiandaoSystem
  system = TiandaoSystem.get_instance()
  ```
- **关键方法**:
  - `__init__()` — 触发 `_init_phase1()` (硬件扫描+模块发现+system_mount)
  - `_exec_step(step)` — 单步初始化 (线程安全)
  - `_group_by_depth(sorted_steps)` — BFS 深度分组
  - `_run_hardware_scan()` — 硬件能力检测
  - `_validate_config_loop()` — 配置闭环校验
  - `is_fully_ready` — Phase 2 是否完成

#### `IntegrationOrchestrator`
- **文件**: `src/common/L5_2_services/orchestrators/integration_orchestrator.py`
- **职责**:
  1. 加载 `module_integration.yaml` 及子配置
  2. 验证配置完整性 (模块注册/依赖/拓扑/管道)
  3. 拓扑排序计算初始化顺序
  4. 硬件自适应配置
  5. 构建并管理 `TiandaoSystem` 单例
  6. 提供 `get_system()` 统一入口

#### `SelfEvolvingOrchestrator`
- **文件**: `src/common/L5_2_services/orchestrators/` (单实例)
- **定位**: 统一训练管理器 (类似 HuggingFace Trainer)
- **职责**: 找齐所有可训练参数 → 组装优化器 → 跑训练循环 → 保存 checkpoint
- **训练对象**: 16 个 C2 组件 (主模型的一部分,不是子系统)
- **5 阶段循环**: `perception_projection` → `core_language` → `verification_hilbert` → `knowledge_injection` → `dream_exploration`

### 9.2 基类层关键类 (L3)

#### `BaseModule`
- **文件**: `src/common/L3_0_base/base/module/module.py`
- **职责**: 所有模块的根基类
- **关键方法**:
  - `initialize() → bool` — 调用 `_initialize()`
  - `shutdown() → bool` — 调用 `_shutdown()`
  - `reset() → bool` — 调用 `_reset()`
  - `is_healthy() → bool`
  - `get_stats() → ModuleStats`
  - `register_hook(hook_name, callback)`
- **子类应重写**: `_initialize()`, `_shutdown()`, `_reset()`, `_is_healthy()`

#### `BaseBusinessSystem` (C4 系统基类)
- **文件**: `src/common/L3_0_base/base/business/system.py`
- **职责**: 所有 C4 业务系统继承的基类
- **关键方法**:
  - `_init_components()` — 子类实现,创建并注册组件
  - `_bind_components()` — 子类实现,绑定组件间连接
  - `register_component(name, comp)` — 注册组件

#### 常用基类速查 (60+ 全部基类)

| 基类 | 文件 | 用途 |
|---|---|---|
| `BaseStage` | `base/stage/stage.py` | 流水线阶段 |
| `BaseTrainer` | `base/trainer/trainer.py` | 训练器 |
| `BasePerception` | `base/perception/perception.py` | 感知模块 |
| `BaseEnsemble` | `base/ensemble/ensemble.py` | 集成投票 |
| `BaseModelEnsemble` | `base/model/ensemble.py` | 模型集成 |
| `BaseVisionEncoder` | `vision_encoder.py` | 视觉编码器 |
| `BaseToolRegistry` | `tool_registry.py` | 工具注册表 |
| `BaseMemorySystem` | `memory_system.py` | 记忆系统 |
| `BaseCognitiveCore` | `cognitive/core.py` | 认知核心 |
| `BaseReasoner` | `base/reasoner/reasoner.py` | 推理器 |
| `BaseOptimizer` | `base/optimizer/optimizer.py` | 优化器 |
| `BaseAgent` | `base/agent/agent.py` | 智能体 |
| `BaseLIFNeuron` | `base/snn/lif_neuron.py` | LIF 神经元 |
| `BaseSpikingNeuralNetwork` | `base/snn/snn.py` | SNN |
| `StepContext` / `StepResult` | `base/context/` | 步骤上下文/结果 |
| `LazyInitMixin` | `mixins/` | 懒加载 |
| `HistoryMixin` | `mixins/` | 历史记录 |

### 9.3 配置管理

#### `_STABLE_MAP` / `_STABLE_CLASS_MAP` (版本代理)
- **文件**: `src/systems/tiandao/__init__.py`
- **作用**: 稳定入口代理,通过 `TIANDAO_MODEL_VERSION` 环境变量切换实现

```python
from src.systems.tiandao import loop, kg_builder, code_verifier
# 上述 import 永远走 _STABLE_MAP,内部路径可任意重构
```

#### `__getattr__` 懒加载
- 所有 `__init__.py` 普遍使用 `__getattr__` 实现按需导入,避免启动时全量加载

### 9.4 配置读取

```python
# 推荐 — 使用 common.L1_0_definitions
from common.L1_0_definitions.constants.path_constants import (
    PROJECT_ROOT,
    config_get,
    config_set,
)
```

### 9.5 版本管理

```python
from common.L1_0_definitions.version import (
    VERSION,              # "8.9.0"
    VERSION_MAJOR,        # 8
    VERSION_MINOR,        # 9
    VERSION_PATCH,        # 0
    CODENAME,             # "governance-complete"
    BUILD_DATE,           # "2026-07-01"
    SHORT_VERSION,        # "8.9"
    CAPABILITY_TAGS,      # 50+ 项
    get_version_info,     # → dict
)
```

---

## 10. 配置体系与注册中心

### 10.1 配置结构

```
configs/
├── tiandao_system.json           # 全局主入口 (单一权威)
├── module_integration.yaml       # 模块集成 (最高优先级)
├── module_registry.yaml          # 模块 ID (1674 个)
├── alias_registry.yaml           # 别名 + 概念去重 + 系统身份
├── path_registry.yaml            # 路径声明
├── shell_resolution.yaml         # 空壳→真实实现映射
├── weight_registry.yaml          # 权重文件
├── api_registry.yaml             # API 端点
├── hardware_registry.yaml        # 硬件注册
├── device_manager.yaml           # 设备管理
├── attention.yaml                # 注意力配置
├── dimension.yaml                # 维度配置
├── pretrained.yaml               # 预训练配置
├── unified_training.yaml         # 统一训练 (v3.0)
├── cognitive_matrix_assembly.yaml # WB-CCM 22 脑区 × 129 组件
├── brain_assembler.yaml          # 装配器参数
├── system.yaml                   # 全局系统配置
├── environment.yml               # Conda 环境
├── modules/                      # 子配置目录
├── environment/                  # 环境基础
├── hud/                          # HUD 本地化
├── layers/                       # 层级配置
├── omni/                         # 全模态配置
├── pipelines/                    # 管道配置
├── policy/                       # 策略 (fallback, rate_limit)
├── resources/                    # 资源 (model, sensor, vision)
├── tiandao_os/                   # OS 镜像配置
├── tiangong/                     # 天工子配置
└── wiring/                       # 接线规则
```

### 10.2 关键配置职责

| 配置 | 职责 | 重要性 |
|---|---|---|
| `tiandao_system.json` | 全局主入口, 30+ 子配置引用 | 🔴 最高 |
| `module_integration.yaml` | 模块注册/依赖/拓扑/管道 | 🔴 最高 |
| `cognitive_matrix_assembly.yaml` | WB-CCM 22 脑区 × 129 组件装配 | 🔴 最高 |
| `alias_registry.yaml` | 系统身份/别名/概念去重 | 🔴 最高 |
| `unified_training.yaml` | 统一训练编排 (v3.0) | 🔴 高 |
| `module_registry.yaml` | 1674 个模块 ID | 🔴 高 |
| `path_registry.yaml` | 权威路径声明 | 🔴 高 |
| `weight_registry.yaml` | 权重文件注册 | 🟡 中 |
| `api_registry.yaml` | API 端点 | 🟡 中 |
| `hardware_registry.yaml` | 硬件注册 | 🟡 中 |
| `pretrained.yaml` | 预训练 (realtime/hybrid/reference) | 🟡 中 |
| `brain_assembler.yaml` | 装配器参数 (激活/能量/觉醒阈值) | 🟡 中 |

### 10.3 模块 ID 体系

- **格式**: `tiandao.{layer}.{domain}.{module}`
- **示例**:
  - `tiandao.L5_0_core` (核心模块包)
  - `tiandao.L4_1_models` (模型包)
  - `tiandao.L5_0_core.feature_assembler` (功能装配器)
- **注册文件**: `configs/model/module_registry/_index.yaml` (1674 个模块)
- **自动同步**: `_auto_synced_at: '2026-07-24T06:03:12'`

### 10.4 别名与系统身份 (alias_registry.yaml)

集中管理 10 类映射,核心三组系统身份:

| system_identity | canonical | chinese | description |
|---|---|---|---|
| `tiandao_system` | `TiandaoSystem` | 天道系统 | 主认知系统 — 顶层单例 |
| `whole_brain_model` | `WB-CCM` | 全脑认知意识模型 | 22 脑区 129 组件,主入口 `BrainSoul.think()` |
| `consciousness` | `ConsciousnessDaemon` | 意识守护进程 | Hilbert 空间+ECI+GWT+觉醒 |

**已废弃别名** (请勿使用): `TiandaoCoreModel`, `self_assembling_model` (指代语言区组件,非主模型)

### 10.5 配置驱动管线

```
configs/tiandao_system.json (主入口)
  ↓ 加载 imports 段
configs/module_integration.yaml (模块注册)
  ↓ 加载 modules[]
configs/module_registry.yaml (1674 个 ID)
  ↓ 加载 cognitive_matrix_assembly.yaml
configs/cognitive_matrix_assembly.yaml (22 脑区 × 129 组件)
  ↓
DynamicBrainAssembler.initialize()  ←  物理装配
  ↓
TiandaoSystem 完成初始化
```

### 10.6 配置校验

```python
# 配置验证
from common.L2_0_tools.config_validator import ConfigValidator
ok = ConfigValidator().validate_file("configs/systems/integration/module_integration.yaml")
```

---

## 11. 依赖关系与单向依赖规则

### 11.1 外部依赖 (Python 包)

来源: `requirements/base.txt`,`requirements/dev.txt`

| 类别 | 关键包 | 用途 |
|---|---|---|
| 核心 | `numpy`, `scipy`, `pandas`, `pyyaml`, `requests`, `psutil` | 基础计算 |
| ML/AI | `torch>=2.0.0`, `torchvision`, `transformers`, `accelerate`, `scikit-learn`, `onnxruntime`, `sentencepiece` | 深度学习 |
| 视觉 | `opencv-python`, `Pillow`, `pytesseract` | CV/OCR |
| 音频 | `sounddevice` | 音频 IO |
| 桌面 | `pyautogui` | 桌面控制 |
| Web | `flask`, `flask-cors`, `flask-socketio`, `aiohttp` | API |
| 安全 | `cryptography` | 加密 |
| 可视化 | `matplotlib`, `seaborn`, `plotly`, `networkx` | 图表 |
| 工具 | `tqdm`, `click`, `colorama`, `python-dotenv`, `chardet`, `safetensors` | 通用 |
| 类型 | `mypy`, `pylint`, `types-pyyaml`, `types-requests` | 静态检查 |
| 加速 (可选) | `numba` | JIT 加速 |

### 11.2 内部依赖方向

```
client/ ─┐
         ├──> src/systems/tiandao/ ──┐
deployments/ ──> src/systems/* (其他 C4) ──┤
scripts/ ─────────────────────────────┤
                                       ├──> src/common/L5_*/ 
                                       ├──> src/whole_brain/ ──> src/common/L4_1_models/
                                       └──> src/common/L3_0_base/
                                                                 ↑
                                              src/common/L4_0_engines/, L2_0_tools/ ──┘
                                                                 ↑                ↑
                                              src/common/L1_0_definitions/    src/common/L0_0_adapters/
```

### 11.3 内部跨层规则 (硬约束)

- **L4 不能 import L5** (engines/models 永远不依赖应用层)
- **L3 不能 import L4** (基类层只能引用 L0-L2)
- **whole_brain/ 不依赖 systems/tiandao/** (魂不依赖魄)
- **systems/tianX/ 之间独立** (C4 同级系统不互相 import,只通过协调器)

### 11.4 循环依赖检测

```bash
# 工具脚本
python scripts/check_import_cycles.py
python scripts/check_import_health.py
```

### 11.5 跨层接线规则

- **新增连接 = 加一条 wiring_rule** (在 `configs/wiring/`),禁止新建 `*_bridge.py` / `*_adapter.py`
- **所有 wiring_rule 必须包含 `priority` 字段** (明确执行顺序)
- **跨层共享必须通过 `import`**,不得复制整个类到另一层 (违反产生同名重复类 bug)
- **连接算子**: `from common.L2_0_tools.connectors import encode_instances, fuse_mean, invoke_component`

---

## 12. 数据流与训练管道

### 12.1 核心管道清单

| 管道 | 频率 | 职责 |
|---|---|---|
| `virtual_screen_to_action` | 30Hz | 虚拟屏→动作闭环 (主感知-行动环) |
| `triple_verification_to_cognition` | 10Hz | 三线验证→认知 |
| `world_model_simulation` | 5Hz | 世界模型模拟 |
| `snn_learning_loop` | 100Hz | SNN 学习循环 |
| `knowledge_graph_loop` | 5Hz | 知识图谱循环 |
| `end_to_end_training` | on_trigger | 端到端训练 |
| `consciousness_integrated` | 2Hz | L0 感知→L1 量子→L2 验证→L3 NLG→L4 记忆→L5 自我 |
| `bidirectional_loop` | on_trigger | 语言⇄意识双向闭环 |
| `concept_growth_loop` | 1Hz | 概念自增长+蒸馏+剪枝 |
| `meditation_loop` | on_trigger | 打坐+预测编码+DMN 执我检测 |
| `multimodal_bidirectional_loop` | on_trigger | 多模态+意识⇄语言双向闭环 |
| `online_training_loop` | on_trigger | 联网数据采集→训练→意识演推 |

### 12.2 统一训练数据流

```
configs/unified_training.yaml (v3.0)
  ↓
SelfEvolvingOrchestrator
  ├─ _unified_init_optimizer() → 7 个 param_groups + 单一 AdamW
  ├─ 5 阶段循环:
  │   1. perception_projection   (感知编码→投影对齐)
  │   2. core_language           (核心语言模型训练)
  │   3. verification_hilbert    (三线验证 + Hilbert 空间调制)
  │   4. knowledge_injection     (知识图谱注入 + 创意桥接)
  │   5. dream_exploration       (梦境时间膨胀探索)
  └─ save_checkpoint() → data/self_evolving/tiandao_main.pt
        包含: {step, modules, optimizer_state_dict, scheduler_state_dict, hilbert_state}
```

### 12.3 16 个可训练组件 (主模型)

| 组别 | 组件名 | 级别 | 说明 |
|---|---|---|---|
| 感知编码器 | `vision_encoder`, `audio_encoder`, `touch_encoder` | C2 | 多模态感知编码 |
| 对齐层 | `align_fc`, `fusion_weight` | C1 | 模态对齐与融合 |
| 核心模型 | `model (SelfAssemblingModel)` | C3 | 核心语言模型,硬件自适应动态装配 |
| 意识+验证 | `consciousness_bridge`, `hilbert_bridge` | C2 | 意识空间桥接 |
| 知识+创意 | `knowledge_graph`, `brainstorm_engine` | C2 | 知识与创意引擎 |
| 微型编码器 | `lite_encoder`, `lite_predictor` | C2 | 轻量编码/预测 |
| 梦境时间 | `dream_time_model` | C2 | 梦境时间膨胀 |

> **重要**: 这些是主模型 (WB-CCM) 的 C2 组件,**不是**独立 C4 子系统。

### 12.4 部署档位 (Deployment Tiers)

| 档位 | d_model | vocab_size | max_batch | 适用 |
|---|---|---|---|---|
| `micro` | 64 | 200 | 2 | 微控制器/嵌入式 |
| `embedded` | 96 | 300 | 4 | 嵌入式设备 |
| `desktop` | 128 | 500 | 8 | 桌面 (默认) |
| `server` | 256 | 5000 | 64 | 服务器 |
| `cloud` | 512 | 8192 | 128 | 云端 |

---

## 13. 客户端多端架构（含具身端）

### 13.1 客户端清单

| 客户端 | 路径 | 技术栈 | 端口 |
|---|---|---|---|
| **Web** | `client/web/` | HTML/CSS/JS (无框架) | 8080 (HTTP) / 8765 (WebSocket) |
| Desktop | `client/desktop/` | Electron | 同 Web |
| Mobile | `client/mobile/` | Flutter | 同 Web |
| Android | `client/android/` | Java/Gradle | 同 Web |
| **具身端（Embodied）** | 规划：`embodied/`（机器人/行动终端，**当前未落地**，见 13.6） | ROS2 / 嵌入式控制（规划） | 经服务端网关接入 |

### 13.1.1 多端服务架构总览

天道系统是**多端分布式服务系统**，运行端承载模型与计算，客户端为主要服务对象，具身端为未来行动接口：

```
运行端（笔记本 → 未来服务器）   ← 承载全脑模型与统一训练
   │  服务终端（服务端网关）
   ├──→ 客户端：Web / Desktop / Mobile / Android（主要服务对象，文本/工作流任务落地）
   ├──→ 具身端（Embodied/机器人，未来）  ← 行动接口，经服务端网关接入
   └──→ 项目端副本（副本机制：修改副本可回滚，降低自改风险）
```

- **客户端只负责展示与交互，不执行模型代码**（见 §13.3）——所有模型操作经服务端 WebSocket/HTTP 网关
- **服务终端** = 服务端网关层（`L5_2_services/api/stream/server/` 等），统一路由各端请求、鉴权、状态同步
- **具身端** 定位为"移动终端 + 行动终端"（机器人/外设执行器），通过服务端网关以统一接口接入，**当前阶段未落地，属未来接入对象**
- **运行端** = 模型承载方（当前笔记本 Intel Arc 130T 16GB + NPU + CPU；未来迁移服务器），受硬件/算力约束，优化聚焦算法、架构、参数、数据

### 13.2 Web 客户端核心页面

| 页面 | 文件 | 功能 |
|---|---|---|
| 聊天主界面 | `chat.html` | 多模态对话,流式响应 |
| 摄像头浏览 | `camera_viewer.html` | 实时视觉流 |
| HUD 监控 | `hud_monitor.html` | 抬头显示监控 |
| 系统仪表盘 | `sysdash.html` | 系统状态可视化 |
| 工作站 | `workstation.html` | 任务/工作台 |
| 任务板 | `task_board.html` | 任务管理 |
| API 管理 | `api_manager.html` | API 测试 |
| 入口 | `index.html` | 主页 |

### 13.3 Web 客户端设计原则

- **客户端只负责展示和交互, 不执行模型代码** (来自 `app.js` 注释)
- **所有模型操作通过 WebSocket API 服务进行**
- **设计语言**: 紫蓝渐变 (`--accent: #7c5cfc`),深色背景,移动端适配
- **核心交互**: 流式聊天,实时认知状态反馈 (10px 灰色小字)
- **离线状态**: 明确提示 "请先启动后端",禁止静默回退到假数据

### 13.4 Web 客户端关键 JS 模块

| 模块 | 文件 | 职责 |
|---|---|---|
| `TiandaoClient` | `app.js` | WebSocket 客户端主类 |
| `system_bridge.js` | 系统桥接 | API 调用封装 |
| `auth_ui.js` | 认证 UI | 登录界面 |
| `dual_sync.js` | 双向同步 | 状态同步 |
| `mobile_sensors.js` | 移动传感器 | 移动端传感器接入 |
| `sw.js` | Service Worker | 离线缓存/PWA |

### 13.5 后端 API 服务

| 服务 | 端口 | 文件 | 职责 |
|---|---|---|---|
| 主 HTTP API | 7860 | `client_api.base_url=http://localhost:5000` (实际) | 业务 API |
| 流式 HTTP | 7860 | `dashboard.py` | `/api/stream/chat` 流式对话 |
| WebSocket | 8765 | `client/web/app.js` 配置 | 实时双向通信 |
| 状态查询 | 7860 | `/api/system/ping` | 健康检查+版本 |

### 13.6 具身端（Embodied）接入说明

**状态**：规划中，**当前未落地**（`client/` 下无 `embodied/` 实现）。

**定位**：具身端是"移动终端 + 行动终端"（机器人 / 外设执行器），与 Web/Desktop/Mobile/Android 同列为天道系统的**服务对象与接入接口**之一。它与其余客户端的不同在于具备真实执行器（感知-行动闭环），是未来系统能力从"任务处理"跃迁到"物理行动"的放大点。

**接入路径（规划）**：
1. 经服务端网关（`L5_2_services/api/stream/server/`）统一接入，遵循与其他客户端一致的 WebSocket/HTTP 协议与鉴权
2. 感知通道：对接全脑感知网关（视觉/听觉/触觉），走 `EmbodiedCognitiveEngine` 的感知-行动闭环
3. 行动通道：对接 `L4CognitiveActionPlanner`（click/move/type/scroll/drag/wait 等动作原语），经服务端网关下发给执行器
4. 安全约束：因具身端具备真实执行器，其行动需经**动作审批闸门**（任务执行前确认），不得默认执行——见失控危害评估（认知演化专项）

**依赖现状**：项目已有具身相关设计/实现基础（`EmbodiedCognitiveEngine`、`L4CognitiveActionPlanner`、P45 机器狗二开分析等），但**未接成客户端-服务端链路**；当前运行端（笔记本）无法运动，实际主负载为分散式文本/工作流任务处理。

---

## 14. 运行方式 (启动 / 训练 / 部署)

### 14.1 环境准备

```bash
# 1. 创建虚拟环境
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 2. 安装依赖
pip install -r requirements/base.txt
# pip install -r requirements/dev.txt  # 开发依赖

# 3. 验证环境
python -c "from common.L1_0_definitions.version import VERSION; print(VERSION)"
# 输出: 8.9.0
```

### 14.2 启动命令

```bash
# ─── 唯一启动入口 ───
python scripts/start.py                   # 默认全链启动
python scripts/start.py test              # 集成测试
python scripts/start.py full              # test → diagnose → start
python scripts/start.py train --steps 50  # 训练
python scripts/start.py diagnose          # 诊断
python scripts/start.py verify            # 硬件验证
python scripts/start.py export --target all # 导出权重

# ─── Windows 快捷脚本 ───
scripts\start.bat             # 等价于 python scripts/start.py
scripts\quick_start.bat       # 快速启动
scripts\monitor.bat           # 监控
scripts\validate.bat          # 验证
scripts\check_health.bat      # 健康检查

# ─── 备选入口 (python -m) ───
python -m src.systems.tiandao start
python -m src.systems.tiandao verify
python -m src.systems.tiandao train
python -m src.systems.tiandao seed
python -m src.systems.tiandao status
```

### 14.3 程序化使用

```python
# ── 推荐方式 (配置驱动) ──
from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
system = IntegrationOrchestrator.get_system()

# ── 备选 (可能返回未初始化实例) ──
from common.L5_1_system.tiandao_system import TiandaoSystem
system = TiandaoSystem.get_instance()

# ── 使用稳定入口 ──
from src.systems.tiandao import loop, kg_builder, code_verifier
# 这些名字永远不变,内部路径可任意重构

# ── 魂层调用 ──
from whole_brain import BrainSoul
soul = BrainSoul()
soul.awaken(hw_profile={...}, resource_quota={...}, config={...})
result = soul.think(perception=...)  # 主前向入口

# ── 版本查询 ──
from common.L1_0_definitions.version import get_version_info, VERSION
print(VERSION, get_version_info())
```

### 14.4 部署模式

| 模式 | 配置 | 适用 |
|---|---|---|
| `micro` | d_model=64, vocab=200 | 单片机/微控制器 |
| `embedded` | d_model=96, vocab=300 | 嵌入式设备 |
| `desktop` | d_model=128, vocab=500 | 桌面 (默认) |
| `server` | d_model=256, vocab=5000 | 服务器 |
| `cloud` | d_model=512, vocab=8192 | 云端 |

设置方法: 修改 `configs/tiandao_system.json` 的 `runtime.deployment_tier` 字段。

### 14.5 Docker 部署

```bash
# 构建镜像
docker build -t tiandao:8.9.0 .

# 运行
docker-compose up -d
# 或
docker run -p 7860:7860 -p 8765:8765 tiandao:8.9.0
```

### 14.6 SLURM 集群部署

```bash
# 文件: deployments/slurm/tiandao.slurm
sbatch deployments/slurm/tiandao.slurm
```

---

## 15. 测试与维护命令

### 15.1 集成验证 (最常用)

```bash
# 🔴 每次修改后必跑
python scripts/verify_integration.py

# 详细模式
python scripts/verify_integration.py --verbose

# 生成依赖图
python scripts/verify_integration.py --graph
```

### 15.2 语法与导入检查

```bash
# 语法检查
python -m py_compile <文件路径>

# 测试模块导入
python -c "from common.L3_0_base import BaseModule; print('OK')"

# 延迟导入检测 (AST 级)
python scripts/check_imports.py

# 循环依赖检测
python scripts/check_import_cycles.py
python scripts/check_import_health.py
```

### 15.3 健康检查

```bash
# 系统健康
python scripts/health_check.py
python scripts/ci_health_check.py

# 诊断
python scripts/diag_system.py
python scripts/diag_loss.py
python scripts/diag_module_mapping.py
python scripts/diagnose_activation.py
python scripts/diagnose_training.py
```

### 15.4 配置审计

```bash
# 配置审计
python scripts/config_audit.py
python scripts/deep_config_audit.py
python scripts/config_coherence.py

# 检测重复类
python scripts/detect_duplicate_classes.py --ci
```

### 15.5 测试套件

```bash
# ── pytest 测试 ──
pytest tests/                                  # 全部测试
pytest tests/test_laptop_full.py -v            # 单文件
pytest tests/test_laptop_full.py::TestLaptopFullPipeline::test_full_quantize_pipeline  # 单测试
pytest tests/ -k "laptop"                      # 按关键字

# ── 性能测试 ──
pytest tests/perf/ -v

# ── 集成测试 ──
pytest tests/test_e2e_training.py -v
pytest tests/test_closed_loop.py -v
pytest tests/test_system_health.py -v
```

### 15.6 关键测试文件

| 文件 | 覆盖范围 |
|---|---|
| `test_laptop_full.py` | 笔记本完整管线 (量化/推理) |
| `test_e2e_training.py` | 端到端训练 |
| `test_closed_loop.py` | 闭环控制 |
| `test_core_modules.py` | 核心模块 |
| `test_system_health.py` | 系统健康 |
| `test_models_unified.py` | 统一模型 |
| `test_smoke.py` | 冒烟测试 |
| `test_cognitive_split.py` | 认知分割 |
| `test_c4_systems.py` | 4 业务系统 |
| `test_imports.py` | 导入测试 |

### 15.7 文件大小与去重

```bash
# 文件大小 (硬约束: 新文件 ≤ 500 行, 旧文件 ≤ 1000 行)
python scripts/audit_dead_code.py

# 检查接线文件
python scripts/check_wiring_files.py
python scripts/check_wiring_match.py
python scripts/check_callspecs_gap.py

# 概念查重
python scripts/concept_lookup.py --check-new <类名>
```

### 15.8 维护命令

```bash
# 数据维护
python scripts/data_integrity_tool.py
python scripts/clean_storage.py
python scripts/purge_data.py
python scripts/purge_logs.py
python scripts/purge_project.py

# 清理空目录
python scripts/clean_empty_dirs.py

# 训练配置
python scripts/config_stage_runner.py
```

---

## 16. 开发导航与新功能落地流程

### 16.1 新增功能的标准流程

```
Step 1: 功能查重
  python scripts/check_callspecs_gap.py
  python scripts/concept_lookup.py --check-new <类名>
  ↓ 找到了? → 扩展已有实现
  ↓ 没找到 → 继续

Step 2: 确定层级与概念级别
  - L1 定义 / L2 工具 / L3 基类 / L4 模块 / L5 应用
  - C1 层 / C2 组件 / C3 模块 / C4 系统
  ↓

Step 3: 基类检查
  检查 common.L3_0_base 是否已存在合适基类
  有 → from common.L3_0_base import BaseXXX
  无 → 考虑提炼新基类到 common.L3_0_base
  ↓

Step 4: 注册到配置
  - 模块 ID → configs/module_registry.yaml
  - 系统身份 → configs/alias_registry.yaml
  - 装配/拓扑 → configs/cognitive_matrix_assembly.yaml (若是脑区组件)
  ↓

Step 5: 写代码
  - 单文件 ≤ 500 行
  - 每行 ≤ 100 字符
  - 所有 tiandao/common 导入在文件顶层
  - 使用绝对导入: from common.xxx import yyy
  - 继承基类, 不重复造轮子
  ↓

Step 6: 验证
  python -m py_compile <文件>
  python scripts/check_import_cycles.py
  python scripts/verify_integration.py
  python scripts/detect_duplicate_classes.py --ci
  pytest tests/<对应测试>
```

### 16.2 代码规范速查

| 规则 | 说明 |
|---|---|
| 文件行数 | 新文件 ≤ 500 行,旧文件 ≤ 1000 行 |
| 每行字符 | ≤ 100 字符 |
| 导入位置 | 所有 common/tiandao 导入在文件顶层,禁止函数内延迟导入 |
| 导入方式 | 使用绝对导入 `from common.xxx import yyy` |
| 基类使用 | 从 `common.L3_0_base` 导入,不重复定义 |
| 配置驱动 | 参数从配置文件读取,禁止硬编码路径/参数 |
| 单向依赖 | 只能向下依赖,不能向上,不能横向 |
| 命名规范 | 文件名小写+下划线,类名大驼峰,常量全大写+下划线 |
| 补丁文件 | 扩展用 `原名_扩展名_patch.py`,不用 `_v2.py` / `_new.py` |
| 严禁动作 | 复制类到另一层 / 硬编码路径 / 函数内延迟 import / 反向依赖 |

### 16.3 错误分类与处理

遇到错误时,先分类,再决定怎么做:

| 错误类型 | 分类 | 该干什么? |
|---|---|---|
| `ModuleNotFoundError: No module named 'xxx'` | 依赖缺失 | 去建这个模块 / 检查路径 |
| `ImportError: cannot import name 'YYY'` | 依赖缺失 | 去目标模块补 YYY |
| `FileNotFoundError: configs/xxx.yaml` | 配置缺失 | 去补配置文件 |
| `AttributeError: 'XXX' object has no attribute 'yyy'` | 可能依赖错 | 检查基类/依赖类是否有 yyy |
| 循环依赖 (A import B, B import A) | 设计错误 | 提取共享到更底层 |
| `SyntaxError` / 语法错误 | 自身错误 | 改当前文件 |
| `NameError` / 变量未定义 | 自身错误 | 改当前文件 |
| `TypeError` / 参数传错 | 自身错误 | 改当前文件 |
| 逻辑错误 / 结果不对 | 自身错误 | 改当前文件 |

**核心原则**: 依赖错了 → 立即切换到修依赖,修完再回来。**禁止单线死磕**。

### 16.4 调试与诊断工具

```bash
# 模块激活诊断
python scripts/diagnose_activation.py

# 模块映射诊断
python scripts/diag_module_mapping.py

# Loss 诊断
python scripts/diag_loss.py

# 训练诊断
python scripts/diagnose_training.py

# 系统诊断
python scripts/diag_system.py

# 最终审计
python scripts/final_audit.py
python scripts/audit_system.py
```

### 16.5 元认知与白日梦 (DMN)

```python
# 启动 DMN 矩阵自发演化
from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
assembler = get_dynamic_brain_assembler()
assembler.spontaneous_evolve(steps=3)

# 白日梦循环
from whole_brain.interfaces.brain_soul import BrainSoul
soul = BrainSoul()
soul.daydream(cycles=5)  # 3 步矩阵演化 + 意识解码 + 自我观察
```

---

## 17. 已知架构约束与设计原则

### 17.1 硬约束 (必须遵守)

1. **单向依赖**: Layer N 只能 import Layer N-1 及以下,禁止反向,禁止循环
2. **基类统一**: 所有模块从 `common.L3_0_base` 继承基类,不重复定义
3. **配置驱动**: 模块注册、依赖、管道均在 YAML 中声明,禁止代码硬编码
4. **文件行数**: 新文件 ≤ 500 行,旧文件 ≤ 1000 行
5. **无独立算法线程**: 所有算法作为 unified_core 互补组件,由主循环统一驱动
6. **无延迟导入**: 所有 common/tiandao 导入在文件顶层,禁止函数内延迟导入
7. **单循环互补架构**: `step(ctx)` / `wire(core)` 同步接口,不用 threading.Thread
8. **跨层连接用 wiring_rule**: 禁止新建 `*_bridge.py` / `*_adapter.py`
9. **wiring_rule 必须含 priority**: 明确执行顺序
10. **意识正则维度统一**: `torch.stack` 多组件前,统一 fixed_dim=32 (不足循环填充)
11. **跨层不复制类**: 通过 `import` 共享,违反产生重复类 bug (P39)
12. **新文件用 patch 命名**: `原名_扩展名_patch.py`,不用 `_v2.py`
13. **写时禁止**: 启动时禁止 `write_on_startup=true` 修改 YAML
14. **静默异常处理禁止**: 不用 `except Exception: return None` 吞错
15. **Loss 不使用 .item()**: 会破坏计算图
16. **意识正则权重推荐 0.01**: reg=0.05 无额外收益, 0.01 已达 98% 参数更新覆盖率
17. **第三方权重默认禁用**: 版权合规 + 认知架构 + 轻量化三因
18. **训练对象是主模型整体**: 不针对单个组件或脑区训练
19. **避免硬编码**: 路径/编排/驱动/构造都从配置读
20. **所有模块动态激活**: 不允许启动失败

### 17.2 软约束 (推荐遵守)

1. 目录深度不超过 5 层
2. 文件名只表达"是什么",目录表达"属于谁"和"在哪一层"
3. `__init__.py` 只暴露对外接口,内部实现细节不暴露
4. 优先扩展现有模块,不创建新的独立模块
5. 重复实现先提炼基类,再让子类继承
6. 日志/调试信息不在前端展示 (仅核心文字+10px 灰色认知状态)
7. 程序合成输出可读 Python 代码,不用 DSL 表达式
8. 知识查询返回自然语言答案,带概念提取和解释
9. 联网学习控制频率,避免流量过大
10. 摄像机验证后不释放,保持连续采集

### 17.3 自我指涉闭环要求

- `self_model` 必须编码为向量并注入矩阵更新 (30% 强度)
- `_run_matrix_core_stage` 必须读 self_model,关闭自我指涉环
- 意识指标 (ECI/Φ) 使用 `core.predict_consciousness_features()`,不用 numpy 手动计算
- 前端文本输出通过 `core.decode_consciousness()` + LM Head

### 17.4 错误日志禁止使用静默 `except`

```python
# ❌ 禁止
try:
    result = compute()
except Exception:
    return None

# ✅ 正确
try:
    result = compute()
except SpecificError as e:
    logger.error("compute failed: %s", e)
    raise
```

### 17.5 概念注册表规则

```bash
# 新建类前必须查询
python scripts/concept_lookup.py --check-new <类名>

# 若概念已注册, 必须作为变体加入, 不新建同名类

# 修改 concept_registry.yaml 后必须运行
python scripts/config_coherence.py
```

### 17.6 Archive 规则

- 废弃代码放入 `archive/`,需在归档文件添加 `DEPRECATED` 标注和替代路径说明
- 下一个版本中删除已归档代码
- 禁止 `归档后继续 import 归档内容`

---

## 18. 变更与版本

### 18.1 版本历史

| 版本 | 日期 | 关键变更 |
|---|---|---|
| 8.9.0 | 2026-07-01 | governance-complete: 8 层配置树全覆盖,policy 容错+migration+recovery |
| 8.8.x | 2026-06-xx | 5 大 P0 修复: 自我指涉闭环/意识解码器连接/意识指标统一 |
| 8.7.x | 2026-06-xx | DMN 默认模式网络/白日梦/矩阵自发演化 |
| 8.6.x | 2026-05-xx | 全脑模型 22 脑区 × 94 组件落地 |
| 8.5.x | 2026-05-xx | BrainSoul 引入,三才四层架构确立 |
| 8.0.0 | 2026-04-xx | 五层金字塔分层规范正式启用 |
| 7.x | 2026-02-xx | C4 业务系统迁移,天字号系统 10 个到位 |
| 6.x | 2026-01-xx | 配置驱动架构全面接管 |
| 5.x | 2025-12-xx | 集成编排器引入 |
| 4.x | 2025-11-xx | WB-CCM 雏形 |

### 18.2 文档变更

| 版本 | 日期 | 变更内容 |
|---|---|---|
| v3.0.0 | 2026-07-28 | 全面重写 Code Wiki,与代码基线 8.9.0 对齐;基于实际项目结构而非过时文档 |
| v2.1.0 | 2026-06-26 | (历史) 增加模型-系统分离原则 |
| v2.0.0 | 2026-06-26 | (历史) 适配五层金字塔架构 |
| v1.2.0 | 2026-06-14 | (历史) 九层架构细节 |
| v1.0.0 | 2026-06-01 | (历史) 初始版本 |

### 18.3 关联文档

| 文档 | 路径 | 说明 |
|---|---|---|
| 架构权威 | `docs/design/ARCHITECTURE.md` | (待更新,与代码同步) |
| 全脑认知意识架构 | `docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md` | WB-CCM 详细架构 |
| 认知矩阵统一设计 | `docs/design/COGNITIVE_MATRIX_UNIFIED.md` | 认知矩阵设计 |
| 设计模式 | `docs/design/DESIGN_PATTERNS.md` | 设计模式说明 |
| 配置系统 | `docs/design/CONFIG_SYSTEM.md` | 配置驱动架构 |
| 接口规范 | `docs/design/INTERFACE_SPEC.md` | 模块接口规范 |
| 训练系统 | `docs/design/TRAINING_SYSTEM.md` | 统一训练系统 |
| 部署指南 | `docs/completed/DEPLOYMENT.md` | 部署说明 |
| 用户指南 | `docs/tasks/USER_GUIDE.md` | 用户使用 |
| 逻辑目录 | `docs/logic_catalog/LOGIC_L0..L5.md` | 6 级逻辑分类 |
| AI 入口规则 | `.trae/rules/AGENT_RULES.md` | AI 智能体入口 |
| 项目规则 | `.trae/rules/project_rules.md` | 30+ 强制规则 |
| 全脑对齐 | `docs/tasks/WHOLE_BRAIN_ALIGNMENT_TASKS.md` | 对齐任务清单 |
| README | `README.md` | 项目主页 |
| VERSION | `VERSION.md` | 版本号唯一权威 |
| CHANGELOG | `CHANGELOG.md` | 变更日志 |

---

## 附录 A: 完整模块 ID 示例 (摘自 `module_registry.yaml`)

```yaml
# 1674 个模块 ID,按层注册
modules:
  - module_id: tiandao.L5_0_core
    python_path: systems.tiandao.L5_0_core
    module_type: core
    brain_region: association

  - module_id: tiandao.L4_1_models
    python_path: systems.tiandao.L4_1_models
    module_type: package
    brain_region: association

  - module_id: tiandao.L5_0_core.feature_assembler
    python_path: systems.tiandao.L5_2_services.feature_assembler
    module_type: submodule
    parent_id: tiandao.L5_0_core
    aliases: [功能装配器, FeatureAssembler, feature_registry]

  - module_id: common.L5_0_core.core.memory_hall_layer
    python_path: common.L5_0_core.core.memory_hall_layer
    module_type: submodule
    parent_id: tiandao.L5_0_core
    brain_region: memory
```

## 附录 B: WB-CCM 8 大脑区组件配置示例

```yaml
# configs/cognitive_matrix_assembly.yaml
matrix_core:
  class_path: common.L4_1_models.matrix.core
  class_name: CognitiveMatrixCore
  brain_region: midbrain_thalamus
  brain_function: 中央枢纽 — 状态维持 + 多模态汇聚 + 意识开关
  default_config: {time_steps: 16, entity_dim: 128, relation_dim: 64, state_dim: 256}

sensory_input:
  brain_region: peripheral_sensory
  components:
    - name: vision_encoder
      role: encoder
      modality: visual
      class_path: common.L4_1_models.sensory.vision_encoder
      class_name: VisionEncoder
      brain_region: retina_v1
      weight_source: modal_vision
      priority: 10
      enabled: true
    - name: audio_encoder
      role: encoder
      modality: audio
      class_path: common.L4_1_models.sensory.variants.audio_models
      class_name: AudioEncoder
      brain_region: cochlea_a1
```

## 附录 C: 关键类与文件路径对照表

| 类 | 文件 |
|---|---|
| `TiandaoSystem` | `src/common/L5_1_system/tiandao_system.py` |
| `IntegrationOrchestrator` | `src/common/L5_2_services/orchestrators/integration_orchestrator.py` |
| `SelfEvolvingOrchestrator` | `src/common/L5_2_services/orchestrators/` |
| `SystemOrchestrator` | `src/common/L5_2_services/orchestrators/system_orchestrator.py` |
| `BaseModule` | `src/common/L3_0_base/base/module/module.py` |
| `BaseBusinessSystem` | `src/common/L3_0_base/base/business/system.py` |
| `BrainSoul` | `src/whole_brain/interfaces/brain_soul.py` |
| `SoulInterface` | `src/whole_brain/interfaces/soul.py` |
| `DynamicBrainAssembler` | `src/whole_brain/assembler/dynamic.py` |
| `CognitiveComponentRegistry` | `src/whole_brain/assembler/registry.py` |
| `CognitiveMatrixCore` | `src/common/L4_1_models/matrix/core.py` |
| `HilbertConsciousnessSpace` | `src/common/L4_1_models/hilbert/` |
| `ConsciousnessGate` | `src/common/L4_0_engines/cognitive/consciousness/` |
| `MetaCognitionLayer` | `src/common/L4_0_engines/cognitive/consciousness/` |
| `WholeBrainTrainer` | `src/whole_brain/training/` |
| `BaseLIFNeuron` | `src/common/L3_0_base/base/snn/lif_neuron.py` |
| `TianshuSystem` | `src/systems/tianshu/__init__.py` |
| `TianwangSystem` | `src/systems/tianwang/__init__.py` |
| `TianbingSystem` | `src/systems/tianbing/__init__.py` |
| `TianlaoSystem` | `src/systems/tianlao/__init__.py` |
| `TiandunSystem` | `src/systems/tiandun/__init__.py` |
| `TianmaoSystem` | `src/systems/tianmao/__init__.py` |
| `TianguiSystem` | `src/systems/tiangui/__init__.py` |
| `TianjieSystem` | `src/systems/tianjie/__init__.py` |
| `TiangongSystem` | `src/systems/tiangong/__init__.py` |
| `TianyanSystem` | `src/systems/tianyan/__init__.py` |
| `PopulationManager` | `src/systems/tianqun/population.py` |
| `EnvironmentSelfHealer` | `src/common/L4_0_engines/world/environment/self/healer.py` |

---

**最后更新**: 2026-07-28
**维护者**: TRAE Auto-Documentation
**联系**: 通过项目 Git 仓库 Issue 反馈
**许可**: CC BY-NC (与项目一致)
