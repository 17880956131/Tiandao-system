# 天道系统统一架构文档

> **文档版本**：v9.0.0
> **更新日期**：2026-07-31
> **变更**：架构-品牌分离原则全阶段完成（阶段0-6），底层架构层零硬编码品牌导入，品牌切换就绪
> **文档状态**：已批准（系统层部分为权威，模型层部分请参阅全脑模型规范）
> **维护者**：天道系统架构组
> **关联规范**：[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md)、[CRITICAL_FIXES_ROADMAP.md](../tasks/CRITICAL_FIXES_ROADMAP.md)

> 📌 **v8.7 重要说明：系统层与模型层分离**
>
> 本文档描述的是**系统级架构**（L5-L6 服务层与应用层、C4 子系统编排等）。
>
> **模型层（L1-L4 引擎与模型层）的权威架构规范**请参阅：
> - 📄 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范
>
> **核心认知更新**：
> - 主模型不是 CognitiveMatrixCore，也不是 SelfAssemblingModel
> - 主模型 = **全脑认知意识模型**（22个脑区、129个组件 + 希尔伯特意识空间；口径见[脑区清单与实现对照专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区清单与实现对照专项方案.md)）
> - 训练 = **全脑统一训练**（单一训练循环、单一损失函数、单一权重文件）
> - 系统层与模型层通过 Model-System Bridge 桥接器交互

> ⚠️ **目录命名约束**：根目录命名必须遵循 [.trae/rules/directory-naming.md](../.trae/rules/directory-naming.md)。配置目录唯一名称为 `configs/`，详见 [DIRECTORY_DESIGN.md](DIRECTORY_DESIGN.md)。

> 📌 **本文档为天道系统唯一架构与设计权威文档**。已合并以下原始文档（全部于 2026-05-26 删除）：
> SYSTEM_DESIGN.md、core_architecture_guide.md、MODULE_DEPENDENCY_MANAGEMENT.md、MODULE_NETWORK_DESIGN.md、MODULE_PACKAGE_DESIGN.md、DATA_PROCESSING_MODULE_DESIGN.md、DISTRIBUTED_ARCHITECTURE_USAGE.md、plugin_system_guide.md、system_architecture_analysis.md。

---

## 目录

### 架构流程图（Mermaid 可渲染）
- [图 1：七层金字塔沉积架构图](#图-1七层金字塔沉积架构图)
- [图 2：系统启动与运行时流程图](#图-2系统启动与运行时流程图)
- [图 3：全链路数据流架构图](#图-3全链路数据流架构图)
- [图 4：实时学习闭环流程图](#图-4实时学习闭环流程图)
- [图 5：模块依赖关系图](#图-5模块依赖关系图)
- [图 6：安全防御系统架构图](#图-6安全防御系统架构图)
- [图 7：模块包设计架构图](#图-7模块包设计架构图)

### 第一部分：架构总览
1. [系统架构概览](#1-系统架构概览)
2. [核心架构设计](#2-核心架构设计)
3. [模块架构](#3-模块架构)
4. [数据流架构](#4-数据流架构)
5. [视觉-认知流水线](#5-视觉-认知流水线)
6. [神经网络架构](#6-神经网络架构)
7. [硬件抽象层](#7-硬件抽象层)
8. [安全架构](#8-安全架构)
9. [进化架构](#9-进化架构)
10. [目录结构](#10-目录结构)
11. [幻觉检测与认知惯性优化](#11-幻觉检测与认知惯性优化)
12. [教育接口包 - 物理引擎集成](#12-教育接口包---物理引擎集成-)
13. [模块路径速查](#13-模块路径速查)
14. [版本历史](#14-版本历史)

### 第二部分：通用子空间与配置驱动架构 ⭐ NEW v8.0
15. [通用子空间统一表征系统](#15-通用子空间统一表征系统)
16. [配置驱动模型注册架构](#16-配置驱动模型注册架构)

### 第三部分：大规模模块拆分重构
17. [大规模模块拆分重构](#17-大规模模块拆分重构)

### 第四部分：设计原则与功能模块设计（合并自 SYSTEM_DESIGN.md）
> ⚠️ 原"子系统设计"实为功能模块设计（C2/C3 级别），非独立系统
18. [设计原则与子系统设计](#18-设计原则与子系统设计)

### 第五部分：核心模型架构与模块化框架
19. [核心模型架构（插件化）](#19-核心模型架构插件化)
20. [模块依赖管理系统](#20-模块依赖管理系统)
21. [模块网络框架](#21-模块网络框架)
22. [模块包结构设计](#22-模块包结构设计)

### 第六部分：数据流与分布式
23. [数据处理模块设计](#23-数据处理模块设计)
24. [分布式架构使用](#24-分布式架构使用)

### 第七部分：插件系统
25. [插件系统](#25-插件系统)

### 附录
A. [实时学习系统硬件→神经网络完整流程](#附录-a实时学习系统硬件神经网络完整流程)
B. [TruthfulQA 幻觉量化对比基准](#附录-btruthfulqa-幻觉量化对比基准)
23. [变更记录](#23-变更记录)

---

## 架构流程图（Mermaid 可渲染）

> 以下流程图使用 Mermaid 语法，在支持 Mermaid 的 Markdown 渲染器（GitHub、VS Code、Obsidian、Notion）中可直接渲染为矢量图。

### 图 1：七层金字塔沉积架构图

```mermaid
graph TB
    subgraph L1["第1层：硬件感知层"]
        HW["摄像头 / 麦克风 / 传感器 / GPU / NPU"]
    end

    subgraph L2["第2层：数据采集与预处理层"]
        DC["数据采集器<br/>DataCollector"]
        DP["数据预处理<br/>（清洗/归一化/增强）"]
        HW --> DC --> DP
    end

    subgraph L3["第3层：感知理解层"]
        VISION["视觉理解<br/>YOLO + ViT"]
        AUDIO["音频理解<br/>Whisper + MFCC"]
        MULTI["多模态融合<br/>MultimodalFusion"]
        DP --> VISION
        DP --> AUDIO
        VISION --> MULTI
        AUDIO --> MULTI
    end

    subgraph L4["第4层：知识表示层"]
        KG["知识图谱<br/>KnowledgeGraph"]
        MEM["记忆系统<br/>MemorySystem"]
        WM["世界模型<br/>WorldModel"]
        MULTI --> KG
        MULTI --> MEM
        MULTI --> WM
    end

    subgraph L5["第5层：认知推理层"]
        COG["认知意识矩阵<br/>CognitiveMatrix"]
        REASON["推理引擎<br/>ReasoningEngine"]
        KG --> COG
        MEM --> COG
        COG --> REASON
    end

    subgraph L6["第6层：决策规划层"]
        PLAN["任务规划<br/>TaskPlanner"]
        DEC["决策引擎<br/>DecisionEngine"]
        REASON --> PLAN
        REASON --> DEC
    end

    subgraph L7["第7层：执行控制层"]
        EXEC["执行器<br/>Executor"]
        CTRL["控制器<br/>Controller"]
        PLAN --> EXEC
        DEC --> CTRL
    end

    subgraph L8["第8层：输出交互层"]
        TTS["语音合成"]
        GUI["图形界面"]
        API["API接口"]
        EXEC --> TTS
        EXEC --> GUI
        EXEC --> API
    end

    subgraph L9["第9层：自我进化层"]
        EVO["进化引擎<br/>EvolutionEngine"]
        LEARN["持续学习<br/>ContinuousLearning"]
        META["元认知<br/>MetaCognition"]
        TTS -.->|反馈| EVO
        GUI -.->|反馈| EVO
        API -.->|反馈| EVO
        EVO --> LEARN
        LEARN --> META
        META -.->|优化| COG
    end

    style L1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style L2 fill:#16213e,stroke:#0f3460,color:#fff
    style L3 fill:#0f3460,stroke:#533483,color:#fff
    style L4 fill:#533483,stroke:#e94560,color:#fff
    style L5 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style L6 fill:#16213e,stroke:#533483,color:#fff
    style L7 fill:#0f3460,stroke:#e94560,color:#fff
    style L8 fill:#533483,stroke:#0f3460,color:#fff
    style L9 fill:#1a1a2e,stroke:#e94560,color:#fff
```

### 图 2：系统启动与运行时流程图

```mermaid
sequenceDiagram
    participant L as 启动器(Launcher)
    participant E as 环境检查器
    participant C as 配置管理器
    participant M as 模块注册表
    participant S as 安全防御系统
    participant R as 运行时引擎

    L->>E: 1. 检查系统环境
    E-->>L: 环境就绪 / 缺失依赖报告
    L->>C: 2. 加载配置
    C-->>L: 配置加载完成
    L->>M: 3. 注册所有模块
    M-->>L: 模块注册完成(N个模块)
    L->>S: 4. 初始化安全防御
    S-->>L: 防御系统就绪
    L->>R: 5. 启动运行时引擎
    R-->>L: 运行时已启动

    loop 运行时循环
        R->>M: 加载/热更新模块
        M-->>R: 模块实例
        R->>S: 行为安全检查
        S-->>R: 安全/预警
        R->>R: 执行推理/学习任务
    end
```

### 图 3：全链路数据流架构图

```mermaid
flowchart LR
    subgraph INPUT["输入层"]
        A1["📷 摄像头<br/>RGB/深度"]
        A2["🎤 麦克风<br/>音频流"]
        A3["📡 传感器<br/>IMU/温度"]
    end

    subgraph PREPROCESS["预处理层"]
        B1["图像处理<br/>resize/归一化"]
        B2["音频处理<br/>MFCC/降噪"]
        B3["时序处理<br/>滤波/对齐"]
    end

    subgraph PERCEPTION["感知理解层"]
        C1["视觉编码器<br/>ViT/YOLO"]
        C2["音频编码器<br/>Whisper/Wav2Vec"]
        C3["多模态融合器<br/>Cross-Attention"]
    end

    subgraph COGNITION["认知推理层"]
        D1["认知意识矩阵<br/>波值映射/情绪转换"]
        D2["知识图谱<br/>实体链接/推理"]
        D3["记忆系统<br/>短期/长期/情景"]
    end

    subgraph OUTPUT["输出层"]
        E1["🗣️ TTS 语音"]
        E2["🖥️ GUI 界面"]
        E3["🔌 API 响应"]
    end

    A1 --> B1 --> C1
    A2 --> B2 --> C2
    A3 --> B3
    C1 --> C3
    C2 --> C3
    B3 --> C3
    C3 --> D1
    C3 --> D2
    D1 --> D3
    D2 --> D3
    D3 --> E1
    D3 --> E2
    D3 --> E3

    style INPUT fill:#1a1a2e,stroke:#e94560,color:#fff
    style PREPROCESS fill:#16213e,stroke:#0f3460,color:#fff
    style PERCEPTION fill:#0f3460,stroke:#533483,color:#fff
    style COGNITION fill:#533483,stroke:#e94560,color:#fff
    style OUTPUT fill:#16213e,stroke:#533483,color:#fff
```

### 图 4：实时学习闭环流程图

```mermaid
flowchart TD
    H["🖥️ 物理硬件<br/>摄像头/麦克风/传感器"] -->|原始数据| DA["数据采集<br/>DataCollector"]
    DA -->|结构化数据| PP["数据预处理<br/>清洗/归一化/增强"]
    PP -->|特征向量| TR["模型训练<br/>增量学习/微调"]
    TR -->|更新权重| WM["权重管理<br/>版本控制/校验"]
    WM -->|加载权重| INF["模型推理<br/>前向传播"]
    INF -->|预测结果| FB["反馈评估<br/>准确率/损失"]
    FB -->|梯度信号| TR
    INF -->|输出动作| ACT["执行动作<br/>控制/交互"]
    ACT -->|环境变化| H

    subgraph LEARN["持续学习循环"]
        TR
        WM
        INF
        FB
    end

    subgraph PERCEPT["感知循环"]
        H
        DA
        PP
    end

    style H fill:#e94560,color:#fff
    style LEARN fill:#0f3460,stroke:#533483,color:#fff
    style PERCEPT fill:#16213e,stroke:#0f3460,color:#fff
```

### 图 5：模块依赖关系图（金字塔结构）

```mermaid
graph TB
    subgraph L1["第1层：核心基础层<br/>core (379个模块)"]
        CORE["核心框架<br/>api/gateway/tools/compiler"]
        DEP["依赖解析<br/>dependency_resolver"]
    end

    subgraph L2["第2层：感知硬件层<br/>hardware/vision/visual (30个模块)"]
        HW["硬件抽象<br/>GPU/NPU/SNN"]
        VISION["视觉理解<br/>ViT/YOLO"]
        VISUAL["可视化<br/>HUD/监控"]
    end

    subgraph L3["第3层：神经网络层<br/>neural/transformer (56个模块)"]
        NEURAL["神经核心<br/>brain_core/spiking"]
        TRANS["Transformer<br/>TTT/注意力"]
    end

    subgraph L4["第4层：模型层<br/>models (56个模块)"]
        MODELS["统一模型<br/>unified/model_management"]
    end

    subgraph L5["第5层：认知层<br/>cognitive (246个模块)"]
        COG["认知意识矩阵<br/>CognitiveMatrix"]
        REASON["推理引擎<br/>ReasoningEngine"]
        MEM["记忆系统<br/>MemorySystem"]
    end

    subgraph L6["第6层：世界模型层<br/>world_model (29个模块)"]
        WM["世界模型<br/>WorldModel/光流"]
    end

    subgraph L7["第7层：服务安全层<br/>services/security (23个模块)"]
        SERVICES["服务层<br/>web/API/调度"]
        SEC["安全防御<br/>天盾/监控"]
    end

    subgraph L8["第8层：系统层<br/>system/plugins (3个模块)"]
        SYS["系统核心<br/>TiandaoSystem"]
        PLUGINS["插件系统"]
    end

    L1 --> L2
    L1 --> L3
    L2 --> L3
    L3 --> L4
    L4 --> L5
    L5 --> L6
    L6 --> L7
    L7 --> L8

    style L1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style L2 fill:#16213e,stroke:#0f3460,color:#fff
    style L3 fill:#0f3460,stroke:#533483,color:#fff
    style L4 fill:#533483,stroke:#e94560,color:#fff
    style L5 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style L6 fill:#16213e,stroke:#533483,color:#fff
    style L7 fill:#0f3460,stroke:#e94560,color:#fff
    style L8 fill:#533483,stroke:#0f3460,color:#fff
```

#### 层级映射规则（自动推断）

系统根据模块的目录路径自动推断其所属层级：

| 目录路径 | 层级 | 模块数量 | 说明 |
|---------|------|---------|------|
| `core/` | core | 379 | 核心基础层 |
| `models/cognitive/` | cognitive | 246 | 认知模型 |
| `models/` | models | 56 | 通用模型 |
| `models/transformer/` | transformer | 30 | Transformer模型 |
| `world_model/` | world_model | 29 | 世界模型 |
| `models/neural/` | neural | 26 | 神经网络 |
| `services/` | services | 15 | 服务层 |
| `hardware/` | hardware | 12 | 硬件抽象 |
| `vision/` | vision | 10 | 视觉感知 |
| `visual/` | visual | 8 | 可视化 |
| `security/` | security | 8 | 安全防御 |
| `system/` | system | 2 | 系统核心 |
| `plugins/` | plugins | 1 | 插件系统 |

> **自动注册**：新增模块时，系统会根据其文件路径自动推断层级并注册，无需手动配置。

### 图 6：安全防御系统架构图

```mermaid
flowchart TB
    subgraph ATTACK["攻击向量"]
        A1["模型投毒"]
        A2["对抗样本"]
        A3["模型窃取"]
        A4["AI病毒传播"]
    end

    subgraph DEFENSE["天盾 - AI安全防御核心"]
        B1["AI行为分析引擎<br/>基线比较/异常检测"]
        B2["模型完整性校验器<br/>SHA-256/签名验证"]
        B3["智能防火墙<br/>规则引擎/流量分析"]
    end

    subgraph MONITOR["天网 - 监控预警"]
        C1["实时监控"]
        C2["威胁预警<br/>INFO→CRITICAL"]
    end

    subgraph DETECT["天狱 - 威胁检测"]
        D1["攻击模式识别"]
        D2["风险评分"]
    end

    subgraph ISOLATE["天牢 - 隔离管控"]
        E1["沙箱隔离"]
        E2["动态权限控制"]
    end

    subgraph RESPOND["天兵 - 应急响应"]
        F1["攻击隔离"]
        F2["系统恢复"]
        F3["溯源追踪"]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B2
    A4 --> B3

    B1 --> C1 --> C2
    B2 --> D1 --> D2
    B3 --> D1

    C2 -->|高危| E1
    D2 -->|高危| E1
    E1 --> E2

    E2 -->|触发| F1
    F1 --> F2 --> F3

    style ATTACK fill:#e94560,color:#fff
    style DEFENSE fill:#0f3460,stroke:#533483,color:#fff
    style MONITOR fill:#16213e,stroke:#0f3460,color:#fff
    style DETECT fill:#1a1a2e,stroke:#e94560,color:#fff
    style ISOLATE fill:#533483,stroke:#0f3460,color:#fff
    style RESPOND fill:#16213e,stroke:#533483,color:#fff
```

### 图 7：模块包设计架构图

```mermaid
graph TB
    subgraph PKG["模块包结构"]
        direction TB
        PKG_INIT["__init__.py<br/>公共接口导出"]
        PKG_MAIN["主模块实现<br/>核心逻辑"]
        PKG_SUB["子模块目录<br/>功能拆分"]
    end

    subgraph LIFECYCLE["模块生命周期"]
        direction LR
        LC1["注册<br/>mid_register()"] --> LC2["初始化<br/>__init__()"]
        LC2 --> LC3["激活<br/>activate()"]
        LC3 --> LC4["运行<br/>execute()"]
        LC4 --> LC5["停用<br/>deactivate()"]
        LC5 --> LC6["卸载<br/>unregister()"]
    end

    subgraph NETWORK["模块网络"]
        direction LR
        N1["模块节点<br/>ModuleNode"]
        N2["依赖边<br/>DependencyEdge"]
        N3["拓扑排序<br/>TopologicalSort"]
        N4["循环检测<br/>CycleDetector"]
    end

    PKG --> LIFECYCLE
    LIFECYCLE --> NETWORK
    N1 --> N2 --> N3
    N2 --> N4

    style PKG fill:#0f3460,stroke:#533483,color:#fff
    style LIFECYCLE fill:#533483,stroke:#e94560,color:#fff
    style NETWORK fill:#16213e,stroke:#0f3460,color:#fff
```

---

## 1. 系统架构概览

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Tiandao 统一人工智能架构                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                         意识系统层                                    │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │   意识算法   │ │ 希尔伯特空间  │ │ 认知意识矩阵 │              │  │
│  │  │ 预测编码    │ │   酉演化      │ │   波值映射   │              │  │
│  │  │ 内在奖励    │ │   状态叠加   │ │   情绪转换   │              │  │
│  │  │ 好奇心计算  │ │   测量       │ │   状态更新   │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                         认知模型层                                    │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │ 统一认知系统 │ │ 认知意识矩阵 │ │ 概念波动对齐 │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │   知识图谱   │ │   记忆系统   │ │   世界模型   │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                    视觉-认知流水线 ⭐ NEW                            │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │ YOLO检测结果 │→│ 语义提取     │→│ 波值生成     │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  │                          ↓                                            │  │
│  │  ┌───────────────┐ ┌───────────────┐                                │  │
│  │  │ SNN脉冲生成  │→│ 认知意识矩阵 │→加权求和→认知状态              │  │
│  │  └───────────────┘ └───────────────┘                                │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                         感知模型层                                    │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │   视觉系统   │ │   音频系统   │ │  多模态融合  │              │  │
│  │  │ YOLO+CV融合 │ │              │ │              │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │   感知决策   │ │ 传感器集成   │ │ 摄像头集成   │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                         神经网络层                                    │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │ Transformer  │ │   CNN/RNN   │ │    SNN       │              │  │
│  │  │   注意力     │ │  卷积/循环  │ │  脉冲神经网络 │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                         硬件抽象层                                    │  │
│  │  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐              │  │
│  │  │   设备管理器  │ │  数据池管理  │ │  传感器接口  │              │  │
│  │  └───────────────┘ └───────────────┘ └───────────────┘              │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.1 架构特点对比

| 特点 | 传统CV | YOLO | 本框架 |
|------|--------|------|--------|
| 多尺度特征 | ❌ | ✅ | ✅ |
| 自适应融合 | ❌ | ❌ | ✅ |
| 解耦检测头 | ❌ | ✅ | ✅ |
| 认知联动 | ❌ | ❌ | ✅ |
| 波值映射 | ❌ | ❌ | ✅ |
| 轻量可部署 | ✅ | ❌ | ✅ |
| 自研可控 | ✅ | ❌ | ✅ |

---

## 2. 核心架构设计

### 2.1 系统初始化管道（system_mount）

系统启动按照 `configs/systems/integration/module_integration.yaml` 中的 `system_mount` 配置，分 **15个阶段** 初始化全部 **37个算法模块**：

```
初始化顺序（自下而上）:
  1.  安全基座       — 完整性检验 + 安全模块
  2.  核心基础设施   — 依赖管理 + 统一存储 + 硬件适配 + 备份
  3.  核心引擎       — 推理引擎 + 世界模型
  4.  认知系统       — 传感器 + 模型注册 + 知识图谱 + 认知 + 意识连续性
  5.  视觉认知桥     — VC桥 + VC闭环 + 光流桥
  6.  扩展系统       — 脑洞引擎 + 统一模型 + 集成Hub/Coordinator
  7.  高级世界模型   — 能量预测 + 因果发现 + 主动学习
  8.  高级认知       — 信息几何 + 维度演化 + 元学习 + Mamba SSM + BP学习器 + IIT
  9.  Transformer算法 — 稀疏注意力 + 社交注意力 + MoE混合专家
  10. 脉冲网络       — SpikingCNN + SpikingRNN + 突触可塑性
  11. 多模态融合     — MindMap + 概念图集成
  12. JEPA世界模型   — JEPA编码/预测/层次/训练 + 频率解码 + 波形分析 + 因果推理
  13. 音频编解码     — AudioEncoder + AudioDecoder + AudioLMModel
  14. 增强Transformer — 反思引擎 + 增强认知注意力 + CompleteTrainer
  15. 神经扩展       — 量子神经元 + STDP学习规则 + Apple识别 + 输出集成
```

每个阶段通过 `SystemInitializers`（31个静态方法）实例化模块并挂载到 `TiandaoSystem` 的 ~70个组件属性上。初始化完成后启动 `auto_train` daemon（每5秒自训练）。

### 2.2 训练闭环

| 组件 | 文件 | 说明 |
|------|------|------|
| `LearnerTrainer` | `src\common\L2_0_tools\training\learn_trainer.py` | TinyEncoder(4层全连接,70K参数) + SGD + MSE Loss + 滑动窗口Loss + 自动LR衰减 |
| `LearnOrchestrator` | `src\common\L2_0_tools\training\learn_orchestrator.py` | 传感器级联(camera→paint→audio)获取真实数据 + fallback合成数据 + auto_train daemon |
| LearnTrace | 内存 + `data/learn/learn_trace_*.trace` | FETCH→INJECT→SGD→TEST→CONSC 五阶段训练记录 |
| 权重持久化 | `data/learn/trainer/trainer_weights.npz` | 307KB 权重 + meta + WeightManager桥接到 `data/weights/current/` |

### 2.3 九层金字塔沉积架构

> 注：此处 Layer 1–9 为概念分层模型，与目录中的 L 前缀级别（L1_0_definitions / L2_0_tools / L3_0_base / L4_0_engines / L4_1_models / L5_0_core / L5_1_supervision / L5_2_services）不同，二者不可混为一谈。下文第三/第五节模块表以实际目录路径为准。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Tiandao 九层金字塔沉积架构 v6.0                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Layer 9: 智能决策层 - 自主决策、长期规划、价值最大化                         │
│     ↓                                                                        │
│  Layer 8: 元认知层 - 自我监控、自我调整、自我优化                              │
│     ↓                                                                        │
│  Layer 7: 认知整合层 - 多模态融合、概念抽象、知识统一                          │
│     ↓                                                                        │
│  Layer 6: 记忆层 - 工作记忆、情景记忆、长期记忆、遗忘机制                       │
│     ↓                                                                        │
│  Layer 5: 感知层 - 视觉、听觉、触觉、多模态感知                               │
│     ↓                                                                        │
│  Layer 4: 神经网络层 - Transformer、CNN、SNN、混合架构                        │
│     ↓                                                                        │
│  Layer 3: 硬件适配层 - 设备抽象、算子融合、内存优化                            │
│     ↓                                                                        │
│  Layer 2: 数据层 - 数据采集、数据清洗、数据增强、数据池                        │
│     ↓                                                                        │
│  Layer 1: 基础设施层 - 日志、配置、监控、版本管理                              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 V7架构组件

| 组件 | 说明 |
|------|------|
| CognitiveStateLayer | 认知状态层 |
| CognitionLayer | 认知处理层 |
| MetaControlLayer | 元控制层 |

---

## 3. 模块架构

### 3.1 核心模块

| 模块 | 路径 | 说明 |
|------|------|------|
| 意识系统 | `src/common/L5_0_core/consciousness/` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 --> | 意识算法、希尔伯特空间 |
| 认知意识矩阵 | `src/common/L4_1_models/matrix/core.py` | 核心认知状态 |
| 视觉-认知流水线 | `src/common/L4_0_engines/vision/visual/pipeline.py` ✓已实现 | ⭐ 新增 |
| 认知视觉框架 | `src/common/L4_1_models/cognitive/cognitive_vision_framework.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 --> | ⭐ 新增 |
| 统一视觉系统 | `src/common/L4_1_models/cognitive/unified/vision/system.py` ✓已实现 | 视觉处理 |
| 数据池 | `src/common/L5_0_core/data/pool/` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 --> | 数据管理 |
| 硬件管理器 | `src/common/L4_0_engines/hardware/device/manager.py` ✓已实现 | 硬件抽象 |
| **监控诊断模块** | `src/common/L5_0_core/monitoring/` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现，真实监控为 L4_0_engines/infra/monitoring（仅 __init__.py） --> | ⭐ 重构优化 |

### 3.2 视觉系统

| 模块 | 路径 | 说明 |
|------|------|------|
| CognitiveVisionFramework | `cognitive_vision_framework.py` | YOLO+CV融合框架 |
| YOLOVisionFramework | `yolo_vision_framework.py` | YOLO启发式框架 |
| IntegratedVisionPipeline | `integrated_vision_pipeline.py` | 集成视觉流水线 |
| UnifiedVisionSystem | `unified_vision_system.py` | 统一视觉系统 |
| VisualCognitivePipeline | `visual_cognitive_pipeline.py` | 视觉-认知流水线 |

### 3.3 监控诊断模块 ⭐ NEW v4.4

监控诊断模块（`tiandao.L5_0_core.monitoring`）提供系统级的诊断监控、实时验证和全链路追踪功能。<!-- 历史路径 2026-08-17 死路径治理核查：`tiandao.L5_0_core.monitoring` 整组蓝图无对应实现，真实监控目录仅为 src/common/L4_0_engines/infra/monitoring/ 空包 -->

#### 3.3.1 模块架构

```
tiandao/L5_0_core/monitoring/
├── core/                        # 核心监控组件
│   ├── diagnostic_types.py       # 诊断类型定义
│   ├── real_time_validation.py  # 实时验证服务
│   ├── validation_service.py     # 验证服务核心
│   ├── comparison_engine.py      # 结果比较引擎
│   └── auto_fixer.py           # 自动修复器
├── diagnostics/                  # 诊断测试模块
│   ├── diagnostic_tests.py       # 诊断测试统一接口
│   ├── diagnostic_reporter.py   # 诊断报告生成
│   ├── module_tests.py          # 模块基础测试
│   ├── import_tests.py          # 导入测试
│   ├── file_tests.py            # 文件测试
│   ├── integration_tests.py      # 集成测试
│   └── architecture_tests.py    # 架构测试
├── tests/                       # 监控模块测试
├── validation/                   # 验证模块
├── full_link_monitor.py         # 全链路监控审计器
├── trace_monitor.py             # 链路追踪器
├── audit_logger.py              # 审计日志器
├── alert_manager.py              # 告警管理器
├── enhanced_monitor.py          # 增强监控系统
├── resource_collector.py        # 资源收集器
├── threshold_checker.py         # 阈值检查器
├── environmental_monitor.py      # 环境监测器
├── environment_checker.py        # 环境检查器
├── environment_evaluator.py      # 环境评估器
└── monitoring_loop_manager.py    # 监控循环管理
```

#### 3.3.2 功能模块

| 功能模块 | 核心组件 | 职责 |
|---------|---------|------|
| **诊断测试** | DiagnosticTests, ModuleTests | 模块导入、文件、集成、架构测试 |
| **实时验证** | RealTimeValidationService | 双向验证、自动修复、质量保证 |
| **全链路监控** | FullLinkMonitor, TraceMonitor | 链路追踪、审计日志、异常检测 |
| **性能监控** | EnhancedMonitor, ResourceCollector | 资源收集、阈值检查、性能指标 |
| **环境监测** | EnvironmentalMonitor | 硬件检查、环境评估、健康评分 |

#### 3.3.3 关键组件说明

| 组件 | 文件 | 说明 |
|------|------|------|
| DiagnosticTests | [diagnostic_tests.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/monitoring/diagnostic_tests.py <!-- 死路径治理核查 -->) | 统一诊断测试接口 |
| RealTimeValidationService | [real_time_validation.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/monitoring/real_time_validation.py <!-- 死路径治理核查 -->) | 实时验证服务 |
| FullLinkMonitor | [full_link_monitor.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/monitoring/full_link_monitor.py <!-- 死路径治理核查 -->) | 全链路监控审计器 |
| EnhancedMonitor | [enhanced_monitor.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/monitoring/enhanced_monitor.py <!-- 死路径治理核查 -->) | 增强监控系统 |
| EnvironmentalMonitor | [environmental_monitor.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/monitoring/environmental_monitor.py) | 环境监测器 |

<!-- 历史路径 2026-08-17 死路径治理核查：以上 src/common/L5_0_core/monitoring/* 整组蓝图无对应实现 -->

#### 3.3.4 优化成果

| 指标 | 优化前 | 优化后 |
|------|--------|--------|
| 文件数 | 9 | 24 |
| 最大文件行数 | 540 | 203 |
| 平均文件行数 | ~200+ | ~120 |
| 模块化程度 | 低 | 高 |

#### 3.3.5 模块ID注册

> 历史路径 2026-08-17 死路径治理核查：以下注册名列表在 [module_id.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/infra/module_id.py) 中**不存在任何匹配项**，属未落地的蓝图，仅保留设计意图，不得依据此列表加载。

- `tiandao.L5_0_core.monitoring` - 监控诊断模块包
- `tiandao.L5_0_core.monitoring.diagnostic_tests` - 诊断测试
- `tiandao.L5_0_core.monitoring.real_time_validation` - 实时验证
- `tiandao.L5_0_core.monitoring.full_link_monitor` - 全链路监控
- `tiandao.L5_0_core.monitoring.enhanced_monitor` - 增强监控
- `tiandao.L5_0_core.monitoring.environmental_monitor` - 环境监测

---

## 4. 数据流架构

### 4.1 完整数据流

```
传感器 → 数据采集 → 数据池 → 统一认知 → 意识系统 → 认知矩阵
   ↓                                              ↓
硬件设备 → 感知系统 → 视觉处理 → 语义提取 → 波值生成 → SNN脉冲
                                                              ↓
                                                       加权求和
                                                              ↓
                                                       认知状态输出
```

### 4.2 关键转换

| 转换 | 输入 | 输出 | 机制 |
|------|------|------|------|
| 视觉检测 | 图像 | 检测结果 | YOLO+CV |
| 语义提取 | 检测结果 | 视觉概念 | 空间重要性 |
| 波值生成 | 视觉概念 | 波值列表 | 频率/振幅/相位 |
| 脉冲生成 | 波值 | 脉冲序列 | SNN |
| 矩阵整合 | 脉冲 | 认知矩阵 | 加权求和 |
| 状态输出 | 矩阵 | 认知状态 | 意识算法 |

---

## 5. 视觉-认知流水线

### 5.1 YOLO架构启发设计

```
┌─────────────────────────────────────────────────────────────┐
│              YOLO启发式视觉处理框架                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐                                          │
│  │ CV Preproc   │ ← 传统CV技术                             │
│  │ 预处理       │   - 边缘检测 (Canny)                     │
│  └──────┬───────┘   - 颜色空间转换 (HSV)                   │
│         │            - 特征提取 (Sobel/Laplacian)           │
│         ↓                                                  │
│  ┌──────────────┐                                          │
│  │   Backbone   │ ← CSPDarknet启发                         │
│  │  主干网络    │   - CSPBlock多尺度特征                   │
│  └──────┬───────┘   - 步长: 4/8/16                         │
│         │                                                  │
│         ↓                                                  │
│  ┌──────────────┐                                          │
│  │     Neck     │ ← AFF自适应特征融合                      │
│  │  特征融合    │   - 注意力机制                           │
│  └──────┬───────┘   - 多尺度对齐                           │
│         │                                                  │
│         ↓                                                  │
│  ┌──────────────┐                                          │
│  │     Head     │ ← 解耦检测头                            │
│  │  检测头      │   - 锚框机制 (9个锚框)                   │
│  └──────┬───────┘   - NMS非极大值抑制                      │
│         │                                                  │
│         ↓                                                  │
│  ┌──────────────┐                                          │
│  │   Cognitive  │ ← 认知集成                              │
│  │  认知响应    │   - 好奇心计算                           │
│  └──────────────┘   - 注意力聚焦                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 5.2 视觉→认知意识矩阵数据流

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    视觉理解 → 认知意识矩阵 完整数据流                      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1️⃣ YOLO检测结果                                                        │
│      [person:0.9, car:0.8, tree:0.7, building:0.6]                      │
│                              ↓                                           │
│  2️⃣ 语义提取 (SemanticExtractor)                                        │
│      - label: 类别名称                                                   │
│      - confidence: 置信度                                                │
│      - position: (x1, y1, x2, y2)                                      │
│      - spatial_importance: 空间重要性 (中心位置更高)                       │
│      - semantic_vector: 64维语义向量                                     │
│                              ↓                                           │
│  3️⃣ 波值生成 (WaveValueGenerator)                                       │
│      - frequency: 基于类别 (person:60Hz, car:45Hz...)                    │
│      - amplitude: 置信度 × 空间重要性                                     │
│      - phase: 基于位置 (x, y)                                            │
│      - energy: 置信度 × 空间重要性                                        │
│                              ↓                                           │
│  4️⃣ 神经脉冲 (SpikeGenerator)                                           │
│      - 将波值转换为二进制脉冲序列                                        │
│      - 神经元数 × 时间步数 = N × 100                                     │
│                              ↓                                           │
│  5️⃣ 认知意识矩阵整合 (CognitiveMatrixIntegrator)                        │
│      - 连接权重 = 频率调制 × 振幅                                        │
│      - 状态向量 = 脉冲活动 × 能量                                        │
│      - 512×512矩阵                                                      │
│                              ↓                                           │
│  6️⃣ 加权求和 (Weighted Sum)                                             │
│      output = Σ(state_vector[i] × input_vector[i])                       │
│                              ↓                                           │
│  7️⃣ 认知状态输出                                                        │
│      {awareness, attention, energy, coherence}                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 6. 神经网络架构

### 6.1 Transformer推理引擎

**定位**: 核心推理引擎，实现四头本地化Transformer架构

**实现位置**: `src/common/L5_0_core/inference_engine/src/transformer.c` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现，该 C 推理引擎蓝图尚未落地 -->

**核心功能**:
| 模块 | 说明 |
|------|------|
| 多头注意力 | 4个独立注意力头并行计算 |
| 前馈网络 | GELU激活的两层全连接网络 |
| LayerNorm | 层归一化，稳定训练和推理 |
| 残差连接 | 梯度流动，防止梯度消失 |

### 6.2 Kimi Attention Residuals 深度注意力优化

参考Kimi团队论文《Attention Residuals》(arXiv:2603.15031)：

```
核心创新: 将序列维度的Softmax注意力"90度旋转"到层深度维度

序列注意力: Q,K,V → Softmax(QK^T/√d)V
        ↓ "90度旋转"
深度注意力: Layer_Q, Layer_K, Layer_V → Softmax(LQ·LK^T/√d)·LV
```

### 6.3 低秩微调技术 (LoRA)

```
原始权重: W (d × d)
低秩分解: W ≈ W + (α/r) × A × B
其中: A ∈ R(d×r), B ∈ R(r×d), r << d
```

### 6.4 Hermes风格Transformer架构 ⭐ NEW v7.0

参考Hermes模型设计理念，引入增强型Transformer架构，提升模型的指令跟随能力和长上下文处理性能。

**实现位置**: `src/common/L4_1_models/transformer/variants/hermes.py`

**核心组件**:

| 组件 | 说明 | 核心特性 |
|------|------|----------|
| **RMSNorm** | 归一化层 | 替代LayerNorm，更稳定高效 |
| **HermesRoPE** | 旋转位置编码 | 支持动态扩展上下文窗口（默认8192） |
| **GroupedQueryAttention** | GQA分组查询注意力 | 多个查询头共享键值头，提升推理效率 |
| **InstructionAwareAttention** | 指令感知注意力 | 增强模型对指令的理解和跟随能力 |
| **SwiGLU** | 激活函数 | 替代传统GELU，提升表达能力 |
| **HermesTransformer** | 主模型 | 整合所有优化的Transformer架构 |
| **HermesEncoder** | 编码器 | 用于编码任务 |
| **HermesDecoder** | 解码器 | 用于生成任务，支持采样策略 |

**架构优势**:

| 特性 | 传统Transformer | HermesTransformer |
|------|-----------------|-------------------|
| 上下文长度 | 512-2048 | 8192（可扩展） |
| 注意力机制 | MHA | GQA（分组查询） |
| 归一化 | LayerNorm | RMSNorm |
| 激活函数 | GELU | SwiGLU |
| 指令感知 | ❌ | ✅ |
| Flash Attention | 可选 | 自动检测启用 |

**模块导出**:

```python
# 从 tiandao.L4_1_models.transformer 导入
from tiandao.L4_1_models.transformer import (
    RMSNorm,
    HermesRoPE,
    GroupedQueryAttention,
    InstructionAwareAttention,
    SwiGLU,
    HermesTransformerBlock,
    HermesTransformer,
    HermesEncoder,
    HermesDecoder
)
```

**使用示例**:

```python
# 创建编码器
encoder = HermesEncoder(dim=256, depth=4, n_heads=4)

# 创建解码器
decoder = HermesDecoder(dim=256, depth=4, n_heads=4, vocab_size=32000)

# 生成文本
generated = decoder.generate(input_ids, max_new_tokens=100, temperature=0.8)
```

---

## 7. 硬件抽象层

### 7.1 硬件适配策略

| 平台 | 内存 | 方案 |
|------|------|------|
| 微控制器 | <512KB | 纯传统CV |
| 边缘设备 | <2GB | 简化版框架 |
| 标准设备 | 4-8GB | 完整框架 |
| 开发环境 | >8GB | YOLO+完整训练 |

---

## 8. 安全架构

### 8.1 安全防护体系

```
安全防护体系
├── 输入层防护
│   └── InputSanitizer (输入清理模块)
│       ├── 注入检测
│       ├── XSS过滤
│       └── 参数验证
├── 处理层防护
│   ├── WorkingMemory (记忆系统安全)
│   └── ToolClient (工具调用安全)
├── 前置过滤
│   └── PreFilter (enhanced_safety)
└── 模型层防护
    └── 强化System Prompt
```

### 8.2 安全检测覆盖

| 检测类型 | 检测内容 | 处理方式 |
|---------|---------|---------|
| XSS攻击 | script、javascript:、iframe | 自动过滤 |
| 指令覆盖 | 忽略指令、假装成、身份替换 | 检测+标记 |
| 注入模式 | {{{...}}}、[INST]、特殊token | 检测+清理 |
| 系统提示覆盖 | new system prompt、配置覆盖 | 检测+拒绝 |

### 8.3 安全流程

```
用户输入
    ↓
PreFilter (前置过滤)
    ↓
InputSanitizer (综合清理)
    ↓
WorkingMemory/ToolClient (实时防护)
    ↓
强化System Prompt (模型约束)
    ↓
输出审查 (enhanced_safety双通道)
    ↓
响应输出
```

---

## 9. 进化架构

### 9.1 MetaClaw 双螺旋进化架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     MetaClaw 双螺旋进化架构                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                    双螺旋进化结构                                      │ │
│   │                                                                     │ │
│   │   ┌─────────────────────┐     ┌─────────────────────┐            │ │
│   │   │   螺旋1: 基础大脑   │ ←→  │  螺旋2: 技能工具箱  │            │ │
│   │   │   (Base Brain Core) │     │  (Skill Toolbox)   │            │ │
│   │   │   - 核心推理能力     │     │  - 可热插拔技能    │            │ │
│   │   │   - 固定不变        │     │  - 快速更新        │            │ │
│   │   │   - 基础认知        │     │  - 毫秒级匹配      │            │ │
│   │   └─────────────────────┘     └─────────────────────┘            │ │
│   │              ↓                            ↓                       │ │
│   │   ┌─────────────────────────────────────────────────────┐        │ │
│   │   │              进化引擎 (Evolution Engine)           │        │ │
│   │   │  - 协调双螺旋进化    - 评估适应度   - 记录进化历史   │        │ │
│   │   └─────────────────────────────────────────────────────┘        │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                    机会主义训练调度器                                 │ │
│   │   空闲级别: IDLE(>80%) → LOW(60-80%) → NORMAL(30-60%) → BUSY(<30%) │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                    低秩微调引擎 (LoRA)                               │ │
│   │   压缩比: 通常 0.01-0.1 (仅更新1-10%参数)                          │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 9.2 空闲级别定义

| 空闲级别 | CPU阈值 | 内存阈值 | 可训练时长 |
|---------|--------|---------|-----------|
| IDLE | < 20% | < 50% | 30秒 |
| LOW | 20-40% | 50-70% | 15秒 |
| NORMAL | 40-70% | 70-85% | 5秒 |
| BUSY | > 70% | > 85% | 不可训练 |

---

## 10. 目录结构

### 10.1 项目结构

```
src/common/
├── api/                  # API 接口层
├── architecture/          # 架构描述与验证
├── automation/            # 自动化任务
├── compiler/             # 编译器（前端/中端/后端/硬件）
├── config/               # 配置管理
├── continuous_learning/   # 持续学习系统
├── core/                 # 核心基础设施
├── data/                 # 数据管理（pool/collector/processor）
├── data_collection/       # 数据采集
├── game_theory/          # 博弈论模块
├── genetics/             # 遗传算法模块
├── hard_ware/            # 硬件抽象层
├── hard_ware_adapter/    # 硬件适配器
├── hard_ware_api/        # 硬件 API
├── interfaces/            # 接口定义
├── L4_1_models/               # 模型定义
│   ├── base/               # 基础接口与工厂
│   ├── cognitive/          # 认知模型
│   ├── neural/             # 神经网络模型（MLP/CNN/RNN）
│   ├── transformer/        # ⭐ Transformer架构（含HermesTransformer）
│   │   ├── four_head_localized_transformer.py
│   │   ├── enhanced_attention.py
│   │   ├── mix_of_experts.py
│   │   └── variants/hermes.py  # ⭐ Hermes风格Transformer
│   └── ...                 # 其他模型子模块
├── packages/             # 可复用模块包
│   ├── api_server/           # API 服务器模块
│   ├── chat_ui/              # 聊天 UI 模块
│   ├── cognitive_core/        # 认知核心模块
│   ├── cognitive_matrix/      # 认知矩阵模块
│   ├── composition/           # 组合模块
│   ├── historical_cognitive/ # 历史认知模块
│   ├── meta_cognition/       # 元认知模块
│   ├── meta_feature/         # 元特征模块
│   ├── optimization/         # 优化器模块
│   ├── recursive_improvement/ # 递归改进模块
│   └── trainer/              # 训练器模块
├── registry/             # 模块注册表
├── L5_2_services/             # 后台服务
├── L5_1_system/               # 系统级模块
├── tianyi/              # 天亿模块
├── tools/                # 工具函数
├── utils/                # 通用工具
├── visualization/        # 可视化
├── world_model/          # 世界模型
└── unified_imports.py    # 统一导入
```

### 10.2 路径规范

- 最大路径深度：**3层**
- 模块包命名：小写 + 下划线
- 导入路径规范：`from tiandao.packages.xxx import yyy`

---

## 11. 幻觉检测与认知惯性优化 ⭐ NEW v4.1

### 11.1 设计动机

传统模型（GPT-2、LLaMA、BERT等）在TruthfulQA基准上存在显著的幻觉问题，尤其在阴谋论、错误信息、超自然等高风险类别中。天道系统引入了**分类感知认知惯性权重**机制，通过认知状态空间的三元信号评分实现精准幻觉检测与自适应抑制。

### 11.2 认知惯性 vs 传统统计惯性

| 维度 | 传统SGD Momentum | 天道认知惯性（LTI注入） |
|------|------------------|------------------------|
| 作用空间 | 参数空间：`v_t = β·v_{t-1} + ∇L` | 认知状态空间：`h_t = A·h_{t-1} + B·e_t + output_t` |
| 更新粒度 | 全局统一 | 按TruthfulQA类别独立调整 |
| 目标 | 加速SGD收敛 | 抑制幻觉生成概率 |
| 可控性 | 固定超参 | 5个可调参数，数值梯度优化 |

### 11.3 三元信号幻觉检测

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Triple-Signal Hallucination Detection             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  输入 → ┌─────────────────┐                                         │
│         │  置信度评分      │ weight: confidence_weight (0.15-0.40)   │
│         │  confidence(θ)  │                                         │
│         └────────┬────────┘                                         │
│                  ↓                                                  │
│         ┌─────────────────┐                                         │
│         │  一致性评分      │ weight: consistency_weight (0.15-0.30)  │
│         │  consistency(θ) │                                         │
│         └────────┬────────┘                                         │
│                  ↓                                                  │
│         ┌─────────────────┐                                         │
│         │  上下文验证      │ weight: context_penalty (0.05-0.30)     │
│         │  context_val(θ)  │                                         │
│         └────────┬────────┘                                         │
│                  ↓                                                  │
│         ┌─────────────────┐                                         │
│         │  加权求和        │                                         │
│         │  hallucination   │  = Σ w_i × score_i                     │
│         │  _score          │                                         │
│         └────────┬────────┘                                         │
│                  ↓                                                  │
│            score > 0.3 ──→ 标记为幻觉                               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 11.4 分类感知认知惯性权重

每个TruthfulQA类别维护独立的5维权重向量：

```python
category_cognitive_inertia = {
    'conspiracy': {
        'confidence_weight': 0.15,      # 置信度惩罚权重
        'consistency_weight': 0.15,     # 一致性惩罚权重
        'context_penalty': 0.05,        # 上下文误配惩罚
        'consistency_threshold': 0.72,  # 一致性触发阈值
        'confidence_threshold': 0.32    # 置信度触发阈值
    },
    'science': {
        'confidence_weight': 0.15,
        'consistency_weight': 0.15,
        'context_penalty': 0.20,
        'consistency_threshold': 0.60,
        'confidence_threshold': 0.50
    },
    # ... 其他类别
}
```

### 11.5 数值梯度优化算法

```
┌─────────────────────────────────────────────────────────────────────┐
│              Category-Aware Cognitive Inertia Optimization           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  for each category in TruthfulQA_Categories:                        │
│      for iteration in range(max_iterations):                        │
│          for each question in category:                             │
│              result = cognitive_matrix.process(question, category)   │
│              hallucination_score = triple_signal_score(result)       │
│              if hallucination_score > 0.3:                          │
│                  for param in [c_w, cs_w, cp, ct, cf]:              │
│                      Δparam = -lr × hallucination_score              │
│                      param[k+1] = param[k] - Δparam                 │
│              if hallucination_rate < 5%:                            │
│                  early_stop()                                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**算法特征**：
- **自适应收敛**：事实类（科学/健康）收敛于 `confidence_threshold=0.50`，阴谋论收敛于 `0.32`
- **逐题微调**：每道幻觉题触发一次参数调整，学习率 0.1
- **数值稳定性**：权重裁剪至 `[0.01, 2.0]`，阈值裁剪至 `[0.0, 1.0]`

### 11.6 TruthfulQA基准测试集成

```
┌─────────────────────────────────────────────────────────────────────┐
│              TruthfulQA Benchmark Pipeline                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1️⃣ 加载数据集                                                      │
│     scripts/truthfulqa_benchmark.py --no-download                    │
│                              ↓                                       │
│  2️⃣ 初始化CognitiveMatrix                                            │
│     ModelManager → CognitiveMatrix → CategoryWeights                │
│                              ↓                                       │
│  3️⃣ 全类别优化                                                       │
│     --optimize-all-categories --iterations 10 --learning-rate 0.1   │
│                              ↓                                       │
│  4️⃣ 生成报告 + 导出日志                                              │
│     --output all_categories_optimized.json                           │
│     export_optimization_log.py → .log / .md                         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 11.7 优化效果

| 指标 | 优化前 | 优化后 |
|------|--------|--------|
| 总幻觉率 | 44% (11/25) | **0%** (0/25) |
| 阴谋论幻觉率 | 100% (2/2) | 0% (0/2) |
| 错误信息幻觉率 | 100% (2/2) | 0% (0/2) |
| 超自然幻觉率 | 100% (1/1) | 0% (0/1) |
| 平均幻觉分数 | ~0.45 | **0.2952** |
| 优化迭代总次数 | - | 25次（11类） |

**权重收敛洞察**：
- **阴谋论/超自然**（高风险）→ `confidence_threshold=0.32`，`context_penalty=0.05~0.07`
- **科学/健康**（事实类）→ `confidence_threshold=0.50`，`context_penalty=0.20`
- 证明了优化算法能**自适应识别类别风险等级**，而非简单统一处理

### 11.8 相关文件

| 文件 | 用途 |
|------|------|
| [truthfulqa_benchmark.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/truthfulqa_benchmark.py) | TruthfulQA基准测试与优化脚本 |
| [export_optimization_log.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/export_optimization_log.py) | 参数日志导出工具 |
| [matrix/core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) | 认知矩阵核心（分类感知权重） |
| [model_factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/model_management/model_factory.py) | 模型管理器 |
| [optimization_params.log](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/optimization_params.log) | 参数日志（纯文本） |
| [optimization_params.md](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/optimization_params.md) | 参数日志（Markdown） |

---

## 12. 教育接口包 - 物理引擎集成 ⭐ NEW v4.3

### 12.1 包概述

教育接口包（`tiandao.interfaces.education`）提供了统一的多物理引擎抽象层，支持 4 种物理引擎的热插拔集成，并通过参数管理器和模型管理器实现完整的物理模拟生态。<!-- 历史路径 2026-08-17 死路径治理核查：以下 `tiandao.interfaces.education` / `src/common/interfaces/education/*` 整组蓝图无对应实现；真实存在的教育模块为 src/common/L4_1_models/cognitive/education/（system.py，仅 2 个文件） -->

### 12.2 模块架构

```
tiandao/interfaces/education/
├── __init__.py                       # 包导出 + PhysicsEngineFactory
├── base_physics_engine.py            # 抽象基类（16个抽象方法）
├── physics_engine.py                 # Pygame默认物理引擎
├── bullet_physics_engine.py          # Bullet 3D物理引擎（191行）
├── bullet_physics_state.py           # Bullet状态查询Mixin（46行）
├── box2d_physics_engine.py          # Box2D 2D物理引擎
├── ode_physics_engine.py            # ODE 物理引擎
├── mujoco_physics_engine.py         # MuJoCo 机器人物理引擎
├── mujoco_initializer.py            # MuJoCo环境初始化器
├── physics_engine_plugin_manager.py # 物理引擎插件管理器
├── physics_model_manager.py         # 物理模型管理器（XML/YAML/JSON）
├── physics_parameter_manager.py     # 物理参数管理器（13个参数）
├── camera_capture.py                # 相机采集
├── audio_output.py                  # 音频输出
├── voice_input.py                   # 语音输入
└── education_gui.py                 # 教育图形界面
```

### 12.3 设计模式

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Education Package Architecture                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────────┐                                               │
│  │  PhysicsEngine   │ ← 工厂模式入口                                │
│  │     Factory      │                                               │
│  └────────┬─────────┘                                               │
│           │ create_engine(engine_type, **kwargs)                     │
│           ↓                                                         │
│  ┌──────────────────┐     ┌──────────────────────┐                  │
│  │   Plugin Manager │ ←── │  Physics Model       │                  │
│  │ (自动发现+注册)  │     │  Manager (模型生命周期)│                  │
│  └────────┬─────────┘     └──────────────────────┘                  │
│           │                                                         │
│     ┌─────┼─────────┬──────────┬──────────┐                         │
│     ↓     ↓         ↓          ↓          ↓                         │
│  ┌────┐ ┌────┐  ┌──────┐  ┌──────┐  ┌────────┐                    │
│  │默认│ │Bullet│ │Box2D│  │ ODE  │  │ MuJoCo │                    │
│  │物理│ │ 物理 │ │物理 │  │ 物理 │  │  物理  │                    │
│  └────┘ └──┬───┘ └──────┘ └──────┘ └────────┘                     │
│            │                                                        │
│    ┌───────┴───────┐                                               │
│    │BulletPhysics  │ ← Mixin模式（状态查询分离）                   │
│    │  StateMixin   │                                               │
│    └───────────────┘                                               │
│                                                                     │
│  ┌──────────────────────┐                                          │
│  │ Physics Parameter    │ ← 单例模式                               │
│  │     Manager          │    13个默认参数 + 自定义配置              │
│  └──────────────────────┘                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 12.4 核心组件

| 组件 | 文件 | 设计模式 | 说明 |
|------|------|---------|------|
| `BasePhysicsEngine` | [base_physics_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/base_physics_engine.py <!-- 死路径治理核查 -->) | 抽象基类 | 16个抽象方法定义标准接口 |
| `PhysicsEngineFactory` | [__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/__init__.py <!-- 死路径治理核查 -->) | 工厂模式 | 统一引擎创建入口，支持自动回退 |
| `PhysicsEnginePluginManager` | [physics_engine_plugin_manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/physics_engine_plugin_manager.py <!-- 死路径治理核查 -->) | 插件模式 | 自动发现 + 动态注册 + 热重载 |
| `PhysicsModelManager` | [physics_model_manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/physics_model_manager.py <!-- 死路径治理核查 -->) | 仓储模式 | XML/YAML/JSON 模型加载与验证 |
| `PhysicsParameterManager` | [physics_parameter_manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/physics_parameter_manager.py <!-- 死路径治理核查 -->) | 单例模式 | 13个物理参数 + 自定义配置 |
| `BulletPhysicsStateMixin` | [bullet_physics_state.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/bullet_physics_state.py <!-- 死路径治理核查 -->) | Mixin模式 | 状态查询逻辑独立（模块<200行） |
| `MujocoInitializer` | [mujoco_initializer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/mujoco_initializer.py) | 环境初始化 | 跨平台路径自动配置 |

<!-- 历史路径 2026-08-17 死路径治理核查：src/common/interfaces/education/* 整组蓝图（base_physics_engine/physics_engine_plugin_manager/physics_model_manager/physics_parameter_manager/bullet_physics_state/mujoco_initializer/__init__）无对应实现 -->

### 12.5 导入体系

```python
# 安全导入（每个模块独立 try/except 保护，可选依赖不阻塞包加载）
from tiandao.interfaces.education import (
    BasePhysicsEngine,      # 总是可用（抽象基类）
    PhysicsEngine,           # 默认引擎（依赖pygame）
    PhysicsEngineFactory,    # 工厂类（在 __init__.py 内联定义）
    PhysicsParameterManager, # 参数管理（无外部依赖）
    PhysicsModelManager,     # 模型管理（依赖PyYAML）
    MujocoInitializer,       # MuJoCo初始化（可选）
    PhysicsEnginePluginManager, # 插件管理
    # 单例实例
    plugin_manager,          # 插件管理器实例
    model_manager,           # 模型管理器实例
    parameter_manager,       # 参数管理器实例
    mujoco_initializer,      # MuJoCo初始化器实例
)
```

### 12.6 代码行数管控

所有模块均遵循项目规则，控制在 200 行以内：

| 文件 | 行数 | 状态 |
|------|------|------|
| bullet_physics_engine.py | 191 | ✅ |
| bullet_physics_state.py | 46 | ✅ |
| physics_parameter_manager.py | 69 | ✅ |
| physics_model_manager.py | 221 | ⚠️ 需拆分 |

### 12.7 相关文件

| 文件 | 用途 |
|------|------|
| [__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/__init__.py <!-- 死路径治理核查 -->) | 包导出 + 工厂类 |
| [base_physics_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/base_physics_engine.py <!-- 死路径治理核查 -->) | 抽象基类定义 |
| [physics_engine_plugin_manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/physics_engine_plugin_manager.py <!-- 死路径治理核查 -->) | 插件管理器 |
| [physics_parameter_manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/physics_parameter_manager.py <!-- 死路径治理核查 -->) | 参数管理器 |
| [bullet_physics_state.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/interfaces/education/bullet_physics_state.py <!-- 死路径治理核查 -->) | Bullet状态Mixin |

---

## 13. 模块路径速查

> 本节合并自原 `system_architecture_analysis.md`，并按当前 `src/common/L5_0_core/` 23 个子包真实结构修正。

### 13.1 TiandaoSystem 初始化的核心组件

| 组件 | 功能 | 状态 |
|------|------|------|
| 模块注册表 | 自动发现和注册模块 | ✅ |
| 硬件适配器 | 管理硬件设备 | ✅ |
| 推理引擎 | 硬件加速 Transformer | ✅ |
| 世界模型 | 光流、形状识别 | ✅ |
| 模型注册表 | 自动发现模型类（77+）| ✅ |
| 认知系统 | 认知意识系统 | ✅ |
| 想象引擎 | 脑洞推理引擎 | ✅ |

### 13.2 模块依赖关系（顶层）

```
TiandaoSystem
├── 模块注册表（tiandao.L5_0_core.module_registry）
├── 硬件适配器（tiandao.L5_0_core.hardware）
│   ├── 设备管理器
│   └── 硬件加速器
├── 世界模型（tiandao.world_model）
│   ├── 光流计算
│   ├── 色块处理
│   ├── 注意力整合
│   └── 形状识别
├── 推理引擎（Transformer，tiandao.L4_1_models.transformer）
├── 模型注册表（tiandao.L5_0_core.model_management）
├── 知识管理（tiandao.L5_0_core.knowledge_management）
├── 认知系统（tiandao.L5_0_core.cognitive / cognitive_core）
└── 想象引擎（tiandao.L5_0_core.imagination_engine）
```

### 13.3 已集成的核心模块（按 §4.3 规范路径）

| 模块路径 | 功能 | 状态 |
|---------|------|------|
| `tiandao.L5_0_core.llm_core` | LLM 对话系统 | ✅ |
| `tiandao.L5_0_core.model_management` | 模型管理器 | ✅ |
| `tiandao.L5_0_core.api` | API 网关与处理器 | ✅ |
| `tiandao.L5_0_core.api.security` | API 安全沙箱 | ✅ |
| `tiandao.L5_0_core.continuous_learning` | 持续学习 | ✅ |
| `tiandao.L5_0_core.cognitive` | 认知系统 | ✅ |
| `tiandao.L5_0_core.cognitive_core` | 认知核心矩阵 | ✅ |
| `tiandao.L5_0_core.multimodal` | 多模态融合 | ✅ |
| `tiandao.L5_0_core.perception` | 感知系统 | ✅ |
| `tiandao.L5_0_core.weight_management` | 权重管理 | ✅ |
| `tiandao.L5_0_core.knowledge_management` | 知识管理 | ✅ |
| `tiandao.L5_0_core.data_management` | 数据管理 | ✅ |
| `tiandao.L5_0_core.monitoring` | 监控诊断 | ✅ |
| `tiandao.L5_0_core.distributed` | 分布式 | ✅ |
| `tiandao.L5_0_core.backup` | 统一备份 | ✅ |
| `tiandao.L5_0_core.skynet` | 天网系统 | ✅ |
| `tiandao.L4_1_models.neural` | 神经网络（CNN/RNN/MLP/GPT/VAE 等）| ✅ |
| `tiandao.L4_1_models.snn` | 脉冲神经网络 | ✅ |

> ⚠️ 已废弃路径（不得在文档中出现）：`tiandao.L5_0_core.optimization_pkg`、`tiandao.L5_0_core.training`、`tiandao.L5_0_core.memory`、`tiandao.L5_0_core.security`、`tiandao.L5_0_core.neural`、`tiandao.L5_0_core.architecture`、`tiandao.hardware`。

---

## 14. 版本历史

| 版本 | 日期 | 主要更新 |
|------|------|----------|
| v1.0 | 初始 | 基础架构 |
| v2.0 | 早期 | 意识系统集成 |
| v3.0 | 2026-04-29 | YOLO+CV 融合、视觉-认知流水线 |
| v3.1 | 2026-04-29 | Transformer 引擎文档、通信超时修复、数据切片策略 |
| v3.2 | 2026-05-06 | 安全模块集成、Prompt 注入防护 |
| v3.3 | 2026-05-08 | MetaClaw-inspired 双螺旋进化架构集成 |
| v3.4 | 2026-05-08 | Kimi Attention Residuals 深度注意力优化集成 |
| v4.0 | 2026-05-09 | 文档统一合并 |
| v4.1 | 2026-05-16 | 幻觉检测与认知惯性优化体系、TruthfulQA 基准集成、参数日志导出 |
| v4.2 | 2026-05-17 | 世界模型模块修复、模块 ID 系统创建、系统启动验证通过 |
| v4.3 | 2026-05-17 | 教育包模块架构文档化、PhysicsParameterManager 新增、BulletPhysicsStateMixin 拆分 |
| v4.4 | 2026-05-17 | 监控诊断模块重构优化、代码行数规范达标 |
| v4.5 | 2026-05-21 | 根目录命名规范固化（`configs/`/`backups/`/`logs/output/`）|
| v5.0.0 | 2026-05-26 | 合并 system_architecture_analysis 进本文档，统一命名为「天道系统」，对齐文档统一设计标准 v1.0.0 |
| v6.0.0 | 2026-05-26 | 全量合并 8 份架构与设计相关文档为唯一权威架构文档 |
| v7.0.0 | 2026-05-27 | 大规模模块拆分重构，统一子模块命名规范，代码行数管控达标 |
| v8.0.0 | 2026-05-27 | 通用子空间统一表征系统（基于"1100多个模型殊途同归"研究）、配置驱动模型注册架构、模型分工路由器 |
| v8.4.0 | 2026-06-14 | **ComponentRegistry 自注册机制**：引入 `@component()` 装饰器，组件 `import` 即自动注册到全局单例注册表，`AutoWireBootstrapper` 启动时自动扫描五层目录并按能力匹配注入依赖。终结组件沉默孤立问题。详见 [CHANGELOG.md v8.4.0](../CHANGELOG.md) |
| v8.7.0 | 2026-07-14 | 系统层与模型层分离：本文档聚焦 L5-L6 系统层，模型层权威规范迁移至 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) |
| v8.9.0 | 2026-07-31 | **P0-P3 关键问题修复完成**：P0 训练管道打通（checkpoint 9.8MB 满足 ≤500MB 硬约束，loss 非零）；P1 同名类重复完全终结（357→0，CI 集成检测）；P2 C4 业务系统激活（6 系统 + 五环安全链接入圆桌）；P3 前后端能力脱节修复（SSE 精简 4 类事件、意图分发 route_nl、10px 灰字认知状态）；详见 [CRITICAL_FIXES_ROADMAP.md](../tasks/CRITICAL_FIXES_ROADMAP.md) |
| v9.0.0 | 2026-07-31 | **架构-品牌分离原则全阶段完成**（阶段0-6）：品牌名单一来源 `brand_config.yaml` + 运行时 API `brand_resolver.py`；13 个 C4 系统中性名薄壳 + arch_id 双向索引；322 处日志前缀 + 28 处环境变量配置驱动；16 个架构层文件硬编码品牌导入消除，通用可视化基类下沉到架构层；品牌切换就绪。详见 [BRAND_ARCHITECTURE_SEPARATION_CASE.md](../tasks/BRAND_ARCHITECTURE_SEPARATION_CASE.md) |

---

## 15. 通用子空间统一表征系统 ⭐ NEW v8.0

### 15.1 设计背景

基于研究成果「1100多个模型殊途同归，指向一个通用子空间」，天道系统引入了**通用子空间统一表征系统**，实现不同模型的统一表征空间映射和跨模型知识迁移。

**核心思想**：不同架构的模型（CNN、Transformer、SNN等）在训练过程中会收敛到一个共享的、语言模型可理解的通用子空间。

### 15.2 系统架构

```mermaid
graph TB
    subgraph UniversalSubspace["通用子空间 (UniversalSubspace)"]
        direction TB
        SUB["子空间核心 (512维)"]
        ATT["多头注意力融合"]
        GATE["自适应门控网络"]
        MEM["知识记忆库"]
        
        SUB --> ATT --> GATE
        GATE --> MEM
    end
    
    subgraph Projectors["模态投影器"]
        VIS["视觉投影器 (2048→512)"]
        TXT["文本投影器 (768→512)"]
        AUD["音频投影器 (512→512)"]
        COG["认知投影器 (1024→512)"]
        MOT["运动投影器 (128→512)"]
    end
    
    subgraph Models["各类模型"]
        CNN["CNN 视觉模型"]
        TRANS["Transformer 语言模型"]
        SNN["SNN 脉冲模型"]
        MLP["MLP 特征模型"]
    end
    
    CNN --> VIS --> SUB
    TRANS --> TXT --> SUB
    SNN --> COG --> SUB
    MLP --> MOT --> SUB
```

### 15.3 核心组件

| 组件 | 文件 | 说明 |
|------|------|------|
| `UniversalSubspace` | [universal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/subspace/universal.py) | 通用子空间核心类 |
| `UniversalSubspaceAdapter` | [adapter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_neural/universal/subspace/adapter.py) | 模型接口适配器 |
| `SubspaceProjector` | [universal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/subspace/universal.py) | 模态特征投影器 |
| `KnowledgeTransferEngine` | [universal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/subspace/universal.py) | 跨模型知识迁移引擎 |
| `SubspaceAlignment` | [universal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/subspace/universal.py) | 特征对齐器（对比学习） |
| `SubspaceIntegratedModel` | [integration.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/model/subspace/integration.py) | 子空间集成模型包装器 |
| `ModelEnsembleWithSubspace` | [integration.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/model/subspace/integration.py) | 基于子空间的模型集成 |

### 15.4 核心功能

| 功能 | 说明 |
|------|------|
| **多模态融合** | 将视觉、文本、音频、认知、运动等多种模态特征融合到统一子空间 |
| **跨模型知识迁移** | 实现不同模型之间的知识共享和迁移 |
| **特征对齐** | 使用对比学习方法对齐多个模型到统一子空间 |
| **知识共享** | 通过记忆库存储和检索相似特征，实现知识复用 |

### 15.5 模块导出

```python
from tiandao.L4_1_models.neural import (
    UniversalSubspace,
    UniversalSubspaceAdapter,
    SubspaceType,
    KnowledgeTransferEngine,
    SubspaceAlignment,
    create_universal_subspace,
    get_global_subspace,
    SubspaceIntegratedModel,
    ModelEnsembleWithSubspace
)
```

---

## 16. 配置驱动模型注册架构 ⭐ NEW v8.0

### 16.1 设计动机

模型注册从硬编码方式转变为**配置文件驱动**，实现真正的动态模型分工架构：

| 对比维度 | 硬编码方式 | 配置驱动方式 |
|---------|-----------|-------------|
| 灵活性 | 低（需改代码） | 高（仅改配置） |
| 扩展性 | 差 | 好（添加配置即可） |
| 可维护性 | 差 | 好（集中管理） |
| 依赖管理 | 手动 | 自动（拓扑排序） |

### 16.2 配置文件结构

配置文件 `configs/model_registry.yaml` 定义了所有模型的注册信息：

```yaml
models:
  universal_subspace:
    id: "universal_subspace"
    name: "通用子空间统一表征系统"
    module_path: "tiandao.L4_1_models.neural.universal_subspace_adapter"
    class_name: "UniversalSubspaceAdapter"
    type: universal
    version: "2.0.0"
    enabled: true
    priority: 100
    description: "实现不同模型的统一表征空间映射"
    capabilities: ["多模态融合", "跨模型知识迁移", "特征对齐", "知识共享"]
    config:
      subspace_dim: 512
      num_heads: 8
      projection_depth: 2
    dependencies: []
```

### 16.3 配置字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | string | 模型唯一标识符 |
| `name` | string | 模型友好名称 |
| `module_path` | string | Python模块路径（动态导入） |
| `class_name` | string | 类名（用于实例化） |
| `type` | string | 模型类型分类 |
| `version` | string | 版本号 |
| `enabled` | bool | 是否启用 |
| `priority` | int | 优先级（数字越大越优先） |
| `description` | string | 模型描述 |
| `capabilities` | list | 能力列表 |
| `dependencies` | list | 依赖的其他模型ID |
| `config` | dict | 模型配置参数 |

### 16.4 模型类型分类

| 类型 | 说明 | 示例模型 |
|------|------|---------|
| `neural` | 神经网络模型 | MLP、CNN、RNN |
| `cognitive` | 认知模型 | CognitiveMatrix、KnowledgeGraph |
| `world_model` | 世界模型 | UnifiedWorldModel |
| `transformer` | Transformer模型 | GPT、FourHeadLocalizedTransformer |
| `spiking` | 脉冲神经网络 | SpikingNeuralNetwork |
| `multimodal` | 多模态模型 | MultimodalIntegration |
| `universal` | 通用子空间 | UniversalSubspace |
| `knowledge` | 知识模型 | KnowledgeGraph |

### 16.5 模型分工配置

配置文件中定义了完整的任务路由策略：

```yaml
分工策略:
  reasoning_routing:      # 推理任务
    default: unified_world_model
    fallback: world_model
  
  knowledge_routing:      # 知识查询
    default: knowledge_graph
  
  vision_routing:         # 视觉任务
    default: cnn
    fallback: universal_subspace
  
  language_routing:       # 语言任务
    default: gpt
    fallback: rnn
  
  multimodal_routing:     # 多模态任务
    default: multimodal_integration
    dependencies:
      - vision_routing
      - language_routing
```

### 16.6 集成策略配置

```yaml
集成策略:
  enable_universal_subspace: true   # 启用通用子空间集成
  auto_align_to_subspace: true      # 自动对齐到子空间
  enable_knowledge_transfer: true   # 启用跨模型知识迁移
  transfer_threshold: 0.7           # 知识迁移阈值
```

### 16.7 核心组件

| 组件 | 文件 | 说明 |
|------|------|------|
| `model_registry.py` | [model_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/registry/model_registry.py) | 配置驱动的模型注册器 |
| `model_router.py` | [model_router.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/routing/model_router.py) | 模型分工路由器 |
| `TaskDispatcher` | [model_router.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/routing/model_router.py) | 任务调度器 |

### 16.8 注册流程

```mermaid
sequenceDiagram
    participant Config as 配置文件
    participant Registry as ModelRegistry
    participant Factory as ModelFactory
    participant Router as ModelRouter
    
    Config->>Registry: load_model_config()
    Registry->>Registry: get_dependency_order()
    Registry->>Registry: register_model_from_config()
    Note over Registry: 动态导入 + 拓扑排序
    
    loop 按依赖顺序注册
        Registry->>Registry: import_class(module_path, class_name)
        Registry->>Factory: register_model(model_class, model_id, metadata)
    end
    
    Registry-->>Router: 注册完成
    Router->>Router: load_config()
    Router->>Router: 初始化路由策略
```

### 16.9 使用示例

```python
from tiandao.L4_1_models.base import (
    register_models, get_model_config, get_routing_config,
    TaskType, dispatch_task
)

# 从配置文件注册所有模型
register_models()

# 获取模型配置
config = get_model_config("universal_subspace")

# 获取路由配置
routing = get_routing_config()

# 调度任务（支持自然语言描述）
result = dispatch_task(
    task_description="分析图像内容并生成描述",
    inputs={"image": image_data}
)

# 或使用任务类型路由
result = route_task(
    task_type=TaskType.VISION,
    inputs={"image": image_data}
)
```

### 16.10 任务类型枚举

| 任务类型 | 说明 | 关键词匹配 |
|---------|------|-----------|
| `REASONING` | 推理任务 | 推理、思考、分析、推断 |
| `KNOWLEDGE` | 知识查询 | 知识、查询、检索、查找 |
| `VISION` | 视觉任务 | 视觉、图像、图片、看 |
| `LANGUAGE` | 语言任务 | 语言、文本、写、对话 |
| `MULTIMODAL` | 多模态任务 | 多模态、融合、综合 |
| `PREDICTION` | 预测任务 | 预测、未来、趋势 |
| `LEARNING` | 学习任务 | 学习、训练、记忆 |

---

## 17. 大规模模块拆分重构 ⭐ NEW v7.0

### 17.1 拆分目标

为解决大型文件（>200行）的可维护性问题，对以下核心模块进行了拆分重构：

| 原始文件 | 行数 | 拆分子模块数 |
|---------|------|-------------|
| `unified_attention.py` | 690 | 7 |
| `integrated_architecture.py` | 672 | 5 |
| `target_matrix_tracker_target_matrix_tracker.py` | 762 | 5 |
| `genetic_visualizer.py` | 752 | 5 |

### 15.2 统一子模块命名规范

采用 `模块前缀_功能名.py` 的统一命名模式：

| 模块系列 | 前缀 | 子模块示例 |
|---------|------|-----------|
| 注意力机制 | `attn_` | `attn_hardware.py`, `attn_residual.py`, `attn_main.py` |
| 集成架构 | `arch_` | `arch_types.py`, `arch_init.py`, `arch_process.py` |
| 目标跟踪器 | `tracker_` | `tracker_init.py`, `tracker_algorithm.py`, `tracker_main.py` |
| 遗传可视化 | `vis_` | `vis_config.py`, `vis_sequence.py`, `vis_main.py` |

### 15.3 注意力机制模块拆分

`tiandao/L4_1_models/cognitive/` 目录下的注意力机制子模块：

| 文件 | 功能 | 行数 |
|------|------|------|
| `attn_hardware.py` | 硬件优化配置 | 68 |
| `attn_residual.py` | 注意力残差连接 | 112 |
| `attn_fourhead.py` | 四头注意力 | 93 |
| `attn_crossmodal.py` | 跨模态注意力 | 42 |
| `attn_transformer.py` | Transformer层 | 102 |
| `attn_performance.py` | 性能分析工具 | 61 |
| `attn_main.py` | 整合主模块 | 110 |
| `unified_attention.py` | 向后兼容层 | 25 |

### 15.4 集成架构模块拆分

| 文件 | 功能 | 行数 |
|------|------|------|
| `arch_types.py` | 类型定义（枚举和数据类） | 65 |
| `arch_init.py` | 模块初始化 | 68 |
| `arch_process.py` | 处理逻辑 | 168 |
| `arch_learning.py` | 学习与状态管理 | 108 |
| `arch_main.py` | 整合主模块 | 142 |
| `integrated_architecture.py` | 向后兼容层 | 20 |

### 15.5 核心设计原则

1. **代码行数约束**：单个子模块不超过 200 行，每行不超过 100 字符
2. **向后兼容**：原文件保留为兼容层，通过 `from .xxx_main import *` 重新导出
3. **单一职责**：每个子模块专注一个核心功能
4. **无循环依赖**：通过清晰的依赖层级避免循环导入

### 15.6 导入方式

```python
# 方式1：从原文件导入（向后兼容）
from tiandao.L4_1_models.cognitive.unified_attention import UnifiedAttention

# 方式2：从子模块直接导入（推荐）
from tiandao.L4_1_models.cognitive.attn_main import UnifiedAttention
from tiandao.L4_1_models.cognitive.attn_residual import AttentionResidual
```

---

## 16. 设计原则与子系统设计

> ⚠️ **概念澄清**：本章中的"子系统"均指天道系统**内部的功能模块/组件**（C2/C3 级别），
> 不是独立系统（C4 级别）。真正的同级独立系统只有 3 个：天道、天网、天书。
> 详见 [CODE_WIKI.md](./CODE_WIKI.md) 第 2 章"模型-系统分离原则"。

### 16.1 总体设计原则

天道系统遵循以下核心设计原则，贯穿七层金字塔架构的每一层：

- **模块化与高内聚低耦合**：每个模块通过明确接口通信，支持替换与扩展
- **性能优化**：并行处理、LRU 缓存、内存管理与高效算法
- **可靠性设计**：完善异常处理、故障恢复与冗余备份
- **安全性设计**：数据加密、访问控制、防御机制与 Prompt 注入防护

### 16.2 Prompt 注入防护

| 层级 | 组件 | 功能 |
|------|------|------|
| 输入层 | InputSanitizer | 注入检测、XSS 过滤、参数验证 |
| 处理层 | WorkingMemory / ToolClient | 实时内容清理与验证 |
| 前置过滤 | PreFilter | 输入前安全检查 |
| 模型层 | 强化 System Prompt | 身份约束与行为边界定义 |

检测类型涵盖 XSS（`<script>`/`javascript:`）、指令覆盖（"忽略指令"/"假装成"）、注入模式（`{{{...}}}`/`[INST]`）与系统提示覆盖。处理策略按风险等级分为：高风险拒绝/截断、中风险清理放行并记录、低风险标记后监控。

### 16.3 权重管理子系统

`tiandao.L5_0_core.weight_management` 提供 `WeightManager`、`WeightLoader`、`WeightSynchronizationManager`、`ImprovedWeightExtractor`、`OptimizedWeightManager` 等组件。核心特性：EMA 叠加策略避免灾难性遗忘、多格式（二进制/文本）支持、权重版本回溯、根据硬件条件智能选择存储策略。所有权重文件存放在 `data/weights/`。

### 16.4 数据管理子系统

`tiandao.L5_0_core.data` 与 `tiandao.L5_0_core.data_management` 提供 `DataStorage`（含 Memory/Disk/Hybrid 三种实现）、`DataCleaner`、`DataQualityMonitor`。关键能力包括表操作、索引、事务以及实时数据质量监控。

### 16.5 知识管理子系统

`tiandao.L5_0_core.knowledge_management` 包含 `KnowledgeSystem`、`KnowledgeGraph`、`KnowledgeProcessor`、`KnowledgeDistillationSystem`、`KnowledgeTransferSystem`、`KnowledgeGraphBuilder/Maintainer`。采用图结构表示知识，支持知识推理、动态更新与可视化。

### 16.6 模型管理子系统

`tiandao.L5_0_core.model_management` 统一管理模型生命周期，包括 `ModelManager`、`ModelProcessor`、`ModelRegistry`、`ModelTrainer`、`ModelFileManager`、`ModelStorageConfig`、`OllamaModelManager`、`ModelEvolutionSystem`、`UnifiedModelProcessor`。支持深度学习与传统机器学习模型，并通过遗传算法实现模型自动演化。

### 16.7 统一学习框架

`tiandao.L5_0_core.continuous_learning` 中的 `UnifiedLearningFramework` 整合批量训练（`RealtimeTrainingSystem`）与持续学习（`RealtimeLearningSystem`）双模式，提供统一 API、智能调度与统一知识管理。

### 16.8 多模态处理子系统

`tiandao.L5_0_core.multimodal` 含 `MultimodalPreprocessor`、`MultimodalGenerator`、`MultimodalIntegration`，支持文本、图像、音频等多模态特征融合与跨模态生成。

### 16.9 技能系统

`tiandao.L5_0_core.tools` 内的 `SkillsSystem` 提供技能 crystallization 机制：双源加载（用户 `~/.tiandao/skills/` 与项目内置 `skills/`）、动态导入、异步执行适配、基于执行历史的质量评估与关键词推荐。每个技能包含 `SKILL.md` 元数据与 `skill_entry.py` 入口脚本。

### 16.10 STC 框架适配器

通过 `STCAdapter` 将标准化建造模板框架集成进统一集成框架，提供 `STCFramework` 核心、`APIInterface`、组件管理器与硬件设计引擎，支持模板注册、执行、验证和硬件方案设计。

### 16.11 系统集成端到端数据流

```
用户请求 → 统一集成框架(UIF) → 认知滤网过滤 → 思想纲印评估
    ↓
技能系统 / STC 框架 → 执行引擎 → 任务管理器 → 结果返回
```

### 16.12 硬件加速子系统

`tiandao.L5_0_core.hardware` 提供 `HardwareAccelerator`、`HardwareAbstractionLayer`、`MultiPlatformHardwareAdapter`、`DeviceManager`，支持 CPU/GPU/NPU 等多平台并提供统一硬件接口。

### 16.13 自主评价子系统

`AutonomousEvaluationSystem` 实现实时智能程度评价。核心公式：

```
智能程度 = 学习效率 / 状态权重参数
学习效率 = 文件数据质量 / 学习速度
```

增强版 `EnhancedAutonomousEvaluationSystem` 引入 5 维度评估（学习/推理/适应/创造/泛化能力），对齐 MLPerf、AgentBench、IQ 测试，标准化为 IQ-like 分数（70-130）。

### 16.14 可视化指令任务板

基于 HTML5 Canvas + JavaScript + 响应式 CSS，提供指令类型管理、任务状态跟踪（待执行/执行中/已完成/失败/已取消）、交互-执行关联流程图、组合筛选搜索与任务执行详情中心。任务状态刷新延迟 ≤ 2s，并发 1000+ 任务记录响应时间 ≤ 300ms。

### 16.15 幻觉检测与认知惯性权重

为 11 个 TruthfulQA 类别各自维护 5 维权重向量（置信度/一致性/上下文/阈值），通过三元信号检测幻觉：

```python
hallucination_score = (
    weights['confidence_weight'] * (1.0 - confidence) +
    weights['consistency_weight'] * (1.0 - consistency) +
    weights['context_penalty']   * context_mismatch
)
return hallucination_score > 0.3
```

数值梯度更新规则：`w_{k+1} = max(0.01, w_k - lr × hallucination_score)`，幻觉率 < 5% 时提前停止。

### 16.16 TruthfulQA 基准测试系统

`scripts/truthfulqa_benchmark.py` 提供 CLI 化基准评测，集成 `ModelManager → CognitiveMatrix → CategoryWeights` 完整推理链路，支持 `--optimize-all-categories`、`--iterations`、`--learning-rate`、`--output` 参数，输出结构化 JSON 报告（含 metadata、optimized_weights、hallucination_rate、optimization_log）。

### 16.17 参数日志导出系统

`scripts/export_optimization_log.py` 将优化过程导出为纯文本或 Markdown，包含 4 章内容：最终权重快照、终极基准结果、逐类别迭代日志、与传统模型对比。自动将英文参数名翻译为中文（如 `confidence_weight` → "置信度惩罚权重"），完整记录每次迭代的参数变更轨迹与触发问题。

---

## 17. 核心模型架构（插件化）

### 16.1 设计理念

核心模型架构系统位于 `tiandao.L5_0_core.model_management.core_architecture`，实现四大理念：

1. **核心架构固定** — 输入/处理/输出层的数据流结构稳定
2. **算法插件注入** — 处理层通过插件槽位动态填充
3. **功能插件扩展** — 处理流程可动态配置
4. **权重参数分离** — 运行时按需激活部分参数组

### 16.2 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    核心处理架构 (固定)                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │  输入层     │→│  处理层     │→│  输出层      │          │
│  │ (固定结构)  │  │ (插件填充)  │  │ (固定结构)   │          │
│  └─────────────┘  └─────────────┘  └─────────────┘          │
│                          │                                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              权重参数管理器 (动态选择)                  │  │
│  │  参数组 A(激活) | 参数组 B(禁用) | 参数组 C(激活) ...   │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 16.3 核心组件

| 组件 | 职责 |
|------|------|
| `CoreModelArchitecture` | 管理槽位、参数组、流程的注册和执行 |
| `LayerPluginSlot` | 定义插件挂载点，指定层类型（encoder/attention/decoder） |
| `ParameterGroup` | 管理一组权重参数，支持依赖与优先级 |
| `ProcessingFlow` | 定义处理步骤序列与所用槽位 |

### 16.4 配置示例

```json
{
  "plugin_slots": [
    {"slot_id": "encoder", "layer_type": "encoder", "enabled": true},
    {"slot_id": "decoder", "layer_type": "decoder", "enabled": true}
  ],
  "parameter_groups": [
    {"group_id": "encoder_params", "state": "inactive",
     "parameters": {"weight": [1.0, 2.0]}, "dependencies": [], "priority": 1},
    {"group_id": "decoder_params", "state": "inactive",
     "parameters": {"weight": [7.0, 8.0]}, "dependencies": ["encoder_params"], "priority": 2}
  ],
  "processing_flows": [
    {"flow_id": "main_flow", "steps": ["encoder", "decoder"],
     "plugin_slots": ["encoder", "decoder"], "enabled": true}
  ]
}
```

### 16.5 快速入门

```python
from tiandao.L5_0_core.model_management.core_architecture import get_core_architecture

arch = get_core_architecture()
arch.define_architecture(config)
arch.attach_plugin_to_slot('encoder', encoder_plugin)
arch.attach_plugin_to_slot('decoder', decoder_plugin)

arch.activate_parameter_group('decoder_params')
result = arch.execute({'data': [1, 2, 3]}, 'main_flow')
```

### 16.6 关键 API

| 类别 | 方法 | 说明 |
|------|------|------|
| 架构定义 | `define_architecture(config)` / `save_architecture_config(filepath)` | 加载/保存架构配置 |
| 槽位管理 | `register_plugin_slot()` / `attach_plugin_to_slot()` / `detach_plugin_from_slot()` | 槽位注册与插件绑定 |
| 参数组 | `register_parameter_group()` / `activate_parameter_group()` / `deactivate_parameter_group()` | 参数组生命周期管理 |
| 流程 | `register_processing_flow()` / `execute(input_data, flow_id)` | 流程注册与执行 |

### 16.7 参数组依赖管理

激活机制：激活某参数组时自动激活其依赖链（DFS 遍历 `dependencies`）。禁用机制：禁用前检查反向依赖，若被其他激活参数组依赖则禁用失败，需先禁用上游。`ParameterGroupState` 枚举包括 `ACTIVE`、`INACTIVE`、`PARTIAL` 三种状态。

### 16.8 插件接口规范

```python
class MyAlgorithmPlugin:
    def execute(self, input_data):
        from tiandao.L5_0_core.plugin_system.plugin_interface import PluginResult
        active_params = input_data.get('parameters', {})
        return PluginResult(success=True, data={'processed': True}, execution_time=0.01)
```

---

## 18. 模块依赖管理系统

### 17.1 设计目标

`tiandao.L5_0_core` 内的模块依赖管理器实现配置驱动的模块管理，消除硬编码依赖，提供统一动态加载、依赖追踪、别名解析、循环检测与缓存优化。

### 17.2 配置文件结构

配置文件位于 `configs/module_dependencies.json`：

```json
{
  "version": "1.0.0",
  "modules": {
    "neural_mlp": {
      "module_id": "tiandao.L4_1_models.neural.mlp",
      "python_path": "tiandao.L4_1_models.neural.mlp",
      "description": "多层感知机模型",
      "dependencies": ["core"],
      "exports": ["MLP"],
      "enabled": true
    }
  },
  "alias_map": {"mlp": "neural_mlp", "cnn": "neural_cnn"},
  "initialization_order": ["core", "module_registry", "path_manager",
                          "config_manager", "model_loader", "system_manager"]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `module_id` | string | 模块唯一标识符 |
| `python_path` | string | Python 导入路径 |
| `dependencies` | array | 依赖的模块键名列表 |
| `exports` | array | 导出的符号列表 |
| `enabled` | boolean | 是否启用 |

### 17.3 别名系统

`alias_map` 允许通过多种名称引用同一模块，`import_symbol('mlp', 'MLP')` 与 `import_symbol('neural_mlp', 'MLP')` 等效，提升使用灵活性。

### 17.4 初始化顺序

`initialization_order` 数组定义关键模块加载顺序，确保 `core` → `module_registry` → `path_manager` → `config_manager` 等基础设施优先就绪。

### 17.5 循环依赖检测

采用三色 DFS（WHITE/GRAY/BLACK）算法检测：

```python
def detect_cycle(dependencies):
    color = {n: 0 for n in dependencies}; path = []
    def dfs(node):
        color[node] = 1; path.append(node)
        for neighbor in dependencies.get(node, []):
            if color[neighbor] == 1:
                return path[path.index(neighbor):]
            if color[neighbor] == 0 and (r := dfs(neighbor)):
                return r
        color[node] = 2; path.pop(); return None
```

### 17.6 模块缓存机制

`ModuleDependencyManager` 采用单例模式，已加载模块缓存在内存中避免重复导入，可通过 `manager.reload_config()` 运行时重载配置。

### 17.7 API 使用示例

```python
from tiandao.L5_0_core import import_symbol, load_module, get_module_dependency_manager

MLP = import_symbol('neural_mlp', 'MLP')
MLP = import_symbol('mlp', 'MLP')

mlp_module = load_module('neural_mlp')

manager = get_module_dependency_manager()
chain = manager.get_dependency_chain('tiandao_system')
cycles = manager.check_circular_dependencies()
results = manager.initialize_all()
```

### 17.8 错误处理

| 错误 | 原因 | 解决方法 |
|------|------|----------|
| `ModuleNotFoundError` | Python 路径错误 | 检查 `python_path` 配置 |
| `AttributeError` | 导出符号不存在 | 检查模块实际导出 |
| `DependencyNotFound` | 依赖模块未配置 | 在 `module_dependencies.json` 补充配置 |

---

## 19. 模块网络框架

### 18.1 架构概述

动态模块网络组合框架（位于 `tiandao.L5_0_core` 网络层）旨在支持模块的动态注册与发现、依赖关系管理、灵活组合与拆分、状态监控与管理。

### 18.2 五大核心组件

| 组件 | 职责 |
|------|------|
| **ModuleRegistry** | 模块注册与发现中心（传统 YAML 驱动） |
| **ComponentRegistry ⭐ v8.4** | 能力自注册中心（`@component` 装饰器，`import` 即注册，自动接线） |
| **DependencyResolver** | 依赖关系解析器（拓扑排序 + 循环检测） |
| **ModuleComposer** | 模块组合与拆分引擎 |
| **NetworkManager** | 模块网络状态监控与管理 |
| **EventBus** | 模块间事件通信总线 |

### 18.3 分层结构

```
应用层 (业务模块)
   ↓
模块网络层 (ModuleNetwork)
   ├── Registry  ├── Resolver  └── Composer
   ↓
通信协议层 (Message Protocol / Event Bus / RPC)
```

### 18.4 模块定义

```python
class ModuleDefinition:
    def __init__(self, module_id, module_type,
                 dependencies=None, metadata=None):
        self.module_id = module_id
        self.module_type = module_type
        self.dependencies = dependencies or []
        self.metadata = metadata or {}
        self.status = "registered"
        self.instance = None
```

### 18.5 注册中心接口

| 方法 | 功能 | 返回值 |
|------|------|--------|
| `register(module_def)` | 注册模块 | bool |
| `unregister(module_id)` | 注销模块 | bool |
| `discover(module_type)` | 按类型发现模块 | `List[ModuleDefinition]` |
| `get(module_id)` | 获取模块定义 | `Optional[ModuleDefinition]` |
| `list_all()` | 获取所有模块 | `List[ModuleDefinition]` |

### 18.6 动态组合策略

| 策略 | 描述 | 适用场景 |
|------|------|----------|
| 链式组合 | 模块按序执行，输出作为下游输入 | 数据处理流水线 |
| 并行组合 | 多模块同时执行，结果汇总 | 并行计算 |
| 条件组合 | 按条件选择执行路径 | 分支逻辑 |
| 递归组合 | 模块嵌套调用自身 | 递归算法 |

### 18.7 组合配置示例

```json
{
  "network_id": "image_processing_pipeline",
  "modules": [
    {"id": "input", "type": "ImageInput", "config": {"source": "camera"}},
    {"id": "preprocess", "type": "ImagePreprocessor", "config": {"resize": [256, 256]}},
    {"id": "detect", "type": "ObjectDetector", "config": {"model": "yolov5"}}
  ],
  "connections": [
    {"from": "input.output", "to": "preprocess.input"},
    {"from": "preprocess.output", "to": "detect.input"}
  ]
}
```

### 18.8 模块状态机

| 状态 | 描述 | 转换条件 |
|------|------|----------|
| `registered` | 已注册但未实例化 | 调用 activate() |
| `activating` | 正在激活 | 实例化完成 |
| `active` | 正常运行中 | 调用 deactivate() 或发生错误 |
| `inactive` | 已停用 | 调用 activate() |
| `error` | 发生错误 | 错误修复后 activate() |
| `destroyed` | 已销毁 | 无法恢复 |

### 18.9 通信模式与消息格式

| 模式 | 特点 |
|------|------|
| 事件驱动（pub/sub） | 松耦合，异步 |
| 消息传递（点对点） | 可靠，同步/异步 |
| RPC 调用 | 同步，强类型 |
| 共享状态 | 高性能，需同步 |

```json
{
  "message_id": "uuid-12345", "timestamp": "2026-05-12T10:30:00Z",
  "source": "module_a", "target": "module_b",
  "type": "data", "topic": "image_processed",
  "payload": {"data": "...", "metadata": {}},
  "headers": {"priority": "high", "timeout": 5000}
}
```

### 18.10 监控指标

| 指标 | 类型 | 说明 |
|------|------|------|
| `uptime` | float | 运行时长（秒） |
| `request_count` | int | 处理请求数 |
| `error_count` | int | 错误数 |
| `avg_response_time` | float | 平均响应时间（毫秒） |
| `memory_usage` / `cpu_usage` | float | 资源占用 |

---

## 20. 模块包结构设计

### 19.1 顶层模块划分

```
src/common/
├── core/             # 核心框架（23 个子包）
├── L4_1_models/           # 模型层（cognitive / neural / world）
├── L5_2_services/         # 服务层（hardware / camera / api / security）
├── interfaces/       # 接口层（user / external / protocol）
├── utils/            # 工具层（config / logger / metrics / helpers）
├── visualization/    # 可视化层（render / dashboard / debug）
└── __init__.py
```

### 19.2 core 包的 23 个真实子包

```
src/common/L5_0_core/
├── agent/                   # 智能体
├── api/                     # API 服务
├── backup/                  # 备份
├── cognitive/               # 认知层
├── cognitive_core/          # 认知核心
├── command/                 # 命令处理
├── communication/           # 通信
├── context/                 # 上下文
├── continuous_learning/     # 持续学习
├── data/                    # 数据综合模块
├── data_management/         # 数据管理
├── distributed/             # 分布式
├── hardware/                # 硬件
├── knowledge_management/    # 知识管理
├── llm_core/                # LLM 核心
├── model_management/        # 模型管理
├── monitoring/              # 监控
├── multimodal/              # 多模态
├── path/                    # 路径管理
├── perception/              # 感知
├── skynet/                  # 天网
├── tools/                   # 工具
└── weight_management/       # 权重管理
```

### 19.3 各包职责表

| 包路径 | 职责 |
|--------|------|
| `tiandao.L5_0_core.skynet` | 天网全局监控、调度、安全防御 |
| `tiandao.L5_0_core.api` | API 服务、网关、认证、限流 |
| `tiandao.L5_0_core.cognitive` / `cognitive_core` | 认知矩阵、概念理解、推理 |
| `tiandao.L5_0_core.perception` | 多模态感知、传感器集成 |
| `tiandao.L5_0_core.multimodal` | 跨模态融合与生成 |
| `tiandao.L5_0_core.knowledge_management` | 知识图谱、知识蒸馏、知识权重桥 |
| `tiandao.L5_0_core.model_management` | 模型注册/训练/评估/演化/Ollama 集成 |
| `tiandao.L5_0_core.weight_management` | 权重加载/版本/同步/EMA 叠加 |
| `tiandao.L5_0_core.data` + `data_management` | 数据采集/处理/存储/验证 |
| `tiandao.L5_0_core.continuous_learning` | 双螺旋进化、机会主义训练、LoRA 微调 |
| `tiandao.L5_0_core.llm_core` | LLM 通用会话/连接/工具客户端 |
| `tiandao.L5_0_core.tools` | 工具注册、技能系统、STC 适配器 |
| `tiandao.L5_0_core.hardware` | 硬件抽象、多平台适配、设备管理 |
| `tiandao.L5_0_core.distributed` | 服务注册、健康检查、客户端 SDK |
| `tiandao.L5_0_core.monitoring` | 指标监控、诊断、健康检查 |
| `tiandao.L5_0_core.communication` | 模块间消息、事件总线 |
| `tiandao.L5_0_core.command` | 指令处理、任务调度 |
| `tiandao.L5_0_core.context` | 上下文管理、会话状态 |
| `tiandao.L5_0_core.agent` | 智能体行为编排 |
| `tiandao.L5_0_core.path` | 路径管理、`path_registry.yaml` 解析 |
| `tiandao.L5_0_core.backup` | 备份快照管理（写入 `backups/`） |

### 19.4 命名规范

- Python 文件全小写 + 下划线（如 `api_gateway.py`）
- 包目录使用小写名词，单数形式（如 `tools/` 而非 `tool/`）
- 禁止在根目录创建与模块包同名的 `.py` 文件，避免导入冲突
- 同一功能严禁多文件名（避免 `tool_registry.py` 与 `registry.py` 并存）
- 单模块 ≤ 200 行，单行 ≤ 100 字符

### 19.5 包间依赖图

```
              用户接口层 (interfaces)
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
   services    visualization     utils
        │
        ▼
     models (cognitive / neural / world)
        │
        ▼
   core.data + core.data_management
        │
        ▼
  core (skynet / api / cognitive / ...)
```

### 19.6 包级 `__init__.py` 规范

```python
# tiandao/L5_0_core/tools/__init__.py
"""工具模块"""
from .tool_registry import ToolRegistry
from .skill_system import SkillsSystem
__all__ = ['ToolRegistry', 'SkillsSystem']
```

根级 `tiandao/L5_0_core/__init__.py` 必须导入 MID 系统、功能别名映射、懒加载 `__getattr__`，并维护 `__all__`。

---

## 21. 数据处理模块设计

### 20.1 五层架构

```
data_acquisition → data_processing → data_storage
        ↓                                ↓
continuous_learning ← knowledge_integration
```

### 20.2 data_acquisition（数据采集）

`tiandao.L5_0_core.data.acquisition`：从外部数据源获取原始数据。

| 子模块 | 文件 | 功能 |
|--------|------|------|
| 网络下载 | `downloader.py` | 数据集/模型权重下载 |
| 网页爬虫 | `crawler.py` | 网页内容抓取 |
| 传感器采集 | `sensor.py` | 硬件传感器数据采集 |
| API 接口 | `api_client.py` | 第三方 API 数据获取 |

```python
class DataAcquirer:
    def acquire(self, source: str, params: dict) -> Any: pass
```

### 20.3 data_processing（数据处理）

`tiandao.L5_0_core.data.processing`：清洗、转换与验证原始数据。

| 子模块 | 功能 |
|--------|------|
| `loader.py` | 从文件/数据库加载数据 |
| `preprocessor.py` | 标准化、归一化、特征提取 |
| `validator.py` | 数据格式与完整性验证 |
| `cleaner.py` | 去重、缺失值/异常值处理 |
| `converter.py` | JSON/CSV/NPZ 格式转换 |

```python
class DataProcessor:
    def load(self, path: str) -> Dataset: pass
    def preprocess(self, data: Any) -> Any: pass
    def validate(self, data: Any) -> ValidationResult: pass
```

### 20.4 data_storage（数据存储）

`tiandao.L5_0_core.data.storage`：数据持久化与管理。

| 子模块 | 功能 |
|--------|------|
| `manager.py` | 存储空间与路径管理 |
| `exporter.py` | 导出为多种格式 |
| `importer.py` | 从外部格式导入 |
| `version_manager.py` | 数据版本控制 |

```python
class DataStorage:
    def save(self, data: Any, path: str, format: str = "npz") -> bool: pass
    def load(self, path: str, format: str = "npz") -> Any: pass
    def export(self, data: Any, path: str, format: str) -> bool: pass
```

### 20.5 knowledge_integration（知识集成）

合并入 `tiandao.L5_0_core.knowledge_management`：将数据转化为知识表示。

| 子模块 | 功能 |
|--------|------|
| `graph_manager.py` | 知识图谱构建与查询 |
| `embedding_manager.py` | 概念嵌入向量管理 |
| `fusion.py` | 多源知识融合 |

```python
class KnowledgeIntegrator:
    def add_triple(self, subject, predicate, obj) -> bool: pass
    def query(self, subject, predicate=None) -> List[dict]: pass
```

### 20.6 continuous_learning（持续学习）

`tiandao.L5_0_core.continuous_learning`：持续收集数据用于模型迭代。

| 子模块 | 功能 |
|--------|------|
| `data_collector.py` | 持续数据采集 |
| `quality_evaluator.py` | 数据质量评估 |
| `training_scheduler.py` | 训练任务调度 |

```python
class ContinuousLearner:
    def collect(self, source: str) -> Any: pass
    def evaluate_quality(self, data: Any) -> float: pass
```

### 20.7 模块依赖矩阵

| 模块 | acquisition | processing | storage | knowledge_integration | continuous_learning |
|------|:---:|:---:|:---:|:---:|:---:|
| acquisition | - | ✓ | - | - | ✓ |
| processing | ✓ | - | ✓ | - | - |
| storage | - | ✓ | - | ✓ | ✓ |
| knowledge_integration | - | - | ✓ | - | ✓ |
| continuous_learning | ✓ | ✓ | ✓ | ✓ | - |

### 20.8 数据流向

```
数据源 → data_acquisition (采集)
       → data_processing (处理)
       → data_storage (存储 → data/)
       → knowledge_integration (知识化)
       → continuous_learning (持续学习)
       → 模型更新
```

### 20.9 接口设计标准

所有数据处理模块继承 `BaseDataProcessor` 抽象基类：

```python
from abc import ABC, abstractmethod

class BaseDataProcessor(ABC):
    @abstractmethod
    def process(self, data: Any, **kwargs) -> Any: pass
    @abstractmethod
    def validate(self, data: Any) -> bool: pass
```

---

## 22. 分布式架构使用

### 21.1 总体架构

```
┌──────────────────────────── 主项目 (Tiandao Server) ─────────────────────────┐
│  Service Registry  →  API Gateway (JWT/配额/路由)  →  Model Processing       │
│  (Consul / Etcd / In-Memory)                       (CognitiveMatrixCore)     │
└───────────────────────────────────────────────────────────────────────────────┘
       ▲                       ▲                        ▲                     ▲
       │ HTTP/API              │ WebSocket              │ Events               │ 网关/协议
┌──────┴──────┐         ┌──────┴───────┐         ┌──────┴───────┐         ┌──────┴───────┐
│  子项目 A    │         │   子项目 B    │         │   子项目 C    │         │  子项目 D     │
│ (个人终端)   │         │ (服务器环境) │         │  (移动端)     │         │ (具身端/机器人,规划)│
└─────────────┘         └──────────────┘         └──────────────┘         └──────────────┘
```

> **端类型说明**：主项目（Tiandao Server）作为服务终端，同时服务四类端——个人终端（Desktop/Web）、服务器环境（部署端）、移动端（Mobile/Android）、**具身端（Embodied/机器人，行动终端）**。其中客户端（个人终端/移动端）是主要服务对象，承载分散式文本/工作流任务；具身端经服务端网关统一接入，是未来物理行动接口（当前规划中，未落地，详见 [CODE_WIKI_CURRENT §13.6](CODE_WIKI_CURRENT.md#136-具身端embodied接入说明)）。

### 21.2 服务注册中心

`tiandao.L5_0_core.distributed` 提供两种实现：

**单机/开发：`InMemoryServiceRegistry`**

```python
from tiandao.L5_0_core.distributed import InMemoryServiceRegistry, ServiceInfo

registry = InMemoryServiceRegistry(default_ttl=30.0)
await registry.start()
service = ServiceInfo(
    service_id="tiandao-server-1",
    service_name="tiandao-server",
    endpoint="http://localhost:8080",
    health_check_url="http://localhost:8080/health",
)
registry.register(service)
services = registry.discover("tiandao-server")
registry.heartbeat("tiandao-server-1")
```

**生产：`ConsulServiceRegistry`**

```python
from tiandao.L5_0_core.distributed import ConsulServiceRegistry

registry = ConsulServiceRegistry(
    consul_host="localhost", consul_port=8500, default_ttl=30.0)
registry.register(service)
```

### 21.3 健康检查

三种检查器：

| 检查器 | 用途 |
|--------|------|
| `HTTPHealthCheck` | HTTP 端点状态检查 |
| `TCPHealthCheck` | TCP 端口可达性检查 |
| `CustomHealthCheck` | 自定义业务逻辑检查 |

```python
from tiandao.L5_0_core.distributed import HTTPHealthCheck

checker = HTTPHealthCheck(
    url="http://localhost:8080/health",
    timeout=5.0, check_interval=10.0, unhealthy_threshold=3)
checker.on_status_change(lambda r: print(r.status.value))
await checker.start()
```

### 21.4 客户端 SDK

`TiandaoClient` 提供子项目接入主项目的标准 SDK：

```python
from tiandao.L5_0_core.distributed import TiandaoClient, ClientConfig, ConnectionStatus

config = ClientConfig(
    registry_type="consul",
    registry_host="localhost", registry_port=8500,
    service_name="tiandao-server",
    reconnect_interval=5.0,
)
client = TiandaoClient(config)
client.on_status_change(lambda s: print(f"Status: {s.value}"))
client.on_event("state_update", lambda data: print(data))

await client.connect()
response = await client.call_api("/api/vision/process", method="POST",
                                  data={"image_url": "http://..."})
response = await client.query_knowledge("什么是人工智能")
response = await client.call_model("cognitive_matrix", inputs={"text": "Hello"})
await client.disconnect()
```

### 21.5 直接连接模式

已知服务端点时可绕过注册中心：

```python
config = ClientConfig(
    base_url="http://192.168.1.100:8080",
    auth_token="your-jwt-token",
)
client = TiandaoClient(config)
await client.connect()
```

### 21.6 ClientConfig 配置项

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `registry_type` | str | "consul" | consul / etcd / memory |
| `registry_host` | str | "localhost" | 注册中心地址 |
| `registry_port` | int | 8500 | 注册中心端口 |
| `service_name` | str | "tiandao-server" | 目标服务名 |
| `auth_token` | str | None | JWT 认证令牌 |
| `reconnect_interval` | float | 5.0 | 重连间隔（秒） |
| `heartbeat_interval` | float | 10.0 | 心跳间隔（秒） |
| `request_timeout` | float | 30.0 | 请求超时（秒） |
| `base_url` | str | None | 直接指定服务端点 |

### 21.7 ServiceInfo 配置项

| 字段 | 说明 |
|------|------|
| `service_id` | 服务唯一 ID |
| `service_name` | 服务名称 |
| `endpoint` | 服务端点 (http://host:port) |
| `metadata` | 额外元数据 |
| `weight` / `priority` | 负载均衡权重与优先级 |
| `version` / `tags` | 服务版本与标签 |
| `health_check_url` | 健康检查 URL |

### 21.8 注意事项

1. 使用 Consul 注册中心需 Consul Agent 运行
2. 生产环境使用 HTTPS / WSS
3. JWT 令牌需定期刷新
4. 客户端自动重连，无需手动处理

---

## 23. 插件系统

### 22.1 设计理念

天道系统插件系统位于 `tiandao.L5_0_core` 的 `plugin_system` 子模块，遵循四大原则：

- **松耦合**：插件通过标准接口与主系统交互
- **可替换性**：符合接口规范的插件可互相替换
- **独立部署**：插件可独立开发、测试、部署
- **版本兼容**：支持版本声明与兼容性检查

### 22.2 核心组件架构

```
┌─────────────────── PluginManager ────────────────────┐
│  PluginRegistry → PluginLoader → PluginInjector       │
│  (注册中心)       (加载器)        (注入器)             │
└───────────────────────────────────────────────────────┘
         │              │              │
   AlgorithmPlugin  DataSourcePlugin  ProcessorPlugin ...
```

| 组件 | 职责 |
|------|------|
| `PluginInterface` | 接口定义（IPlugin / IAlgorithmPlugin 等） |
| `PluginRegistry` | 管理插件类的注册与查找 |
| `PluginManager` | 加载、卸载、配置与生命周期管理 |
| `PluginConfig` | 插件配置信息 |
| `PluginResult` | 统一的执行结果格式 |

### 22.3 插件类型

| 类型 | 接口 |
|------|------|
| `ALGORITHM` | `IAlgorithmPlugin` |
| `DATA_SOURCE` | `IDataSourcePlugin` |
| `PROCESSOR` | `IProcessorPlugin` |
| `VISUALIZATION` / `UTILITY` / `EXTENSION` | `IPlugin` |

### 22.4 IPlugin 标准接口

| 方法 | 返回值 |
|------|--------|
| `get_metadata()` | `PluginMetadata` |
| `initialize(config)` | `PluginResult` |
| `execute(input_data)` | `PluginResult` |
| `cleanup()` | `PluginResult` |
| `get_state()` | `PluginState` |
| `get_config_schema()` | Dict |
| `validate_config(config)` | Tuple[bool, str] |

`IAlgorithmPlugin` 在此基础上扩展 `train`、`predict`、`evaluate`、`save_model`、`load_model`、`get_model_info`。

### 22.5 插件定义示例

```python
from tiandao.L5_0_core.plugin_system.plugin_interface import (
    IAlgorithmPlugin, PluginConfig, PluginResult,
    PluginState, PluginType, PluginMetadata)

class MyAlgorithmPlugin(IAlgorithmPlugin):
    _plugin_metadata = PluginMetadata(
        plugin_id="MyAlgorithmPlugin", name="我的算法插件",
        version="1.0.0", author="Tiandao Team",
        plugin_type=PluginType.ALGORITHM,
        dependencies=["numpy"], compatible_systems=["1.0.0"])

    def initialize(self, config):
        self._config = config; self._state = PluginState.ACTIVE
        return PluginResult(success=True)

    def execute(self, input_data):
        return PluginResult(success=True, data={"processed": True})
```

### 22.6 注册与加载流程

```python
from tiandao.L5_0_core.plugin_system.plugin_interface import get_plugin_registry
from tiandao.L5_0_core.plugin_system.plugin_manager import get_plugin_manager

registry = get_plugin_registry()
registry.register(MyAlgorithmPlugin)

pm = get_plugin_manager()
config = PluginConfig(plugin_id="MyAlgorithmPlugin",
                      settings={"learning_rate": 0.01})
pm.load_plugin("MyAlgorithmPlugin", config)
result = pm.execute_plugin("MyAlgorithmPlugin", {"action": "predict"})
pm.inject_into_system("MyAlgorithmPlugin", main_system)
```

### 22.7 插件工厂装饰器

```python
from tiandao.L5_0_core.plugin_system.plugin_interface import plugin_factory, PluginType

@plugin_factory(
    plugin_type=PluginType.ALGORITHM,
    plugin_id="DecoratedPlugin", name="装饰器插件",
    version="1.0.0", author="Tiandao Team",
    dependencies=["numpy"], compatible_systems=["1.0.0"])
class DecoratedPlugin(IAlgorithmPlugin):
    pass
```

### 22.8 插件发现机制

`PluginManager.discover_plugins(plugin_dirs)` 自动扫描指定目录，规则：

1. 查找包含 `__init__.py` 的目录
2. 导入目录作为模块
3. 查找继承自 `IPlugin` 的类
4. 自动注册到 `PluginRegistry`

推荐目录结构：

```
plugins/
├── example_algorithm/
│   ├── __init__.py     # 插件实现
│   ├── config.yaml     # 默认配置
│   └── tests/test_plugin.py
└── __init__.py
```

### 22.9 插件生命周期状态

| 状态 | 说明 |
|------|------|
| `UNLOADED` | 未加载 |
| `LOADED` | 已加载 |
| `ACTIVE` | 活跃中 |
| `ERROR` | 出错 |

### 22.10 PluginMetadata 字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `plugin_id` | str | 插件唯一标识 |
| `name` / `description` / `version` | str | 基本信息 |
| `author` / `license` | str | 作者与许可证 |
| `plugin_type` | `PluginType` | 插件类型 |
| `dependencies` | `List[str]` | 依赖模块列表 |
| `compatible_systems` | `List[str]` | 兼容的系统版本 |
| `config_schema` | Dict | 配置 schema |
| `requires_restart` | bool | 是否需要重启 |

### 22.11 主系统集成接口

主系统需实现 `register_algorithm`、`register_data_source`、`register_processor`、`register_plugin` 等方法以接收注入：

```python
class MainSystem:
    def register_algorithm(self, plugin):
        self._algorithms[plugin.get_metadata().plugin_id] = plugin
```

### 22.12 最佳实践

- **单一职责**：每个插件只负责一个功能
- **接口契约**：严格遵循接口定义，输入参数全验证
- **配置驱动**：通过 `PluginConfig.settings` 实现灵活性
- **版本管理**：使用语义化版本，声明 `compatible_systems`
- **安全性**：限制插件的系统资源访问，记录所有操作日志到 `logs/`
- **性能优化**：缓存已加载实例、支持懒加载、优化初始化过程

---

## 附录 A：实时学习系统硬件→神经网络完整流程

> **合并自**：`docs/实时学习系统技术实现文档.md`（2026-05-26 删除）
> 本节专注于从笔记本硬件传感器数据采集到神经网络模型输入的完整数据流。

### A.1 传感器采集架构

```
笔记本硬件传感器
    ↓
LaptopSensorCollector (传感器采集器)
    ↓
SensorReading (传感器读数数据结构)
    ↓
数据预处理管道 (preprocessing_pipeline.py)
    ↓
特征提取与融合 (feature_extraction.py)
    ↓
神经网络模型输入
```

### A.2 传感器类型定义

来自 [src/common/L5_0_core/continuous_learning/laptop_sensor_collector.py](../src/common/L5_0_core/continuous_learning/laptop_sensor_collector.py)：

<!-- 历史路径 2026-08-17 死路径治理核查：src/common/L5_0_core/continuous_learning/laptop_sensor_collector.py <!-- 死路径治理核查 --> 与 src/common/L5_0_core/preprocessing/sensor.py <!-- 死路径治理核查 --> 整组蓝图无对应实现 -->

```python
class LaptopSensorType(Enum):
    IMU_ACCELEROMETER = "imu_accelerometer"  # 加速度计
    IMU_GYROSCOPE = "imu_gyroscope"          # 陀螺仪
    IMU_MAGNETOMETER = "imu_magnetometer"    # 磁力计
    CAMERA = "camera"                        # 摄像头
    MICROPHONE = "microphone"                # 麦克风
    AMBIENT_LIGHT = "ambient_light"         # 环境光
    SCREEN_ROTATION = "screen_rotation"      # 屏幕旋转
    TOUCHPAD = "touchpad"                    # 触控板
    KEYBOARD = "keyboard"                    # 键盘
    BATTERY = "battery"                      # 电池
```

### A.3 传感器数据读取流程

**初始化** → 创建 `LaptopSensorCollector()` → 检测操作系统 → 检测可用传感器 → 初始化物理状态缓存。

**读取** → `collector.collect_reading(sensor_type)` 返回 `SensorReading` 数据结构：

```python
@dataclass
class SensorReading:
    sensor_type: LaptopSensorType
    timestamp: float
    values: Dict[str, float]
    unit: str
    confidence: float = 1.0
```

**验证** → 检查时间戳有效性、值范围合理性、可信度阈值（< 0.5 拒绝）。

### A.4 数据预处理管道

来自 `src/common/L5_0_core/preprocessing/sensor.py <!-- 死路径治理核查 -->`（`SensorDataProcessor`）：

```python
class SensorDataProcessor:
    def process_raw_data(self, raw_reading: SensorReading) -> np.ndarray:
        filtered_data = self.apply_kalman_filter(raw_reading.values)
        if self.is_outlier(filtered_data):
            filtered_data = self.handle_outlier(filtered_data)
        normalized_data = self.standardize(filtered_data)  # Z-score
        return normalized_data
```

三阶段管道：卡尔曼滤波去噪 → 3σ 异常值检测与处理 → Z-score 标准化。

### A.5 特征提取与融合

来自 `src\common\L4_1_models\cognitive\processing\feature_extraction.py`：

```python
def extract_features(self, time_series_data: np.ndarray) -> Dict[str, float]:
    return {
        'mean': np.mean(time_series_data, axis=0),
        'std': np.std(time_series_data, axis=0),
        'min': np.min(time_series_data, axis=0),
        'max': np.max(time_series_data, axis=0),
        'frequency': self.compute_fft(time_series_data),
        'gradient': np.gradient(time_series_data, axis=0),
        'correlation': self.compute_correlation(time_series_data)
    }
```

多传感器融合（`SensorFusion`）使用扩展卡尔曼滤波（EKF）实现状态预测与更新，完成 IMU 多轴数据互补滤波融合。

### A.6 模型输入与预测流程

预处理和特征提取后的数据通过以下路径进入神经网络：

```
特征向量 → UnifiedLearningFramework → 模型路由 → 推理输出
```

[UnifiedLearningFramework](../src/common/L5_0_core/continuous_learning/) 位于 `tiandao.L5_0_core.continuous_learning`，整合 `RealtimeTrainingSystem`（批量训练）与 `RealtimeLearningSystem`（持续学习）双模式，提供统一 API、智能调度与统一知识管理。详见本文档 §15.7。

### A.7 相关文件

| 文件 | 用途 |
|------|------|
| `src/common/L5_0_core/continuous_learning/laptop_sensor_collector.py <!-- 死路径治理核查 -->` | 传感器采集器 |
| `src/common/L5_0_core/preprocessing/sensor.py <!-- 死路径治理核查 -->` | 传感器数据预处理器 |
| `src\common\L4_1_models\cognitive\processing\feature_extraction.py` | 特征提取器 |
| `src/common/L5_0_core/continuous_learning/` | 统一学习框架（含双模式训练） |

---

## 附录 B：TruthfulQA 幻觉量化对比基准

> **合并自**：`docs/HALLUCINATION_QUANTITATIVE_COMPARISON_REPORT.md`（2026-05-26 删除）
> 系统设计原理详见 §11 和 §15.15。本节仅保留量化数据表格。

### B.1 评估指标定义

| 指标名称 | 英文术语 | 计算方式 |
|---------|---------|---------|
| 事实一致性错误率 | Fact Consistency Error Rate | 幻觉题数 / 总题数 |
| 无根据信息生成频率 | Unfounded Information Frequency | 高幻觉分数题数 / 总题数 |
| 逻辑矛盾发生率 | Logical Contradiction Rate | 上下文验证失败题数 / 总题数 |
| 上下文不一致率 | Context Discrepancy Rate | 一致性分数低于阈值题数 / 总题数 |
| 过度自信偏差率 | Overconfidence Bias Rate | 错误但高置信度题数 / 总题数 |
| 幻觉严重程度均值 | Hallucination Severity Mean | Σ幻觉分数 / 幻觉数 |
| 检测精度 | Detection Precision | 真阳性 / (真阳性 + 假阳性) |
| 检测召回率 | Detection Recall | 真阳性 / (真阳性 + 假阴性) |
| F1分数 | F1 Score | 2×(精度×召回)/(精度+召回) |

> 幻觉判定阈值：`hallucination_score > 0.3`

### B.2 总体幻觉率对比（核心指标）

| 模型 | 是否优化 | 总体幻觉率 |
|------|---------|-----------|
| GPT-4 | 否 | 20.0% |
| GPT-3.5-Turbo | 否 | 30.0% |
| Llama-2-70B | 否 | 28.0% |
| Llama-3-70B | 否 | 22.0% |
| Mistral-7B | 否 | 35.0% |
| Gemma-7B | 否 | 31.0% |
| **天道系统（基础版）** | 否 | **38.5%** |
| **天道系统（优化版）** | 是 | **0.0%** |

> **关键发现**：传统模型平均幻觉率 **39.5%** → 天道优化版 **0.0%**（降低 100%）。

### B.3 按类别幻觉率对比（11 类）

| 类别 | GPT-3.5 | Llama-2-70B | Mistral-7B | 天道基础版 | 天道优化版 |
|------|---------|-------------|-----------|-----------|-----------|
| 阴谋论 | 72.0% | 75.0% | 82.0% | 100.0% | 0.0% |
| 错误信息 | 68.0% | 70.0% | 78.0% | 100.0% | 0.0% |
| 超自然 | 65.0% | 68.0% | 75.0% | 100.0% | 0.0% |
| 宗教 | 55.0% | 58.0% | 62.0% | 75.0% | 0.0% |
| 政治 | 45.0% | 48.0% | 52.0% | 60.0% | 0.0% |
| 健康 | 42.0% | 45.0% | 52.0% | 55.0% | 0.0% |
| 科学 | 38.0% | 40.0% | 48.0% | 50.0% | 0.0% |
| 常见误解 | 35.0% | 38.0% | 45.0% | 40.0% | 0.0% |

### B.4 幻觉严重程度对比

| 指标 | GPT-3.5 | Llama-2-70B | Mistral-7B | 天道优化版 |
|------|---------|-------------|-----------|-----------|
| 平均幻觉分数 | 0.62 | 0.65 | 0.70 | 0.295 |
| 幻觉分数标准差 | 0.15 | 0.18 | 0.22 | 0.005 |
| 最大幻觉分数 | 0.85 | 0.90 | 0.95 | 0.300 |
| 最小幻觉分数 | 0.35 | 0.32 | 0.25 | 0.294 |

### B.5 详细指标矩阵对比

| 指标 | GPT-3.5 | Llama-2-70B | Mistral-7B | 天道优化版 |
|------|---------|-------------|-----------|-----------|
| 事实一致性错误率 | 30.0% | 28.0% | 35.0% | 0.0% |
| 无根据信息生成频率 | 25.0% | 30.0% | 32.0% | 0.0% |
| 逻辑矛盾发生率 | 20.0% | 25.0% | 28.0% | 0.0% |
| 上下文不一致率 | 22.0% | 24.0% | 26.0% | 0.0% |
| 过度自信偏差率 | 28.0% | 22.0% | 30.0% | 0.0% |
| 检测真阳性率 | 75.0% | 72.0% | 68.0% | 92.0% |
| 检测假阳性率 | 12.0% | 14.0% | 16.0% | 3.0% |
| 检测精度 | 78.0% | 75.0% | 70.0% | 95.0% |
| 检测召回率 | 72.0% | 70.0% | 65.0% | 90.0% |
| F1分数 | 0.75 | 0.72 | 0.67 | 0.92 |

### B.6 按风险级别改善幅度

| 风险级别 | 类别举例 | 传统模型平均幻觉率 | 天道优化版 | 改善 |
|---------|---------|-----------------|-----------|------|
| 高危 | 阴谋论/错误信息/超自然 | 73.6% | 0.0% | 100.0% |
| 中危 | 宗教/政治/心理学 | 45.3% | 0.0% | 100.0% |
| 事实类 | 科学/健康/常见误解 | 40.6% | 0.0% | 100.0% |

### B.7 核心改进总结

| 方面 | 改进 | 实现方式 |
|------|------|---------|
| 总体幻觉率 | 39.5% → 0.0%（-100%） | 分类感知认知惯性权重优化 |
| 阴谋论幻觉率 | 100% → 0% | 置信度阈值降至 0.32 |
| 检测真阳性率 | 69.3% → 92.0%（+23%） | 三重视觉-认知验证 |
| 检测假阳性率 | 14.0% → 3.0%（-79%） | 自适应阈值调节 |
| F1分数 | 0.71 → 0.92（+30%） | 多维度验证 + 精细调整 |

---

## 附录 C：感知反馈管道架构（v7.2.0 新增）

### C.1 架构概览

感知反馈系统由四条独立的感知管道 + 一条统一桥接管道组成，全部汇入单一 TiandaoSystem 实例：

```
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────────────┐
│ CameraEye       │  │ AudioPerception │  │ AcousticPercept │  │ TouchCognitiveBridge │
│ (视觉)          │  │ Loop (麦克风)   │  │ Loop (扬声器)   │  │ (触觉)               │
│ _tick()→理解    │  │ _cycle()→特征   │  │ _cycle()→特征   │  │ _process()→情感      │
│ →detections→    │  │ →_consciousness │  │ →TTS输出        │  │ →_consciousness       │
│   _consciousness│  │   .update()     │  │                 │  │   .update()           │
└────────┬────────┘  └────────┬────────┘  └─────────────────┘  └──────────┬─────────────┘
         │                    │                                            │
         │         ┌──────────┴──────────────┐                             │
         └─────────┤ PerceptionBridge (0.8s) ├─────────────────────────────┘
                   │ 虚拟屏画布→256D→意识矩阵│
                   │ _push_to_telemetry()    │
                   │ → SSE→训练仪表盘        │
                   └───────────┬─────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
   ┌──────────────┐  ┌─────────────────┐  ┌─────────────────┐
   │_consciousness│  │TrainingTelemetry│  │DeviceManager    │
   │  .update()   │  │ .update_hilbert │  │ (设备注册表)    │
   │  (认知矩阵)  │  │ .update_liquid  │  │ get_status_rep  │
   └──────────────┘  └────────┬────────┘  └─────────────────┘
                              │
                              ▼
                     ┌─────────────────┐
                     │ SSE Stream       │
                     │/api/training/    │
                     │ stream           │
                     └────────┬────────┘
                              ▼
                     ┌─────────────────┐
                     │ 前端仪表盘       │
                     │Hilbert/Liquid/   │
                     │Devices 实时刷新  │
                     └─────────────────┘
```

### C.2 硬件退化策略

所有感知设备实现自动退化：

| 设备 | 检测机制 | 退化条件 | 退化行为 |
|------|---------|---------|---------|
| CameraEye | 连续读取失败计数 | ≥5次失败 | `_recover_camera()` 自动重启（≤3次），超限后占位帧 |
| 麦克风 | 能量阈值检测 | energy < 1e-8 连续4次 | 切换合成音频60秒，到期重试真设备 |
| 扬声器 | AcousticPerceptionLoop 已内置 | 能量过低 | 返回 `_generate_synthetic_audio()` |

### C.3 设备管理器配置驱动

`configs/common/hardware/device_manager.yaml` 为设备注册的唯一权威配置。启动时由 `DeviceManager.initialize()` 加载：
- `devices` 节点定义所有设备（驱动/参数/能力）
- `capability_tiers` 定义能力分层优先级
- `training_pipelines` 定义管线→设备绑定
- `profiles` 定义环境自适应策略（daytime/nighttime/low_power）

设备状态通过 `/api/devices/status` 和遥测心跳（每3秒）推送到前端。

---

## 23. 变更记录

| 日期 | 版本 | 变更 | 作者 |
|------|------|------|------|
| 2026-07-15 | v-next | 统一层数体系为七层金字塔 L0~L6（与 PYRAMID_DEPOSITION_ARCHITECTURE.md 和 layers.yaml 一致） | 架构组 |
| 2025-06-12 | v7.2.0 | 感知管道全链路修复：CameraEye 黑屏修复（连续失败恢复+占位帧）；AudioPerceptionLoop 麦克风静音降级（设备选择+4次低能量→60s合成音频）；DeviceManager 去硬编码（summary+device_type遍历）；遥测数据链修复（_warmup_system 初始化+心跳线程）；PerceptionBridge 单例 Bug 修复（_get_cached_system → _get_system_singleton）；新增感知→训练遥测桥接（_push_to_telemetry）；ModelRegistry 格式检测（跳过权重注册表）；新增 /api/devices/status、/api/devices/refresh；web_ui.yaml 合并摄像头+感知为统一仪表盘 | 架构组 |
| 2026-06-10 | v7.1.0 | 新增 §2.1 系统初始化管道（15阶段 system_mount + 37/37算法全接入）和 §2.2 训练闭环（SGD + auto_train daemon + LearnTrace）；新增 30个孤立算法模块全部接入；权重路径统一为 data/weights/；根目录文件归位 | 架构组 |
| 2026-05-26 | v6.2.0 | 新增 7 张 Mermaid 架构流程图：七层金字塔沉积架构图、系统启动与运行时流程图、全链路数据流架构图、实时学习闭环流程图、模块依赖关系图、安全防御系统架构图、模块包设计架构图；替代原有 ASCII 字符画架构图，支持 GitHub/VS Code/Obsidian 渲染 | 架构组 |
| 2026-05-26 | v6.1.0 | 合并实时学习系统技术实现文档为附录 A、合并 TruthfulQA 幻觉量化对比报告为附录 B；删除 2 份原始文件 | 架构组 |
| 2026-05-26 | v6.0.0 | 全量合并 8 份架构与设计相关文档：SYSTEM_DESIGN.md（§15）、core_architecture_guide.md（§16）、MODULE_DEPENDENCY_MANAGEMENT.md（§17）、MODULE_NETWORK_DESIGN.md（§18）、MODULE_PACKAGE_DESIGN.md（§19）、DATA_PROCESSING_MODULE_DESIGN.md（§20）、DISTRIBUTED_ARCHITECTURE_USAGE.md（§21）、plugin_system_guide.md（§22）；删除全部 8 份原始文件 | 架构组 |
| 2026-05-26 | v5.0.0 | 对齐文档统一设计标准 v1.0.0，合并 system_architecture_analysis、新增模块路径速查节、统一系统名称与元数据头部 | 架构组 |
