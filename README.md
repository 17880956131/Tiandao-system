---
license: CC BY-NC
application_domain:
  - Technology
  - 大模型
  - Multi-Modal
  - Agents
  - Cognitive Architecture
  - Whole Brain Model
technical_domain:
  - Pre-Training
  - Fine-Tuning
  - Knowledge Distillation
  - Multi-Modal
  - Reinforcement Learning
  - Long Context
  - Agents
  - Knowledge QA
  - Dialogue System
  - Speech Recognition
  - Speech Synthesis
  - Image Understanding
  - Video Understanding
  - OCR Recognition
  - Text Creation
  - Knowledge Graph
  - Emotion Recognition
organization_source:
  - Tiandao-System
---

# 天道系统 (Tiandao System)

> **当前版本**: 8.9.0 (governance-complete) — 详见 [VERSION.md](VERSION.md)
> **架构权威**: [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 22 脑区 / 129 组件全脑认知意识模型
> **入口规则**: [.trae/rules/AGENT_RULES.md](.trae/rules/AGENT_RULES.md) — AI 智能体进入项目的唯一入口

## 系统命名与定位（正式定义）

> 本块为系统命名与定位的正式口径：品牌名与本质名并存；事实层与愿景层分列，现状判定以可观测证据为准，禁止用结论代替证据。

### 本质名（全称）

- 中文：边缘端分层多模态全脑训练与推理系统
- 英文：Edge-Native Layered Multimodal Whole-Brain Training & Inference System

### 品牌名与本质名

**天道系统（Tiandao）**——一个运行在内存受限边缘设备上的分层多模态全脑训练与推理系统。

### 事实层定位

分层多模态全脑智能体系统，具备感知—学习—决策—执行闭环。“数字生命”是长期演进方向（愿景层），不是当前状态；现状判定以可观测证据为准，禁止用结论代替证据。

### 当前真实作用

本地/边缘多模态智能中枢：本地多源感知、本地训练推理、设备/进程/内存监控、PyQt5 管理台、自研全脑架构验证载体。

### 意识上传与流式承载（假说 / 长期愿景）

沿用 TASK_P23 口径：**模拟意识 ≠ 拥有意识**，**功能同构 ≠ 体验同一**。BCI 脑机接口、意识序列化/反序列化、跨平台意识传输、意识-身体映射均**未实现**；意识上传/流式承载属于假说与长期愿景，不是当前能力。工程路线以可测认知能力清单为准。

> **溯源**：作者 AI 代理（受 OrganizeAgent 调度）；生成日期 2026-11-19；工具来源 Read/Grep + 人工确认口径落档（TASK_P23 口径见 `docs/archive/tasks_completed/TASK_P23_CONSCIOUSNESS_ARCHITECTURE.md` §5.4 与 L3 意识上传接口表）；AI 代理标识：本块由 AI 生成，模型版本不对外编造，不标注具体模型名。

## 五层分层架构 (v8.9.0)

`
 Layer │ 定位              │ 设计意图
═══════╪═══════════════════╪══════════════════════════════════
  L1   │ 基础层（原子资源）  │ 枚举·类型·常量·纯数据——原子级复用单元
  L2   │ 工具层（原子操作）  │ 通用无状态函数——操作L1类型的原子工具
  L3   │ 基类层（抽象模具）  │ BaseModule 骨架·协议·生命周期——新功能 继承而非重写
  L4   │ 模块层（具体铸件）  │ 继承L3基类，组合L1+L2——具体功能实现
  L5   │ 应用层（系统装配）  │ 系统入口·Orchestrate 全部下层
`

### 分层核心原则

**底层越厚 → 可复用的原子越多 → 上层扩展时减少重复实现。**

| Layer | 厚度的本质 | 为上层提供什么 |
|:-----:|-----------|---------------|
| L1+L2 | **导出原子类型和工具** | 新功能直接 from common.L1_0_definitions import XXX，无需重新定义 |
| L3 | **导出抽象模具** | 新功能 class NewFeature(BaseModule)，继承即得生命周期/日志/序列化 |
| L4 | **导出具体实现** | 同类功能组合已有铸件，不重写代码 |
| L5 | **薄装配层** | 只做 Orchestrate，不写业务逻辑 |

> **设计目标**：当需要新增一个功能模块时，开发者应能通过 **组合已有 L1/L2 原子 + 继承已有 L3 基类** 来完成，而非从零造轮子或复制粘贴。

### 三才四层架构（魂魄体分离）

| 层 | 中文 | 路径 | 定位 |
|----|------|------|------|
| 魂 | 全脑认知意识模型 | `src/whole_brain/` | 22脑区129组件的WB-CCM，认知主体 |
| 魄 | 天道系统 | `src/systems/tiandao/` | 主认知系统，调度运行对外服务 |
| 体 | 硬件层 | 硬件抽象 | 感官输入输出 |
| 共享 | 通用基类 | `src/common/` | L1-L5 通用原子、工具、基类、组件 |

> **依赖方向**: 子系统 → systems/tiandao → whole_brain → common （whole_brain 不依赖 tiandao）

---

## 项目文档导航

| 类型 | 文档 | 用途 |
|------|------|------|
| 入口规则 | [.trae/rules/AGENT_RULES.md](.trae/rules/AGENT_RULES.md) | AI 智能体进入项目的唯一入口 |
| 主模型权威 | [docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) | 22脑区129组件 WB-CCM 架构规范 |
| 沉积架构 | [docs/design/PYRAMID_DEPOSITION_ARCHITECTURE.md](docs/design/PYRAMID_DEPOSITION_ARCHITECTURE.md) | 目录结构与命名规范 |
| 文档清单 | [docs/design/DOC_VALIDITY_CHECKLIST.md](docs/design/DOC_VALIDITY_CHECKLIST.md) | 文档有效性检查清单 |
| 版本信息 | [VERSION.md](VERSION.md) | 系统版本号唯一权威来源 |
| 变更记录 | [CHANGELOG.md](CHANGELOG.md) | 版本变更历史 |

## 许可协议

CC BY-NC（详见 frontmatter）