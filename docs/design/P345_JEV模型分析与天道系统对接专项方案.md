# P345_JEV模型分析与天道系统对接专项方案

> **创建时间**：2026-09-19
> **状态**：设计完成，已落地
> **关联项目**：天道系统全脑认知意识矩阵模型

---

## 一、背景

### 1.1 为什么要分析 JEV 模型？

2026年9月15日，TypeSafe AI 发布了 Jev 模型，这是第一个 System One 模型。它不是传统的聊天模型，而是一个**决策模型**。

这个模型在发布后 24 小时内就成为了 Vercel AI Gateway 历史上采用最快的模型，被近 13% 的付费团队使用。

本专项旨在分析 JEV 模型的设计理念，并找出天道系统中可以对接联动的相关设计。

---

## 二、JEV 模型核心分析

### 2.1 JEV 是什么？

**Jev 是 TypeSafe AI 推出的第一个 System One 模型！**

它不是传统的聊天模型，而是一个**决策模型**！

### 2.2 JEV 的核心特点

| 特点 | 说明 |
|---|---|
| **System One** | 快速、直觉式的决策（借用 Daniel Kahneman 的 System 1 / System 2 概念） |
| **并行回答多个问题** | 一次调用可以并行回答多个结构化问题 |
| **类型安全** | 返回的是带类型的值，不是需要解析的文本 |
| **校准的置信度** | 每个答案都带有置信度 |
| **快速** | 延迟 70-500ms |
| **便宜** | $0.042/百万输入 token，输出免费 |

### 2.3 JEV 的应用场景

1. **浏览器插件**：过滤不想看的内容
2. **软件内部的决策**：代码需要做判断的地方
3. **Computer/Browser 相关的自动化**

### 2.4 与传统 LLM 的区别

| 项目 | 传统 LLM | Jev |
|---|---|---|
| 输出 | 生成文本，需要解析 | 直接返回结构化的决策结果 |
| 决策方式 | 串行生成 | 并行回答多个问题 |
| 置信度 | 没有 | 每个答案都带有置信度 |
| 速度 | 慢（秒级） | 快（70-500ms） |
| 用途 | 聊天、写作 | 软件内部的决策 |

---

## 三、对天道系统的参考价值

### 3.1 天道系统可以参考的地方

| 参考点 | JEV 的做法 | 天道系统的现状 | 可以怎么做 |
|---|---|---|---|
| **System One / System Two 的区分** | 快速直觉决策 vs 慢速推理决策 | 有，但不明确 | 明确区分快速决策和慢速推理 |
| **并行决策** | 一次调用并行回答多个问题 | 多个脑区独立计算 | 统一并行决策接口 |
| **类型安全的输出** | 返回结构化的决策结果 | 输出格式不统一 | 统一决策结果格式 |
| **置信度校准** | 每个答案都带有置信度 | 没有置信度 | 每个决策都带置信度 |
| **快速决策** | 70-500ms | 慢 | 优化快速决策路径 |

### 3.2 具体可以参考的设计

#### 3.2.1 System One / System Two 的区分

- **System One（快速）**：直觉式、快速、低功耗的决策
- **System Two（慢速）**：推理式、慢速、高功耗的决策

**天道系统可以怎么做？**
- 简单的感知决策走 System One
- 复杂的推理决策走 System Two

#### 3.2.2 并行决策

- JEV 一次调用并行回答多个结构化问题
- 天道系统可以怎么做？
- 多个脑区的决策可以并行执行
- 然后统一汇总

#### 3.2.3 类型安全的输出

- JEV 返回的是带类型的值，不是需要解析的文本
- 天道系统可以怎么做？
- 统一决策结果格式：`{决策类型: str, 决策值: Any, 置信度: float}`

#### 3.2.4 置信度校准

- JEV 每个答案都带有置信度
- 天道系统可以怎么做？
- 每个脑区的决策都带置信度
- 然后根据置信度加权汇总

---

## 四、当前项目中可以对接联动的设计

### 4.1 拆算结果

经过对项目源代码和配置文件的搜索和分析，当前项目中已经有很多可以对接联动的设计：

#### 4.1.1 置信度校准（已有，需统一）

**已有设计：**
- ✅ 认知策略基类：`confidence` 字段
- ✅ 知识引擎：`confidence` 字段
- ✅ 语言编码器：`confidence` 字段
- ✅ 知识图谱篡改检测器：`decay_confidence` 字段
- ✅ 知识图谱优化器：`confidence` 字段
- ✅ `DecisionResult` 类：`confidence` 和 `confidence_scores` 字段

**现状：**
- ❌ 置信度分散在各个模块中
- ✅ `DecisionResult` 类已经有统一的置信度字段

**对接方案：**
- 让各个模块都使用 `DecisionResult` 类的置信度字段
- 统一置信度的格式和含义

#### 4.1.2 并行决策（已有，需统一接口）

**已有设计：**
- ✅ 多源门控（`multi_source_gate`）
- ✅ 多源注意力（`multi_source_attention`）
- ✅ 策略引擎
- ✅ 四头模型
- ✅ 多模态变体

**现状：**
- ✅ 已经有多源门控和并行计算的设计
- ❌ 但还没有统一的并行决策接口

**对接方案：**
- 统一并行决策接口
- 让多个脑区的决策可以并行执行
- 然后统一汇总

#### 4.1.3 类型安全的输出（已有，需推广）

**已有设计：**
- ✅ `DecisionResult` 类（`src/common/L1_0_definitions/types/decision_types.py`）
- ✅ 决策层（`src/common/L3_0_base/models_cognitive/decision/layer.py`）
- ✅ 认知决策类型（`src/common/L4_1_models/cognitive/types/decision.py`）
- ✅ 意识网关（`src/common/L4_1_models/cognitive/consciousness_gateway/gateway.py`）
- ✅ 意图解析器（`src/common/L4_1_models/cognitive/intent/parser.py`）

**现状：**
- ✅ 已经有统一的决策结果格式
- ❌ 但使用范围还不大，只有 6 个文件使用了 `DecisionResult` 类

**对接方案：**
- 推广 `DecisionResult` 类的使用
- 让所有脑区的决策都使用统一的格式

#### 4.1.4 System One / System Two 的区分（缺失，需新增）

**已有设计：**
- ❌ 几乎没有 System One / System Two 的设计

**现状：**
- ❌ 缺失，需要新增

**对接方案：**
- ✅ 已在 `DecisionResult` 类中新增 `system_type` 字段
- ✅ 已在 `consciousness_decision.yaml` 配置文件中新增 `system_type` 配置
- 接下来需要在代码中实现 System One / System Two 的区分逻辑

### 4.2 总结

| 参考点 | 当前项目的现状 | 状态 | 对接方案 |
|---|---|---|---|
| **置信度校准** | 已有，但分散 | ✅ 已有，需统一 | 让各个模块都使用 `DecisionResult` 类的置信度字段 |
| **并行决策** | 多源门控、多源注意力等 | ✅ 已有，需统一接口 | 统一并行决策接口 |
| **类型安全的输出** | `DecisionResult` 类等 | ✅ 已有，需推广 | 推广 `DecisionResult` 类的使用 |
| **System One / System Two 的区分** | 几乎没有 | ❌ 缺失，需新增 | 已新增 `system_type` 字段，接下来需实现区分逻辑 |

---

## 五、落地计划

### 5.1 优先级

| 优先级 | 内容 | 说明 |
|---|---|---|
| P0 | 统一决策结果格式 | 统一所有脑区的决策输出格式 |
| P1 | 置信度校准 | 每个决策都带置信度 |
| P2 | System One / System Two 区分 | 明确区分快速决策和慢速推理 |
| P3 | 并行决策 | 统一并行决策接口 |

### 5.2 实施步骤

1. 先统一决策结果格式
2. 然后添加置信度
3. 然后区分快速决策和慢速推理
4. 最后实现并行决策

---

## 六、参考资料

1. [Jev is the fastest-adopted model in AI Gateway history - Vercel](https://vercel.com/blog/ai-gateway-jev-model-launch)
2. [What Is Jev? TypeSafe AI's System One Model, Explained - Eigent AI](https://www.eigent.ai/blog/typesafe-ai-jev-system-one-models)
3. [Jev by TypeSafe AI: Fast Parallel Decision-Making Model - SingleApi](https://www.singleapi.net/2026/09/18/jev-by-typesafe-ai-fast-parallel-decision-making-model/)
4. [A deep dive into Jev, TypeSafe's System One model - Flavio Copes](https://flaviocopes.com/jev/)
5. [OpenJev brings open-weight decision models to browser - AICrier](https://aicrier.com/post/5iiwnlzdxelgm4wvd61w)
