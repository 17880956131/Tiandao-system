# P142 AGI脚手架理论与天道项目适配分析

## 记录时间
2026-08-30

## 参考来源
知乎文章《我越来越怀疑：AGI 缺的不是新的"世界模型"，而是 Transformer之外的脚手架》
- URL: https://zhuanlan.zhihu.com/p/2074947375534171877
- 作者: F1red0g3

## 文章核心论点

### 核心判断
AGI的下一场架构战争，已经从Transformer内部转移到外部。基座模型这根"CPU"已经足够强大，真正拖后腿的是外面还没发育成熟的"操作系统"。

### 关键证据
1. **NVIDIA AVO**: Claude Opus 5接入Agent Runtime后，ARC-AGI-3通过率从30%→100%，权重未动，提升全部来自持久化记忆、环境反馈闭环、任务监督、失败恢复、长周期调度
2. **Twin项目**: 不训练神经网络世界模型，让coding agent写Python simulator，在simulator里BFS搜索，成绩从7.8→93.3
3. **核心公式**: Intelligence ≈ Base Model Capability × System Capability

### 文章8个核心观点
1. World Model是优化过程中涌现的内部能力，不天然对应某一种loss或架构
2. 对LNN/SNN等替代架构悲观，AI计算栈已围绕大矩阵乘法形成软硬件共生体系
3. 未来是Transformer家族混合（Attention + Linear Attention + SSM + MoE + MTP + multimodal encoder）
4. 能外化的计算就不要逼神经网络记住（写文件、写simulator、用辅助证明系统、调用求解器）
5. 未来AGI结构：Foundation Model(CPU) + Agent Runtime(OS) + External Computation(编译器/模拟器/数据库) + Environment Feedback
6. 验证信号强的领域进步快（代码test pass/fail、数学theorem prover、ARC环境反馈）
7. 后神经网络架构竞赛阶段：重点转向记忆、假设验证、外部工具调用、subagent管理、失败恢复、长周期工作
8. 所谓"世界模型"可能分散在Transformer的hidden state、一个python脚本、一个数据库、一个持久化记忆、一堆日志、一个搜索算法里面

---

## 对天道项目的8点参考价值

### 1. 操作系统层需要加强（最高优先级）
天道项目90%精力在全脑模型架构（神经网络内部），但Agent Runtime层（持久化记忆、环境反馈闭环、任务监督、失败恢复、长周期执行调度）相对薄弱。

脑区→系统服务映射建议：
- 海马体 → 持久化记忆系统（写文件/数据库，不只存在hidden state）
- 前额叶 → 任务规划与监督（失败检测、重试、假设修正）
- 基底神经节 → 动作选择与工具调用（能外化的计算就外化）

### 2. 世界模型可以部分外化（Twin思路）
神经网络世界模型只负责学习无法显式编程的"隐式知识"，可显式描述的部分写成Python simulator，在simulator里做规划和搜索，用真实环境反馈修正simulator（负样本机制）。

### 3. 能外化的计算就不要逼神经网络
| 功能 | 当前实现 | 建议外化方式 |
|------|---------|------------|
| 长期记忆 | 神经网络权重 | 持久化文件/向量数据库 |
| 物理模拟 | 世界模型神经网络 | 显式simulator程序 |
| 精确计算 | 神经网络推理 | 调用计算器/求解器 |
| 事实查询 | 语言模型生成 | 联网搜索/数据库查询 |
| 代码执行 | 模型生成代码 | 真正运行Python验证 |

### 4. 验证信号闭环是训练效果的关键
天道项目目前语言训练只有loss信号，缺乏强验证闭环。但具身传感器提供了天然验证通道：
- TTS输出 → STT识别 → 对比输入输出（强负样本）
- 动作执行 → 摄像头观察 → 验证动作是否达标
- 文本生成 → 执行代码 → 看运行结果

### 5. 四头Transformer可引入SSM/Linear Attention混合
引入Mamba/SSM处理长序列时序（语音、视频流），Linear Attention降低计算量，标准Attention做短程语义交互。自适应层数维度机制可扩展为"自适应架构混合"。

### 6. 天道项目的独特优势：System Capability
Base Model弱（1层四头Transformer，d_model=128），但System Capability独特：
- 22脑区统一计算图（训练+推理同一图）
- 多模态对齐（视觉+听觉+触觉+语言）
- 具身传感器闭环（3摄像头+麦克风+扬声器+触摸屏）
- 自适应算力调度（CPU/GPU/NPU异构）
- 权重热切换、量化压缩稀疏剪裁循环

按照公式 Intelligence ≈ Base Model × System Capability，应最大化System Capability。

### 7. 具身智能是Environment Feedback的最佳载体
大多数Agent系统的环境反馈是文本化的（API返回），天道项目的反馈是真实物理信号。应将具身反馈闭环作为训练的核心信号源，而非辅助。

### 8. "后神经网络架构竞赛"阶段的定位
天道项目的22脑区架构本质上在回答文章提出的关键问题：
- 怎样让模型记得更长？→ 持久化记忆+权重热切换
- 怎样自动形成验证修改假设？→ 世界模型+环境反馈
- 怎样知道什么时候调用外部工具？→ 系统层/模型层分离
- 怎样管理多个子组件？→ 22脑区编排
- 怎样让失败不结束任务？→ 需加强失败恢复机制
- 怎样让Agent工作一天/一周/一个月？→ 需长周期执行调度

---

## 核心困境：系统层与全脑模型的"鸡生蛋"问题

### 困境描述
- 系统层参考传统智能体（Agent）项目设计，本身匹配语言模型的操作方式（文本输入输出、API调用、工具选择）
- 全脑模型是多模态、多脑区、具身的，接口完全不同（传感器帧、脑区状态向量、意识空间）
- 全脑模型没训练好 → 系统层无法对接验证
- 系统层没改造 → 全脑模型无法在真实环境中训练验证
- 结果：两边都卡在"等对方先完成"的状态

### 困境本质
这不是技术问题，是**接口契约问题**。系统层和模型层之间没有定义一个稳定的、与具体实现无关的中间接口。

### 破解方案：三层适配架构

#### 第一层：模型无关的核心接口（Model-Agnostic Core Interface）
定义一个抽象接口，不依赖具体模型类型（LLM或全脑模型）：
```
输入: 感知帧(视觉/听觉/触觉) + 文本指令 + 历史状态
输出: 动作(语音/文本/运动) + 内部状态更新 + 元信息(置信度/注意力)
```
传统LLM和全脑模型都实现这个接口，系统层只依赖接口，不依赖具体实现。

#### 第二层：渐进式替换策略（Progressive Replacement）
不要等全脑模型全部完成再对接，而是：
1. 先用传统LLM实现核心接口，跑通整个系统
2. 逐个脑区替换：先替换语言区域（四头Transformer），再替换视觉区域，再替换听觉区域...
3. 每个脑区替换后，系统层接口不变，只是内部实现从LLM切换为全脑模型组件
4. 最终全部替换完成时，系统层已经验证过无数次

#### 第三层：全脑模型MVP（Minimum Viable Brain）
不要追求22脑区全部完成再对接，先做最小可用版本：
- 语言区域（四头Transformer）+ 感知编码器（视觉/听觉）+ 动作解码器（TTS/文本）
- 这三个区域形成闭环：感知→语言→动作→感知验证
- 能对接系统层核心接口，能产生实际效果
- 其余脑区（意识空间、世界模型、记忆等）作为"插件"逐步加入

### 具体落地步骤

#### 阶段1：定义接口（1-2天）
- 定义`CognitiveModelInterface`抽象基类
- 传统LLM实现这个接口（包装现有Ollama/API调用）
- 全脑模型实现这个接口（包装现有WholeBrainTrainingEngine推理路径）
- 系统层改为依赖接口，不依赖具体类

#### 阶段2：LLM跑通系统（已有基础）
- 用传统LLM跑通系统层的Agent Runtime（记忆、工具、反馈闭环）
- 验证系统层本身的设计是否合理
- 记录系统层对模型的所有期望（输入格式、输出格式、状态管理）

#### 阶段3：全脑MVP对接（核心突破）
- 实现全脑模型的最小推理路径：感知帧→语言区域→动作输出
- 实现`CognitiveModelInterface`接口
- 替换系统层中的LLM实现，验证全脑MVP能否在系统层中运行
- 此时系统层已经被LLM验证过，全脑MVP只需要证明"能替代LLM的位置"

#### 阶段4：逐脑区扩展
- 加入视觉区域（替换感知编码器）
- 加入听觉区域（替换语音处理）
- 加入记忆区域（替换系统层的外部记忆）
- 加入意识空间/世界模型（替换系统层的规划逻辑）
- 每加入一个脑区，系统层接口不变，内部能力增强

### 关键原则
1. **接口先行**：先定义稳定接口，再做实现，避免"等对方完成"
2. **双向验证**：系统层用LLM验证设计合理性，全脑模型用系统层验证训练效果
3. **最小闭环**：先做感知→语言→动作的最小闭环，能产生实际效果再扩展
4. **可替换性**：每个脑区都可以独立替换为LLM或神经网络，便于AB对比
5. **渐进式**：不要追求"全部完成再对接"，每一步都要有可验证的产出

---

## 与项目现有机制的对齐

### 已有的正确方向
- 系统层/模型层分离设计（模型不直接拥有硬件，通过系统层调用）
- 自适应算力探测与权重热切换（OS层调度器）
- 统一计算图（训练+推理同一图）
- 多模态对齐机制
- 具身传感器接入

### 需要加强的方向
- 模型无关的抽象接口定义
- 渐进式替换的工程实现
- 全脑MVP的最小闭环验证
- Agent Runtime层（持久化记忆、失败恢复、长周期调度）
- 具身反馈闭环作为训练核心信号

## 下一步行动建议
1. 定义`CognitiveModelInterface`抽象基类 ✅ 已完成
2. 用传统LLM实现该接口，跑通系统层核心流程 ✅ 已完成
3. 实现全脑MVP的推理路径，实现该接口 ✅ 已完成
4. 替换验证，确认全脑MVP能在系统层中运行 ✅ 已完成
5. 逐脑区扩展，每次扩展后验证系统层兼容性（进行中）

---

## 实现成果（2026-08-30）

### 新增文件

| 文件 | 职责 |
|------|------|
| `src/common/L3_0_base/models_cognitive/cognitive_model_interface.py` | CognitiveModelInterface抽象基类 + CognitiveModelRegistry注册表 |
| `src/common/L3_0_base/models_cognitive/brain_soul_adapter.py` | BrainSoul适配器（包装全脑模型实现接口） |
| `src/common/L3_0_base/models_cognitive/llm_adapter.py` | LLM适配器（包装OllamaBridge实现接口） |
| `src/common/L3_0_base/models_cognitive/system_model_bridge.py` | 系统层模型桥接（热切换+降级策略） |

### 接口设计

**CognitiveModelInterface** 核心方法：
- `initialize(config)` → 初始化模型
- `is_ready()` → 检查就绪状态
- `think(perception)` → 一次认知推理（标准输入输出格式）
- `learn(data)` → 一次学习更新
- `get_state()/set_state()` → 状态持久化
- `shutdown()` → 释放资源
- `get_capabilities()` → 能力声明（模型类型/支持模态/延迟等）

**标准输入格式**（perception字典）：
```python
{
    "text": str,           # 文本指令
    "vision": np.ndarray,  # 视觉帧 (H,W,3)
    "audio": np.ndarray,   # 音频帧 (N,)
    "touch": np.ndarray,   # 触觉帧
    "context": Dict,       # 上下文/历史状态
}
```

**标准输出格式**（动作字典）：
```python
{
    "text": str,          # 文本回复
    "speech": str,        # 待TTS的语音文本
    "action": Dict,       # 动作指令
    "confidence": float,  # 整体置信度
    "attention": Dict,    # 注意力分布
    "state": Dict,        # 内部状态快照
    "error": str,         # 错误信息
}
```

### 适配器实现

**BrainSoulAdapter**：
- 包装现有BrainSoul单例
- `initialize()` → `brain_soul.awaken(mode=...)`
- `think(perception)` → `brain_soul.think(percept)`，标准化输出
- `learn(data)` → `brain_soul.learn(data)`
- 能力声明：22脑区、支持视觉/听觉/触觉/在线学习、有意识空间和世界模型

**LLMAdapter**：
- 包装现有OllamaBridge单例
- `think(perception)` → 感知帧转文本提示 → `ollama_bridge.chat()`
- 维护简单对话历史模拟上下文
- `learn()` → 返回"不支持在线学习"（LLM权重固定）
- 能力声明：纯文本、不支持多模态、不支持在线学习

**SystemModelBridge**：
- 系统层唯一入口，不直接依赖具体模型
- 启动时注册所有适配器，按降级链加载首选模型
- 支持运行时热切换：`bridge.switch_model("brain"|"llm")`
- 自动降级：当前模型失败时切换到备选
- 系统层调用方式：`bridge.think(perception)`

### 验证结果

#### 接口和适配器验证
- 接口导入：成功
- LLM适配器导入：成功
- BrainSoul适配器导入：成功
- 注册表注册：成功（llm + brain）
- 能力声明：正确区分（llm: 纯文本/无在线学习；brain: 22脑区/多模态/在线学习）
- 热切换：成功（llm ↔ brain）

#### LLM适配器实际推理
- 初始化：成功（2.6秒）
- 纯文本推理：成功（59秒，返回正确回复）
- 带感知帧推理：成功（30秒，正确识别视觉/音频输入）
- 状态管理：成功（history_length=4）
- learn：正确返回"不支持在线学习"

#### BrainSoul适配器实际推理
- 初始化：成功（全脑模型加载，awake=True, mode=rest_default）
- 能力声明：正确（22脑区、支持视觉/听觉/触觉/在线学习）
- 推理：成功（53-61秒，返回state: self_model/consciousness/emotion）
- text为空：预期（全脑语言能力还在训练中）
- 状态管理：成功

#### SystemModelBridge全链路验证
- 桥接初始化：成功（首选LLM）
- LLM推理：成功
- 热切换到全脑：成功（107.6秒，全脑模型加载）
- 全脑推理：成功（53.71秒，返回state）
- 切回LLM：成功
- 整个链路无崩溃，降级机制就绪

### 破解"鸡生蛋"困境的核心机制

1. **接口先行**：系统层只依赖CognitiveModelInterface，不依赖具体实现
2. **双向验证**：
   - 用LLM跑通系统层，验证Agent Runtime设计合理性
   - 用系统层验证全脑模型，确认推理路径能产生实际效果
3. **渐进式替换**：不需要等全脑模型全部完成，MVP先对接，逐脑区扩展
4. **热切换+降级**：运行时可在LLM和全脑之间切换，全脑模型不稳定时自动降级到LLM

### 对系统层的改造建议（下一步）

当前SystemOrchestrator直接持有`self._brain_soul`并调用`self._brain_soul.think(percept)`。建议改造为：

```python
# 改造前（直接依赖具体类）
self._brain_soul = BrainSoul.get_instance()
result = self._brain_soul.think(percept)

# 改造后（依赖接口，可热切换）
from common.L3_0_base.models_cognitive.system_model_bridge import SystemModelBridge
self._model_bridge = SystemModelBridge.get_instance()
self._model_bridge.initialize(preferred_model="brain")  # 或 "llm"
result = self._model_bridge.think(percept)
```

改造后系统层获得的能力：
- 配置驱动选择模型（yaml配置preferred_model）
- 运行时热切换（无需重启）
- 自动降级（全脑模型失败时用LLM兜底）
- AB对比测试（同一系统层，切换模型对比效果）

### 系统层改造已完成（2026-08-30）

**改造文件**：
| 文件 | 修改内容 |
|------|---------|
| `system_orchestrator.py` | `__init__`添加`_model_bridge`声明；`run_forever`优先使用`_model_bridge.think()`，回退到原`_brain_soul.think()` |
| `system_orchestrator_phases.py` | BrainSoul初始化后，初始化`SystemModelBridge`（首选brain，降级链brain→llm） |

**改造原则**：保持向后兼容
- `_model_bridge`初始化失败时为None，`run_forever`自动回退到原`_brain_soul`直接调用
- 不改变现有系统层的其他逻辑，仅替换模型调用入口
- 通过配置可选择`preferred_model`（brain/llm）

**改造后验证结果**：
| 验证项 | 结果 |
|--------|------|
| SystemOrchestrator导入 | ✅ 成功 |
| SystemModelBridge初始化（LLM模式） | ✅ 成功 |
| LLM推理（通过桥接） | ✅ 成功 |
| 热切换 LLM→全脑 | ✅ 成功（99秒，全脑加载） |
| 全脑推理（通过桥接） | ✅ 成功（57.83秒，返回state） |
| 热切换 全脑→LLM | ✅ 成功 |
| 可用模型列表 | ✅ brain(whole_brain) + llm(llm) |

**系统层现在获得的能力**：
1. 模型无关：系统层不再直接依赖BrainSoul具体类
2. 热切换：运行时可在LLM和全脑之间切换，无需重启
3. 自动降级：全脑模型不稳定时自动切到LLM兜底
4. 向后兼容：_model_bridge不可用时回退到原_brain_soul
5. AB对比：同一系统层，切换模型对比效果

## 关联文档
- P140_数据源根因修复与间歇性失败诊断.md
- P141_全脑训练引擎遗留问题优化.md
- 系统层架构设计文档
- 全脑模型22脑区架构文档
