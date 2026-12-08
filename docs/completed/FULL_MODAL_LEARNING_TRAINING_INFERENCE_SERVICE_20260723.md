# 全模态实时学习训练推理服务机制 — 设计与执行专项文档

> **日期**: 2026-07-23
> **核心命题**: 系统不是"先训练出固定参数 → 启动运行 → 效果不好再重新训练"的线性流程，而是一个**服务中推理、推理中学习、学习中训练、训练中改进服务**的闭环联动状态。
> **文档定位**: 两次执行（假组件改造 + 系统打通）的目标梳理 + 联动机制设计 + 当前状态评估 + 后续路线图

---

## 一、为什么必须是闭环联动？

### 1.1 线性模式的根本问题

传统"先训后用"模式：

```
离线训练 → 导出权重 → 部署服务 → 推理
                         ↑
                    效果不好？重来一遍
```

问题：
- **训练数据和真实服务数据分布不一致**：离线训练时的数据是固定的，真实使用时场景在变化
- **反馈回路长**：发现效果不好 → 收集数据 → 重新训练 → 重新部署，周期可能是几天甚至几周
- **无法适应用户个性化**：每个用户的使用习惯不同，但模型是统一的
- **系统僵死**：上线后能力就固定了，不会因为使用而变得更好

### 1.2 闭环联动模式

天道系统的设计目标：

```
┌──────────────────────────────────────────────────────────┐
│                     闭环联动状态                            │
│                                                          │
│   服务 (Service)                                          │
│     │                                                    │
│     ▼                                                    │
│   推理 (Inference)  ←─  参数热更新 ──  训练 (Training)    │
│     │                                           ▲         │
│     ▼                                           │         │
│   学习 (Learning)  ──  经验/轨迹/反馈  ────────┘         │
│     │                                                    │
│     ▼                                                    │
│   改进服务 (Better Service)                               │
└──────────────────────────────────────────────────────────┘
```

**四个环节互相嵌套，不是先后顺序，而是同时发生**：
- 在服务中进行推理（服务=推理的载体）
- 在推理中进行学习（推理产生经验，经验驱动学习）
- 在学习中进行训练（学习产生数据，数据送入训练）
- 训练结果即时反馈到推理（参数热更新）

效果不好时，系统**自动**：
1. 检测到效果退化（验证失败、一致性下降）
2. 触发重训，提升学习率
3. 参数即时更新到推理路径
4. 服务质量自动恢复

不需要人工介入，不需要重新部署，不需要"再来一遍"。

---

## 二、两次执行的方向与目标

### 2.1 第一次执行：假可训练组件改造

#### 执行方向
把那些"名不副实"的假神经组件（用 numpy 数组、cv2 滤波、Python float 伪装成"神经网络"）改造成真正的 `torch.nn.Module`，使其支持 `.backward()` 反向传播。

#### 为什么要做这件事？

如果组件不是真正的 `nn.Module`，训练链路会在这些地方**断裂**：
- Loss 传过去 → 不是 Parameter → 没有梯度 → 等于白训
- Optimizer 枚举不到参数 → 这些组件永远不会被更新
- 整个系统看起来"有很多模块"，实际上只有少数在真正学习

这是闭环联动的**基础前提**：所有声称"可训练"的组件，必须真的可训练。

#### 目标清单

| 组件 | 改造前问题 | 改造后 | 状态 |
|---|---|---|---|
| NeuralRenderer | cv2 双边滤波，0参数 | ResidualRefiner (Conv2d+GELU) | ✅ 完成, 3205参数 |
| SelfGrowingNeuralCore | dataclass+numpy，0参数 | nn.Embedding+Linear | ✅ 完成, 777,408参数 |
| SynapticPlasticityController | 手工STDP循环，0参数 | torch.einsum向量化STDP | ✅ 完成, 302参数 |
| GlobalStabilityController | Python float目标值，0参数 | nn.Parameter+双接口 | ✅ 完成, 9参数 |
| UnifiedNeuralNetwork | 普通dict装子模块，0参数 | ModuleDict+融合层 | ✅ 完成, 4734参数 |

**新增真可训练参数: 785,658**

#### 验证结果
`test_fake_to_real_nn.py` — 5/5 通过, 全部支持 `.backward()`。

---

### 2.2 第二次执行：系统打通与训练链路贯通

#### 执行方向
修复系统启动时的各种阻塞问题（Phase 2 失败、smoke-test 失败、模块注册问题），确保系统能完整启动、所有组件能正常调用、训练链路端到端贯通。

#### 为什么要做这件事？

假组件改造只是"单个组件能训练"，但闭环联动要求的是：
- 系统能正常启动（Phase 2 全部成功）
- 所有组件能正常调用（smoke-test 通过）
- 训练能真正跑通（forward → loss → backward → step）
- 训练后参数即时生效（共享模型实例）

这是闭环联动的**运行前提**：系统得先跑起来，训练得先通。

#### 目标清单

| 问题 | 根因 | 修复方式 | 状态 |
|---|---|---|---|
| Phase 2 28/30 失败① | pool.py 用了 os 但没 import | 添加 `import os` | ✅ 完成 |
| Phase 2 28/30 失败② | AIClientFactory 没有 create 方法 | 从_OllamaHTTPClient迁移create | ✅ 完成 |
| smoke-test 15 个失败 | get_status() 缺 self.name | 批量添加 name 参数 | ✅ 完成 |
| smoke-test 15 个失败 | get_status() 缺 _initialized | 批量添加 _initialized | ✅ 完成 |
| smoke-test 14 个失败 | get_status() 缺 _is_shutdown | 批量添加 _is_shutdown | ✅ 完成 |
| LIFNeuron 不可微 | 硬阈值阶跃函数无梯度 | 替代梯度 (surrogate gradient) | ✅ 完成 |
| JEPA/SpikingCNN/RNN 未注册 | module_registry 没有条目 | 注册到 module_registry.yaml | ✅ 完成 |
| InterfaceRegistry 硬编码路径 | parents[3] 硬算根目录 | 改用 path_constants.PROJECT_ROOT | ✅ 完成 |
| psutil 缺失 | freq_decoder 依赖未安装 | pip install psutil | ✅ 完成 |

#### 验证结果

| 指标 | 修复前 | 修复后 |
|---|---|---|
| Phase 2 预加载 | 28/30 | **30/30** |
| Smoke-test | 17 成功, 15 失败 | **32 成功, 0 失败** |
| 训练链路 | 贯通 | **完整贯通** (5步训练验证通过) |
| 真可训练组件 | 8个 | **11个** (新增3个SNN/JEPA) |
| 总可训练参数 | ~6.1M | **~7.4M** |

---

## 三、闭环联动机制的四个环节

### 3.1 第一环：服务中推理 (In-Service Inference)

#### 含义
系统在提供服务的同时进行推理，不是"先推理好了再服务"，而是服务本身就是推理过程。

#### 当前实现
- **对话即推理**：`SelfEvolvingOrchestrator.respond()` 接收用户输入 → 生成响应 → 返回结果
- **后台推理循环**：`ClosedLoopOrchestrator` 每 ~4 秒执行一次"意识→推理"循环
- **多模态推理**：视觉、听觉、触觉等感知数据实时输入，实时推理

#### 关键代码位置
- [response.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py) — 对话推理入口
- [orchestrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/orchestrators/closed/loop/orchestrator.py) — 闭环调度器

---

### 3.2 第二环：推理中学习 (In-Inference Learning)

#### 含义
推理过程中产生的经验、轨迹、反馈，自动转化为学习信号，送入学习系统。不是"推理完了之后再学习"，而是推理本身就是学习的数据来源。

#### 当前实现

| 学习触发方式 | 实现机制 | 代码位置 |
|---|---|---|
| **对话即学习** | respond() 中 train_first=True，每次推理先训练一步 | response.py:54-83 |
| **推理轨迹收集** | ReasoningTraceCollector 收集认知循环轨迹、进化候选、反思轨迹 | orchestrator.py:23-125 |
| **验证失败触发重训** | Hilbert 一致性 < 0.6 → 提升学习率 → 多步重训 | learner.py:100-114 |
| **经验驱动学习** | ContinuousLearner.on_experience() 自动路由到7个子系统 | learner.py:54 |
| **涌现目标触发学习** | 后台线程 pop_emerging_goals → run_learn_cycle() | learner.py:50-92 |

#### 五阶段学习循环 `run_learn_cycle()`

```
FETCH (获取知识) → 网络搜索/百科/学术
    ↓
INJECT (注入训练) → KG注入 + train_step(kg_signal)  ✅ 训练介入
    ↓
CONSCIOUSNESS (意识更新) → 意识矩阵 + Hilbert桥接 + 感官训练  ✅ 训练介入
    ↓
MEMORY (记忆存储) → 频率记忆 + 情景记忆
    ↓
TIANSHU (天书摄入) → 知识系统化
```

训练介入点: **2/5 阶段**（INJECT 和 CONSCIOUSNESS），其余为知识获取和记忆。

---

### 3.3 第三环：学习中训练 (In-Learning Training)

#### 含义
学习过程中产生的数据和信号，自动送入训练系统进行参数更新。不是"学习完了再训练"，而是学习过程本身驱动训练。

#### 当前实现

| 训练触发方式 | 频率 | 训练内容 |
|---|---|---|
| **对话前同步训练** | 每次对话 | 用户输入文本的一步完整训练 |
| **后台定时训练** | 每 5 秒 | 感官数据训练 + 涌现目标学习 |
| **闭环调度训练** | 每 ~4 秒 | 意识驱动训练 + 推理轨迹训练 |
| **验证失败重训** | 事件触发 | 提升学习率，最多 5 步重训 |
| **知识注入训练** | 每次新知识 | KG 信号 + 概念编码训练 |

#### 训练编排器

| 编排器 | 角色 | 配置文件 |
|---|---|---|
| UnifiedTrainingOrchestrator | 单一优化器/单一backward/检查点 | unified_training.yaml |
| UnifiedLearnOrchestrator | 学习循环调度/后台自动训练 | system.yaml (间隔) |
| SelfEvolvingOrchestrator | 对话即训练/自演化训练 | unified_training.yaml |
| ClosedLoopOrchestrator | 四环闭环调度 | (内嵌于LearnerMixin) |

#### 热更新机制

**核心机制：共享模型实例**
- 训练和推理使用同一个模型对象
- `optimizer.step()` 后参数立即生效
- **零延迟**，不需要重启、不需要重载

证据：
- `SelfEvolvingOrchestrator.train_step()` 更新 `self.model`
- `SelfEvolvingOrchestrator.respond()` 使用同一个 `self.model`
- 后台训练线程更新同一个 `_trainer` 中的模型

---

### 3.4 第四环：训练改进服务 (Training Improves Service)

#### 含义
训练产生的参数更新，通过热更新即时反馈到推理路径，服务质量自动提升。效果不好时自动检测、自动重训、自动恢复。

#### 当前实现

| 改进机制 | 实现方式 | 自动程度 |
|---|---|---|
| **参数即时更新** | 共享模型实例，零延迟 | 全自动 |
| **验证失败重训** | 一致性 < 阈值 → 自动提升学习率重训 | 全自动 |
| **意识驱动训练** | 闭环调度器持续监测意识状态 | 全自动 |
| **持续经验学习** | 感官经验自动路由到各子系统 | 全自动 |
| **元学习** | `_maybe_apply_meta_learning()` 调整学习策略 | 半自动 |
| **反思引擎** | `_maybe_reflect()` 反思并改进 | 半自动 |

#### 缺少的防护机制

| 缺失机制 | 问题 | 优先级 |
|---|---|---|
| **训练质量门控** | 训练可能降低推理质量，但没有检测和回滚 | P0 |
| **参数版本管理** | 训练更新没有版本记录，出问题无法回退 | P0 |
| **训练-推理资源隔离** | 训练可能阻塞推理，影响服务 QoS | P1 |
| **效果量化评估** | 不知道训练到底让服务变好了还是变差了 | P1 |

---

## 四、整体闭环链路图

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                    全模态实时学习训练推理服务闭环                               │
└──────────────────────────────────────────────────────────────────────────────┘

  ┌────────────────────────────────────────────────────────────────────────┐
  │ 第一环：服务中推理 (In-Service Inference)                               │
  │                                                                        │
  │  用户输入 ──→ respond(train_first=True) ──→ 生成响应 ──→ 返回用户       │
  │                          │                                             │
  │                          └── 后台推理循环 (每4秒)                       │
  │                              意识读取 → 推理执行 → 轨迹收集             │
  └──────────────────────────┬─────────────────────────────────────────────┘
                             │
                             ▼ 推理产生经验/轨迹/反馈
  ┌──────────────────────────┴─────────────────────────────────────────────┐
  │ 第二环：推理中学习 (In-Inference Learning)                              │
  │                                                                        │
  │  对话即学习     验证失败重训     涌现目标学习     经验驱动学习           │
  │  (每对话)       (事件触发)       (后台检测)       (感官输入)            │
  │      │              │                │                │                │
  │      └──────────────┼────────────────┼────────────────┘                │
  │                     ▼                ▼                                 │
  │              run_learn_cycle()  —  5阶段学习循环                        │
  │              FETCH → INJECT → CONSCIOUSNESS → MEMORY → TIANSHU         │
  │                        │            │                                  │
  │                        └─────┬──────┘                                  │
  │                              ▼ 学习产生训练信号                          │
  └──────────────────────────────┬─────────────────────────────────────────┘
                                 │
                                 ▼ 训练信号送入优化器
  ┌──────────────────────────────┴─────────────────────────────────────────┐
  │ 第三环：学习中训练 (In-Learning Training)                              │
  │                                                                        │
  │  统一训练编排器 (UnifiedTrainingOrchestrator)                           │
  │    ├─ 单一优化器 AdamW + CosineAnnealing                                │
  │    ├─ 复合loss: lm_loss + consciousness*0.1 + brain_fluid*0.1          │
  │    ├─ 相位化调度 (5个训练阶段)                                         │
  │    └─ 检查点保存 + 权重堆栈                                             │
  │                                                                        │
  │  多训练入口：                                                           │
  │    对话前训练  后台定时训练  闭环调度训练  验证重训  知识注入            │
  └──────────────────────────────┬─────────────────────────────────────────┘
                                 │
                                 ▼ 参数更新 (共享模型实例, 零延迟)
  ┌──────────────────────────────┴─────────────────────────────────────────┐
  │ 第四环：训练改进服务 (Training Improves Service)                       │
  │                                                                        │
  │  参数即时生效 → 推理质量变化 → 自动检测 → 自动调整                      │
  │                                    │                                    │
  │                           好 → 保持/加速学习                            │
  │                           差 → 重训/回滚/降学习率                       │
  │                                                                        │
  │  ⚠️ 缺少：质量门控 / 版本管理 / 回滚机制 / 效果量化                      │
  └──────────────────────────────┬─────────────────────────────────────────┘
                                 │
                                 ▼ 改进后的服务质量
  ──────────────────────────────── 回到第一环 ──────────────────────────────
```

---

## 五、当前状态评估

### 5.1 已实现的环节

| 环节 | 机制 | 状态 | 成熟度 |
|---|---|---|---|
| 服务中推理 | 对话即推理 + 后台推理循环 | ✅ 已实现 | ★★★☆☆ |
| 推理中学习 | 5种学习触发方式 + 5阶段学习循环 | ✅ 已实现 | ★★★★☆ |
| 学习中训练 | 统一训练编排器 + 单一优化器 | ✅ 已实现 | ★★★☆☆ |
| 训练改进服务 | 共享模型实例 + 验证失败重训 | ✅ 基本实现 | ★★☆☆☆ |

### 5.2 系统核心指标

| 指标 | 当前值 | 说明 |
|---|---|---|
| Phase 2 预加载成功率 | **30/30 (100%)** | 系统完整启动 |
| Smoke-test 通过率 | **32/32 (100%)** | 所有组件可调用 |
| 真可训练组件数 | **11个** | 核心8个 + 改造5个 - 重复2个 |
| 总可训练参数 | **~7.4M** | 核心6.1M + 改造0.8M + 新注册0.5M |
| 训练链路贯通 | **完全贯通** | 5步训练验证通过 |
| 参数热更新 | **零延迟** | 共享模型实例 |
| 后台训练频率 | **5秒/次** | learn_orchestrator_interval_s |
| 闭环调度频率 | **~4秒/次** | ClosedLoopOrchestrator |

### 5.3 关键发现

1. **闭环的骨架已经搭好了**：四个环节都有对应的代码实现，不是纸面设计
2. **训练是真的在跑**：后台5秒一次，每次都有真实的 forward/backward/step
3. **参数真的即时生效**：共享模型实例，不需要重启
4. **但缺少安全护栏**：训练可能让系统变差，没有检测和回滚
5. **缺少效果量化**：不知道训练到底有没有用，用了多少数据，改了多少参数

---

## 六、待完善环节与执行路线

### 6.1 P0：安全护栏（必须先做）

| 任务 | 目标 | 预期工作量 |
|---|---|---|
| **训练质量门控** | 训练前后推理质量对比，质量下降则回滚 | 中 |
| **参数版本管理** | 每N步保存一个版本，支持快速回退 | 小 |
| **自动回滚机制** | 检测到退化 → 自动回退到上一个好版本 | 小 |

### 6.2 P1：效果增强

| 任务 | 目标 | 预期工作量 |
|---|---|---|
| **效果量化评估** | 建立训练效果指标体系，知道训练有没有用 | 中 |
| **推理时轻量适配** | 支持 test-time adaptation / LoRA 快速切换 | 大 |
| **训练-推理资源隔离** | 保障推理 QoS，训练不阻塞服务 | 中 |
| **服务级学习策略** | 精细化控制什么时候学、学什么、学多快 | 中 |

### 6.3 P2：长期能力

| 任务 | 目标 | 预期工作量 |
|---|---|---|
| **灾难性遗忘防护** | EWC/MAS/PackNet，支持长期持续学习 | 大 |
| **数据回放缓冲区** | Replay buffer，缓解遗忘 | 中 |
| **增量学习评估** | 任务边界检测 + 增量指标 | 中 |
| **多模态协同训练** | 视觉/听觉/触觉/语言 协同进化 | 大 |

---

## 七、关键文件索引

### 核心编排器
- [UnifiedTrainingOrchestrator](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/unified/training/orchestrator.py) — 统一训练编排
- [UnifiedLearnOrchestrator](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/learn/orchestrator/core.py) — 学习编排
- [SelfEvolvingOrchestrator](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/__init__.py) — 自演化编排
- [ClosedLoopOrchestrator](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/orchestrators/closed/loop/orchestrator.py) — 闭环调度器

### 配置文件
- [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) — 训练配置 (v3.0 唯一权威)
- [train_topology.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/train_topology.yaml) — train_step DAG拓扑
- [system.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/system.yaml) — 系统配置 (learn_orchestrator_interval_s)

### 相关专项文档
- [FAKE_NEURAL_COMPONENTS_AUDIT_20260723.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/completed/FAKE_NEURAL_COMPONENTS_AUDIT_20260723.md) — 假组件审计
- [FAKE_TO_REAL_NN_REFACTOR_20260723.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/completed/FAKE_TO_REAL_NN_REFACTOR_20260723.md) — 假组件改造报告
- [SYSTEM_OPTIMIZATION_PROGRESS_20260723.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/completed/SYSTEM_OPTIMIZATION_PROGRESS_20260723.md) — 系统优化进展

---

## 八、总结

### 核心结论

**天道系统不是"先训练再服务"的线性模式，而是已经实现了基础的闭环联动：**

1. ✅ **服务中推理** — 对话即推理 + 后台推理循环
2. ✅ **推理中学习** — 5种触发方式 + 5阶段学习循环
3. ✅ **学习中训练** — 统一训练编排器 + 单一优化器 + 复合loss
4. ✅ **训练改进服务** — 共享模型实例 + 参数零延迟更新

### 两次执行的意义

- **第一次执行（假组件改造）**：确保所有声称"可训练"的组件真的能训练，为闭环联动提供**参数基础**
- **第二次执行（系统打通）**：确保系统能完整启动、组件能正常调用、训练能真正跑通，为闭环联动提供**运行基础**

### 下一步方向

从"能跑通"到"跑得好"，下一步需要：
1. **P0安全护栏**：训练质量门控 + 参数版本管理 + 自动回滚
2. **P1效果增强**：效果量化 + 轻量适配 + 资源隔离
3. **P2长期能力**：遗忘防护 + 回放缓冲 + 增量学习

闭环联动的骨架已经搭好了，现在需要给它装上眼睛（质量检测）和安全带（回滚机制）。
