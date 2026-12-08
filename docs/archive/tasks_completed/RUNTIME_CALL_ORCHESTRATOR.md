> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 运行时调用引擎 — 配置驱动全脑训练架构重构

> **版本**: v1.0
> **日期**: 2026-07-18
> **状态**: 🚧 实施中
> **目标**: 解决配置驱动架构"只实例化、不调用"的根因，实现真正的配置驱动全脑训练

---

## 一、问题根因

### 1.1 现状：三套机制，三道断裂

系统目前有三套模块管理机制，但**全部止步于实例化**：

| 机制 | 职责 | 是否做运行时调用 |
|------|------|:---------------:|
| **注册 (Registry)** | 权重文件路径、SHA256、世代信息 | ❌ 不 |
| **配置 (Config)** | 组件 class + init_kwargs + enabled + priority | ❌ 不 |
| **接线 (Wiring)** | 动态 import + 实例化 + setattr | ❌ 不（只有 bootstrap 类规则生效） |

**运行时调用编排——决定"第 N 步训练时调用哪个模块的哪个方法、传什么参数"——完全由 `train_step` 硬编码。**

### 1.2 具体断裂点

1. **37/52 组件空转**：wiring rules 实例化了 52 个组件，train_step 只调用了 15 个
2. **50+ 僵尸规则**：wiring_rules.yaml 中 100+ 条规则，只有 52 条 bootstrap_initiator 规则被执行
3. **意识桥接断连**：`TrainableConsciousnessBridge` 有 10+ 个核心方法，train_step 只调用了 2 个 MLP 预测头
4. **认知矩阵断连**：`ConsciousCognitiveMatrix.update()` 从未被 train_step 调用
5. **世界模型空转**：调用了不存在的方法名，永远走 except，只是加个概念标签
6. **TTS/语音合成断连**：3 个 TTS 模块没有一个接入训练

### 1.3 为什么会这样

渐进式架构腐化：
1. 早期：所有模块硬编码在 bootstrap.py 里
2. 中期：为了"整洁"，把实例化抽到了 wiring_rules.yaml
3. 然后：大家觉得 wiring rules 形式不错，开始往里加各种数据流/训练/协议/检索规则
4. 但：没人写运行时执行引擎去消费这些规则
5. 结果：wiring rules 越来越丰富，实际运行的还是手写的 train_step

---

## 二、架构设计

### 2.1 总体目标

实现 **"配置定义调用序列，引擎执行调用序列"** 的完整配置驱动闭环：

```
配置 (wiring_rules / unified_training.yaml)
    │  定义: 模块 + 实例化参数 + 调用点 + 调用方法 + 调用条件
    ▼
接线引擎 (BootstrapWiringAdapter)
    │  执行: import + 实例化 + 挂载
    ▼
注册 (WeightRegistry / TrainerRegistry)
    │  记录: 权重路径 / 优化器分组
    ▼
运行时调用引擎 (RuntimeCallOrchestrator)  ← 新增
    │  执行: 按阶段/步骤读取配置，决定调用哪些模块的哪些方法
    ▼
train_step  ← 从手写改为驱动式
```

### 2.2 调用语义规范

在 wiring rules / component config 中新增以下字段：

```yaml
call_spec:
  call_site: forward_pre         # 调用点: forward_pre / forward_post / loss_pre / loss_post / aux_pre / aux_post
  call_method: inject_vision_features  # 调用的方法名
  call_args:                       # 参数映射 (state dict key → 方法参数名)
    - sensory_context: vis_feat    # state["sensory_context"] → 方法的 vis_feat 参数
  call_condition:                  # 调用条件
    interval: 1                    # 每 N 步调用一次（1 = 每步都调）
    phase: [perception_projection] # 只在这些阶段调用（空 = 所有阶段）
    requires: [vision_encoder]     # 依赖的模块必须存在
  priority: 100                    # 同 call_site 内的执行顺序
  output_to_state: true            # 是否把返回值写回 state
  output_key: consciousness_state  # 写回 state 的 key
```

### 2.3 调用点定义

`train_step` 划分为 6 个标准调用点：

| 调用点 | 时机 | 典型用途 |
|--------|------|---------|
| `sensor_acquire` | 训练步最开始 | 传感器数据采集 |
| `encode_pre` | model forward 之前 | 视觉/听觉/触觉编码，意识桥接注入 |
| `forward_core` | 核心前向传播 | model.lm_forward, deep_transformer |
| `cognitive_post` | forward 之后，loss 之前 | 认知矩阵更新，世界模型预测 |
| `loss_compute` | 损失计算 | 各损失项汇总 |
| `aux_post` | loss backward 之前 | 辅助任务、梦境探索、概念投影 |

### 2.4 RuntimeCallOrchestrator 接口

```python
class RuntimeCallOrchestrator:
    def __init__(self, wiring_rules: dict, extension_modules: dict, config: dict):
        ...

    def execute_stage(self, stage: str, state: dict) -> dict:
        """执行指定调用点的所有模块调用。

        Args:
            stage: 调用点名称 (sensor_acquire / encode_pre / forward_core / ...)
            state: 运行时状态字典，包含所有可传递的数据

        Returns:
            更新后的 state 字典
        """
        ...
```

---

## 三、实施计划

### 阶段 1: 基础设施

| 任务 | 优先级 | 状态 |
|------|:------:|:----:|
| 定义调用语义规范 | P0 | ⏳ 待执行 |
| 实现 RuntimeCallOrchestrator 核心 | P0 | ⏳ 待执行 |
| 定义 6 个标准调用点 | P0 | ⏳ 待执行 |

### 阶段 2: 接入现有模块（从硬编码迁移）

| 任务 | 优先级 | 状态 |
|------|:------:|:----:|
| 给 15 个已硬编码调用的模块补 call_spec 配置 | P0 | ⏳ 待执行 |
| 在 train_step 中用 execute_stage 替代硬编码 | P0 | ⏳ 待执行 |
| 验证行为完全等价（无回归） | P0 | ⏳ 待执行 |

### 阶段 3: 修复断裂连接

| 任务 | 优先级 | 状态 |
|------|:------:|:----:|
| 意识桥接: inject_vision / inject_audio / compute_hilbert_state 接入 | P0 | ⏳ 待执行 |
| 意识桥接: consciousness_modulation 反馈给 model | P0 | ⏳ 待执行 |
| 认知矩阵: ConsciousCognitiveMatrix.update 接入训练 | P1 | ⏳ 待执行 |
| 世界模型: 真正调用 predict（修复方法名） | P1 | ⏳ 待执行 |
| lm_forward: 修复 consciousness_state 被丢弃的 bug | P0 | ⏳ 待执行 |

### 阶段 4: 激活僵尸模块

| 任务 | 优先级 | 状态 |
|------|:------:|:----:|
| TTS / 语音合成接入 | P2 | ⏳ 待执行 |
| 触觉编码器接入主通路 | P2 | ⏳ 待执行 |
| 参数扩散机制（语言→其他脑区） | P1 | ⏳ 待执行 |
| 跨模态生成（text→audio, text→image） | P2 | ⏳ 待执行 |

### 阶段 5: 验证

| 任务 | 优先级 | 状态 |
|------|:------:|:----:|
| 各脑区参数变化率 > 5%（之前只有语言区） | P0 | ⏳ 待执行 |
| 意识桥接损失（consciousness_loss）改善 | P0 | ⏳ 待执行 |
| 世界模型 surprise loss 有意义 | P1 | ⏳ 待执行 |
| 全脑训练总参数量占比 > 80% | P0 | ⏳ 待执行 |

---

## 四、预期效果

### 4.1 修复前 vs 修复后

| 指标 | 修复前 | 修复后（目标） |
|------|:-----:|:------------:|
| 实例化组件数 | 52 | 52 |
| 实际调用组件数 | 15 | 40+ |
| 空转组件占比 | 71% | <23% |
| 参与训练参数占比 | ~65%（主要语言区） | >85% |
| 意识桥接方法调用数 | 2/12+ | 10/12+ |
| 认知矩阵 | 未调用 | 每步调用 |
| 世界模型 | 空转 | 真正预测 |
| train_step 硬编码行数 | ~400 行 | ~80 行（主要是引擎调用） |

### 4.2 长期收益

1. **新模块零代码接入**：在 wiring_rules.yaml 里加一条规则就行，不用改 train_step
2. **阶段/条件配置化**：哪个模块在哪个阶段、什么频率调用，全在配置里
3. **可验证性**：配置即文档，能直接看出每个模块在训练中的角色
4. **减少腐化**：不会再出现"加了模块但忘了接调用"的情况

---

## 五、风险与挑战

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| 重构 train_step 引入回归 | 训练结果变化 | 先做等价迁移（行为完全一致），再加新调用 |
| 模块接口不统一（方法名/参数各不同） | 调用映射复杂 | call_args 做参数映射，不要求统一接口 |
| 状态字典膨胀（什么都往 state 里塞） | 性能下降 | state 只传必要的 tensor，引用不复制 |
| 配置量增加（每个模块都要写 call_spec） | 维护成本高 | 提供合理默认值，大部分模块只需要改 2-3 个字段 |
