# P347 Loop Transformer 自适应迭代专项方案

> **创建时间**：2026-09-20
> **关联专项**：P145（独立模块治理）、P168（长文件拆分）、P297（验证孤岛）、P344（训练推理循环策略）、P345（损失组件化）、P346（训练孤岛闭环治理）
> **核心原则**：**配置化驱动，不硬编码** — 通过 module_registry 注册组件，通过 config_router 加载配置

---

## 一、背景

### 1.1 Loop Transformer 核心思想

Loop Transformer 的本质不是"共享权重省参数"，而是把 **深度从建筑学概念变成时间变量**：

| 维度 | 传统 Transformer | Loop Transformer |
|------|-----------------|-----------------|
| 深度 | 设计时写死（12层=12层） | 运行时决定（迭代N次） |
| 容量 | 只有参数量一维 | 参数量 + 迭代次数二维 |
| 推理 | 固定计算图 | 状态反复更新，CoT 只是外显 |
| 弹性 | 模型大小决定能力 | 参数不变，能力随计算预算变 |
| 停止 | 没有停止机制 | 模型自己决定什么时候停 |

**关键洞察**：
- 小规则运行一万次，可能产生完全不同的计算行为
- 推理 = 隐藏状态的反复更新，不是文字长度
- 模型应该自己决定把多少算力花在问题上

### 1.2 天道系统的现状

现有系统已经有了部分基础设施：

| 组件 | 位置 | 现状 |
|------|------|------|
| DeepTransformerStack | `src/common/L4_1_models/transformer/variants/deep_stack.py` | 6层堆叠，已有动态深度（根据序列长度/训练步数调整活跃层数） |
| CuriosityEngine | `src/common/L4_0_engines/cognitive/curiosity/engine.py` | 好奇心驱动，已有 novelty_score / exploration_drive |
| TrainInferLoopStrategyMixin | `src/common/L4_0_engines/training/strategies/train_infer_loop_strategy.py` | P344 已有训练推理循环策略 |
| LossComponent 体系 | `src/common/L4_0_engines/training/strategies/loss_components/` | P345 已有 12 个可插拔损失组件 |
| module_registry | `configs/model/module_registry/` | 配置式组件注册体系 |
| config_router | `src/common/L3_0_base/config/config_router.py` | 配置路由加载体系 |

### 1.3 差距分析

| 能力 | 现状 | 差距 |
|------|------|------|
| 动态深度 | 根据序列长度调整层数 | ❌ 没有根据"状态收敛程度"自适应停止 |
| 停止机制 | 固定循环次数 | ❌ 没有收敛检测 / 错误吸引子检测 |
| 弹性深度 | 训练时决定层数 | ❌ 推理时不能调整迭代次数 |
| 状态迭代 | 前向一次就结束 | ❌ 没有"同一状态反复迭代"的机制 |
| 配置化 | 部分硬编码在 trainer_step.py | ❌ 应该全部通过配置驱动 |

---

## 二、目标

### 2.1 核心目标

**把 deep_transformer 的前向计算从"固定层数"升级为"自适应迭代次数"**，通过配置化实现，不硬编码到 trainer_step.py。

### 2.2 具体目标

1. **新增 LoopIterationStrategyMixin**：自适应迭代策略，通过配置启用
2. **新增 ConvergenceDetector**：收敛检测器，检测状态是否已收敛
3. **新增 ErrorAttractorDetector**：错误吸引子检测器，检测是否进入错误循环
4. **配置化**：所有参数通过 config_router 加载，不硬编码
5. **联动现有体系**：
   - 和 CuriosityEngine 联动：好奇心高 → 增加迭代次数
   - 和 LossComponent 联动：收敛时停止计算辅助损失
   - 和 DynamicDepth 联动：动态深度 + 自适应迭代双层优化

---

## 三、方案设计

### 3.1 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                    trainer_step.py（主循环）                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐  │
│  │ Acquisition  │ → │ EngineCall  │ → │ DeepTransformer │  │
│  │ Mixin        │    │ Mixin       │    │   Stack         │  │
│  └─────────────┘    └─────────────┘    └─────────────────┘  │
│                                              ↓                │
│                                    ┌─────────────────┐       │
│                                    │ LoopIteration   │       │
│                                    │ Strategy Mixin   │       │
│                                    │ （新增）         │       │
│                                    └─────────────────┘       │
│                                              ↓                │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐  │
│  │ LossMixin    │ ← │ Convergence │ ← │ State          │  │
│  │             │    │ Detector    │    │ Monitor        │  │
│  └─────────────┘    └─────────────┘    └─────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 新增组件

#### 3.2.1 LoopIterationStrategyMixin

**位置**：`src/common/L4_0_engines/training/strategies/loop_iteration_strategy.py`

**功能**：
- 包装 DeepTransformerStack 的前向计算
- 根据配置决定迭代次数
- 每次迭代后调用 ConvergenceDetector 检测是否收敛
- 收敛则停止，未收敛则继续

**接口**：
```python
class LoopIterationStrategyMixin:
    """自适应迭代策略 Mixin"""
    
    def run_loop_iteration(
        self,
        hidden: torch.Tensor,
        context_state: Optional[torch.Tensor] = None,
        max_iterations: int = 10,
        min_iterations: int = 2,
        convergence_threshold: float = 0.01,
    ) -> tuple:
        """运行自适应迭代
        
        Returns:
            (hidden, iterations_used, converged)
        """
```

#### 3.2.2 ConvergenceDetector

**位置**：`src/common/L4_0_engines/cognitive/convergence/detector.py`

**功能**：
- 检测隐藏状态是否收敛
- 方法：计算连续两次迭代的状态差，差小于阈值则收敛

**接口**：
```python
class ConvergenceDetector:
    """收敛检测器"""
    
    def __init__(self, threshold: float = 0.01, window_size: int = 3):
        self.threshold = threshold
        self.window_size = window_size
        self._history = []
    
    def is_converged(self, current_state: torch.Tensor) -> bool:
        """检测是否收敛"""
```

#### 3.2.3 ErrorAttractorDetector

**位置**：`src/common/L4_0_engines/cognitive/convergence/error_attractor.py`

**功能**：
- 检测是否进入错误吸引子（状态来回震荡）
- 方法：检测状态是否在两个值之间来回跳变

**接口**：
```python
class ErrorAttractorDetector:
    """错误吸引子检测器"""
    
    def __init__(self, oscillation_threshold: float = 0.1):
        self.oscillation_threshold = oscillation_threshold
    
    def is_in_error_attractor(self, states: list) -> bool:
        """检测是否进入错误吸引子"""
```

### 3.3 配置化设计

#### 3.3.1 配置文件

**位置**：`configs/model/training/loop_iteration.yaml`

```yaml
# P347 Loop Transformer 自适应迭代配置
loop_iteration:
  enabled: true
  
  # 迭代范围
  max_iterations: 10        # 最大迭代次数
  min_iterations: 2          # 最小迭代次数
  
  # 收敛检测
  convergence:
    enabled: true
    threshold: 0.01          # 收敛阈值（状态差小于此值则停止）
    window_size: 3           # 滑动窗口大小（连续N次都小于阈值才算收敛）
  
  # 错误吸引子检测
  error_attractor:
    enabled: true
    oscillation_threshold: 0.1  # 震荡检测阈值
  
  # 好奇心联动
  curiosity_link:
    enabled: true
    novelty_weight: 0.5      # 好奇心 novelty_score 对迭代次数的影响权重
    exploration_drive_weight: 0.3  # 探索驱动力对迭代次数的影响权重
  
  # 动态深度联动
  dynamic_depth_link:
    enabled: true
    # 自适应迭代会替代部分动态深度功能
    # 两者可以同时启用，也可以只启用一个
```

#### 3.3.2 配置路由注册

在 `configs/model/routes.yaml` 中注册：
```yaml
loop_iteration: configs/model/training/loop_iteration.yaml
```

#### 3.3.3 组件注册

在 `configs/model/module_registry/common/xxx.yaml` 中注册：
```yaml
- module_id: loop_iteration_strategy
  python_path: common.L4_0_engines.training.strategies.loop_iteration_strategy
  provides:
    - loop_iteration
  requires: []

- module_id: convergence_detector
  python_path: common.L4_0_engines.cognitive.convergence.detector
  provides:
    - convergence_detection
  requires: []

- module_id: error_attractor_detector
  python_path: common.L4_0_engines.cognitive.convergence.error_attractor
  provides:
    - error_attractor_detection
  requires: []
```

---

## 四、联动机制

### 4.1 和 CuriosityEngine 联动

```
好奇心高（novelty_score 高）
    ↓
增加迭代次数（多思考一下）
    ↓
好奇心低（novelty_score 低）
    ↓
减少迭代次数（简单问题快结束）
```

**实现方式**：
```python
# 在 LoopIterationStrategyMixin 中
if curiosity_link_enabled and self.curiosity is not None:
    novelty = getattr(cur_state, 'novelty_score', 0.0)
    exploration = getattr(cur_state, 'exploration_drive', 0.0)
    # 好奇心越高，最大迭代次数越多
    adjusted_max = int(base_max * (1 + novelty * novelty_weight + exploration * exploration_weight))
```

### 4.2 和 LossComponent 联动

```
状态已收敛
    ↓
停止计算辅助损失（节省计算）
    ↓
状态未收敛
    ↓
继续计算辅助损失
```

**实现方式**：
```python
# 在 LossMixin 中
if getattr(self, '_loop_converged', False):
    # 已收敛，只计算主损失，跳过辅助损失
    return loss_main, {'main_only': True}
```

### 4.3 和 DynamicDepth 联动

```
动态深度：根据序列长度决定层数
    +
自适应迭代：根据收敛程度决定迭代次数
    =
双层优化：浅层快速收敛，深度问题多迭代
```

**注意**：两者可以同时启用，也可以只启用一个。通过配置决定。

---

## 五、实施步骤

### 5.1 阶段一：基础设施（1-2天）

- [ ] 创建 ConvergenceDetector 组件
- [ ] 创建 ErrorAttractorDetector 组件
- [ ] 创建 LoopIterationStrategyMixin
- [ ] 注册到 module_registry
- [ ] 创建配置文件 loop_iteration.yaml
- [ ] 注册到 config_router

### 5.2 阶段二：联动集成（1-2天）

- [ ] 和 CuriosityEngine 联动
- [ ] 和 LossComponent 联动
- [ ] 和 DynamicDepth 联动
- [ ] 在 trainer_step.py 中集成（通过 Mixin，不硬编码）

### 5.3 阶段三：验证优化（1-2天）

- [ ] 单元验证：收敛检测器准确性
- [ ] 集成验证：端到端训练 10 步
- [ ] 性能验证：对比固定层数 vs 自适应迭代
- [ ] 架构审查：确认无新增 WARNING

---

## 六、验收标准

| 指标 | 要求 |
|------|------|
| 配置化 | 所有参数通过 config_router 加载，不硬编码 |
| 组件化 | 新组件注册到 module_registry |
| 不硬编码 | 不往 trainer_step.py 里加 if/else 逻辑 |
| 可关闭 | 通过配置 enabled: false 可以完全关闭 |
| 向后兼容 | 关闭时行为和原来完全一致 |
| 架构审查 | 无新增 WARNING |

---

## 七、风险与注意事项

### 7.1 风险

1. **收敛检测不准确**：可能过早停止或过晚停止
   - 缓解：设置 min_iterations，确保至少迭代N次
   
2. **错误吸引子检测误判**：正常的震荡被误判为错误吸引子
   - 缓解：配置化阈值，可调

3. **性能下降**：自适应迭代比固定层数慢
   - 缓解：设置 max_iterations 上限

### 7.2 注意事项

1. **不要硬编码**：所有逻辑通过配置驱动
2. **向后兼容**：关闭配置时行为不变
3. **渐进式启用**：先在验证模式下运行，观察效果
4. **和 P346 规则一致**：验证阶段可以独立测试，生产阶段必须接入统一引擎

---

## 八、关联文档

- P145 独立模块与训练孤岛根治方案
- P168 代码长度治理专项方案
- P297 验证孤岛闭环治理规则
- P344 训练推理循环策略
- P345 train_step 损失组件化改造专项
- P346 训练孤岛闭环治理规则
- 知乎讨论：如何评价 Loop Transformer？
