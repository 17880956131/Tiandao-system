# 具身执行系统 (Embodied Execution System)

## 📖 概述

具身执行系统是天道系统的一个核心模块，它模拟了认知系统如何通过循环迭代、持续反馈的方式与环境交互来完成任务，就像人类操控软件一样。

## 🎯 核心思想

### 直接生成 vs 具身执行

| 特性 | 直接生成 | 具身执行 |
|------|---------|---------|
| 过程 | 一次性完成 | 循环迭代 |
| 反馈 | 无 | 每步都有 |
| 修正 | 无法修正 | 持续修正 |
| 控制 | 黑盒 | 白盒可控 |
| 结果 | 不可控 | 可微调 |
| 本质 | 生成 | 具身执行 |

### 反馈循环

```
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│  执行   │ ──> │  观察   │ ──> │  评估   │ ──> │  决策   │
└─────────┘     └─────────┘     └─────────┘     └─────────┘
     ^                                               │
     └───────────────────────────────────────────────┘
```

## 🏗️ 系统架构

### 核心组件

```
EmbodiedExecutionSystem
├── Environment (环境抽象)
│   └── DrawingEnvironment (画图环境)
├── Evaluator (评估器抽象)
│   └── DrawingEvaluator (画图评估器)
├── DecisionMaker (决策者抽象)
│   └── HeuristicDecisionMaker (启发式决策者)
└── FeedbackLoop (反馈循环)
```

### 类设计

#### Action (动作)
```python
class ActionType(Enum):
    MOVE = "move"           # 移动
    DRAW = "draw"           # 绘制
    COLOR = "color"         # 选择颜色
    ERASE = "erase"         # 擦除
    WAIT = "wait"           # 等待
    FINISH = "finish"       # 完成
    ADJUST = "adjust"       # 调整
```

#### Observation (观察)
- `state`: 当前状态
- `features`: 提取的特征
- `metadata`: 元数据

#### Evaluation (评估)
- `gap`: 与目标的差距 (0.0 = 完美)
- `strengths`: 优点
- `weaknesses`: 缺点
- `suggestions`: 建议

## 🚀 快速开始

### 基本使用

```python
from tiandao.L4_1_models.cognitive import (
    EmbodiedExecutionSystem,
    DrawingEnvironment,
    FeedbackLoop,
    Action,
    ActionType,
    HeuristicDecisionMaker,
    DrawingEvaluator
)
import numpy as np

# 创建目标图像
target = np.zeros((128, 128, 3), dtype=np.uint8)
# ... 绘制你的目标 ...

# 方法1: 使用完整系统
system = EmbodiedExecutionSystem()
result = system.execute_task(target)

# 方法2: 手动组装组件
env = DrawingEnvironment(128, 128)
evaluator = DrawingEvaluator()
decision_maker = HeuristicDecisionMaker()
loop = FeedbackLoop(env, evaluator, decision_maker, max_steps=100)
result = loop.run(target)
```

### 编程控制环境

```python
# 创建环境
env = DrawingEnvironment(128, 128)
observation = env.reset()

# 执行动作序列
program = [
    Action(ActionType.COLOR, {'color': 'red'}),
    Action(ActionType.MOVE, {'x': 64, 'y': 64}),
    Action(ActionType.DRAW, {'x': 64, 'y': 64, 'size': 10}),
]

for action in program:
    observation = env.execute(action)

# 获取最终状态
final_state = env.get_state()
```

## 📊 核心概念

### 1. 环境 (Environment)

环境是认知系统与之交互的外部世界。

**职责**:
- 提供状态观察
- 执行动作
- 管理状态转换

**内置实现**:
- `DrawingEnvironment`: 简化的画图软件

### 2. 评估器 (Evaluator)

评估器判断当前状态与目标的差距。

**职责**:
- 计算差距值
- 分析优缺点
- 提供改进建议

**内置实现**:
- `DrawingEvaluator`: 评估画布与目标图像的差异

### 3. 决策者 (DecisionMaker)

决策者根据观察和评估决定下一步动作。

**职责**:
- 选择下一步动作
- 平衡探索与利用

**内置实现**:
- `HeuristicDecisionMaker`: 基于规则的启发式决策

### 4. 反馈循环 (FeedbackLoop)

反馈循环将所有组件整合在一起。

**职责**:
- 协调各组件交互
- 管理执行流程
- 记录历史轨迹

## 🎨 示例项目

### 1. 基本画图任务

见 `examples/embodied_execution_demo.py`

### 2. 详细执行过程

见 `examples/embodied_execution_final_demo.py`

## 🔧 扩展指南

### 创建自定义环境

```python
from tiandao.L4_1_models.cognitive import Environment, Observation, Action

class MyEnvironment(Environment):
    def reset(self) -> Observation:
        # 初始化环境
        pass
    
    def execute(self, action: Action) -> Observation:
        # 执行动作
        pass
    
    def get_state(self):
        # 返回当前状态
        pass
```

### 创建自定义评估器

```python
from tiandao.L4_1_models.cognitive import Evaluator, Observation, Evaluation

class MyEvaluator(Evaluator):
    def evaluate(self, observation: Observation, target) -> Evaluation:
        # 评估当前状态
        gap = calculate_gap(observation.state, target)
        strengths = find_strengths(observation)
        weaknesses = find_weaknesses(observation)
        suggestions = make_suggestions(weaknesses)
        
        return Evaluation(
            gap=gap,
            strengths=strengths,
            weaknesses=weaknesses,
            suggestions=suggestions
        )
```

### 创建自定义决策者

```python
from tiandao.L4_1_models.cognitive import DecisionMaker, Observation, Evaluation, Action

class MyDecisionMaker(DecisionMaker):
    def decide(self, observation: Observation, evaluation: Evaluation, target) -> Action:
        # 根据观察和评估决策
        if evaluation.gap < 0.05:
            return Action(ActionType.FINISH)
        
        # 你的决策逻辑
        return Action(ActionType.DRAW, {...})
```

## 💡 设计理念

### 为什么具身执行很重要？

1. **透明性**: 每一步都可以观察和理解
2. **可控性**: 可以在任何时刻干预
3. **学习机会**: 每一步的反馈都能用来改进
4. **容错性**: 可以随时修正错误
5. **可解释性**: 决策过程是明确的

### 与认知系统的集成

具身执行系统可以与天道系统的其他模块无缝集成：
- 使用轻量级认知系统提取特征
- 与SNN系统集成决策过程
- 通过知识图谱存储经验

## 📈 性能特征

- **处理速度**: 取决于环境复杂度，通常很快
- **内存占用**: 轻量级设计
- **可扩展性**: 模块化设计易于扩展
- **灵活性**: 支持各种环境和任务

## 🎯 适用场景

1. **教育与研究**: 理解认知过程
2. **机器人控制**: 物理具身交互
3. **软件自动化**: 模拟人类操作软件
4. **游戏AI**: 游戏角色控制
5. **测试与验证**: 交互式测试系统

## 🤝 贡献指南

欢迎贡献！你可以：
1. 新增环境实现
2. 改进评估器
3. 设计更好的决策者
4. 添加更多示例

## 📚 相关文档

- [轻量级认知系统](./LIGHTWEIGHT_COGNITIVE_SYSTEM.md)
- [认知矩阵统一入口](./COGNITIVE_MATRIX_UNIFIED.md)
- [SNN系统](../SNN_README.md)

## 📄 许可证

MIT License

---

**这才是真正的认知系统应该工作的方式！** 🧠✨

通过与环境的持续交互，不断观察、评估、决策、执行，最终达到目标。这个过程本身就是学习和成长。
