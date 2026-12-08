# 认知权重世代叠加机制（Cognitive Weight Generational Stack）

> 生成日期: 2026-07-14
> 设计目标: 多代训练权重不覆盖、迭代加载、形成认知一致性损失
> 核心思想: 不同世代的权重在 Hilbert 认知空间中形成"叠加态"，世代差异 = 认知梯度

---

## 一、问题背景

### 1.1 传统权重训练的局限

```
传统训练模式（覆盖式）：
  第1代权重 W₀ → 训练 → W₁ → 训练 → W₂ → ... → Wₙ
  问题：
    - 前代知识完全覆盖，无法追溯
    - 不同阶段学到的东西"是什么无法对照
    - 认知漂移（Catastrophic Forgetting）：学了新的忘了旧的
    - 没有"认知梯度"的概念
```

### 1.2 认知世代叠加设想

```
世代叠加模式（叠加式）：
  第1代 W₁（基础认知：苹果是青色的）
  第2代 W₂（现实校准：物理环境数据）
  第3代 W₃（自监督：模型自搜索结果）

  在 Hilbert 空间中：
    W_total = α₁·W₁ + α₂·W₂ + α₃·W₃ + 干涉项
  
  世代差 = 认知梯度：
    ∇Cognitive = W₃ - W₂  （第3代相对于第2代的认知变化）
    ∇Cognitive = W₂ - W₁  （第2代相对于第1代的认知变化）
```

### 1.3 这种现象的名称

在不同领域有不同的名称：

| 领域 | 名称 | 含义 |
|:----|:-----|:-----|
| 神经科学 | 记忆巩固/再巩固 | 新记忆与旧记忆的相互作用 |
| 机器学习 | 持续学习/终身学习 | 不遗忘地学习新任务 |
| 统计学习 | 弹性权重巩固 (EWC) | 保护重要权重不被覆盖 |
| 集成学习 | 模型汤 (Model Soups) | 多个模型权重加权平均 |
| 认知科学 | 认知不一致效应 | 新旧认知冲突产生的学习信号 |
| 量子认知 | 叠加态/干涉 | 多权重向量在 Hilbert 空间的叠加 |

**本项目命名**：**认知权重世代叠加（Cognitive Weight Generational Stack, CWGS）**

---

## 二、核心设计

### 2.1 世代权重堆栈（CognitiveWeightStack）

```
数据结构：
  CognitiveWeightStack = {
    generations: [
      { generation: 1, weights: state_dict, phase: "foundation",
        timestamp: "...", loss: 0.5, alpha: 0.3 },
      { generation: 2, weights: state_dict, phase: "reality_calibration",
        timestamp: "...", loss: 0.3, alpha: 0.4 },
      { generation: 3, weights: state_dict, phase: "self_supervised",
        timestamp: "...", loss: 0.2, alpha: 0.3 },
    ],
    current_generation: 3,
    stack_size: 5,  # 最大保留世代数
  }
```

### 2.2 认知一致性损失（CognitiveConsistencyLoss）

三种损失维度：

```python
Loss_total = λ₁·L_output + λ₂·L_consistency + λ₃·L_diversity

其中：
  L_output = 任务损失（交叉熵、MSE等）
  L_consistency = 世代输出一致性损失（当前输出与历史输出的 KL 散度）
  L_diversity = 世代多样性损失（鼓励不同世代权重有差异，但不过度）
```

### 2.3 Hilbert 空间中的认知梯度

```
在 Hilbert 意识空间中：
  认知梯度 = 第 N 代权重在 Hilbert 空间中的投影差
  
  ∇_cog = ||ψ₃⟩ - ||ψ₂⟩
  
  认知梯度的模 = 认知变化强度
  认知梯度的方向 = 认知演化方向
```

---

## 三、系统架构

### 3.1 模块组成

| 模块 | 位置 | 功能 |
|:----|:-----|:-----|
| CognitiveWeightStack | L2_0_tools/modeling/weights/ | 多代权重堆栈管理 |
| CognitiveConsistencyLoss | L2_0_tools/modeling/losses/ | 认知一致性损失计算 |
| WeightRegistry 扩展 | L2_0_tools/modeling/weights/ | 多代权重注册与迭代加载 |
| 训练引擎集成 | L4_0_engines/training/whole_brain/ | 世代叠加训练模式 |

### 3.2 文件结构

```
src/common/
├── L2_0_tools/modeling/weights/
│   ├── cognitive_stack.py      # CognitiveWeightStack
│   └── weight_registry.py  # 扩展多代支持
├── L2_0_tools/modeling/losses/
│   └── cognitive_consistency.py  # 认知一致性损失
└── L4_0_engines/training/whole_brain/
    └── training_engine.py  # 集成世代叠加模式
```

---

## 四、核心算法

### 4.1 世代权重叠加算法

```python
def blend_generations(stack, method="weighted_sum"):
    """多代权重叠加
    
    支持多种叠加策略：
      - weighted_sum: 加权平均（默认）
      - exponential: 指数衰减（越新的权重越大）
      - ensemble: 集成（输出层投票）
      - hilbert: Hilbert 空间叠加（考虑干涉项）
    """
    if method == "weighted_sum":
        result = {}
        total_alpha = sum(g["alpha"] for g in stack.generations)
        for gen in stack.generations:
            alpha = gen["alpha"] / total_alpha
            for name, param in gen["weights"].items():
                if name not in result:
                    result[name] = param * alpha
                else:
                    result[name] += param * alpha
        return result
```

### 4.2 认知一致性损失算法

```python
class CognitiveConsistencyLoss:
    """认知一致性损失
    
    计算：
      1. 输出一致性：当前输出与历史输出的 KL 散度
      2. 参数一致性：权重参数与历史权重的 L2 距离（EWC思想）
      3. Hilbert 投影一致性：在 Hilbert 空间中投影的余弦相似度
    """
    
    def forward(self, current_output, history_outputs, 
                current_weights, history_weights):
        loss_output = kl_divergence(current_output, history_outputs[-1])
        loss_weight = elastic_weight_consolidation(current_weights, history_weights)
        loss_hilbert = hilbert_projection_divergence(...)
        return λ₁·loss_output + λ₂·loss_weight + λ₃·loss_hilbert
```

### 4.3 迭代加载策略

```
迭代加载流程：
  1. 加载第 1 代权重（基础认知）
     ↓
  2. 计算第 1 代在 Hilbert 空间的投影 ψ₁
     ↓
  3. 加载第 2 代权重（现实校准）
     ↓
  4. 计算认知梯度 ∇₁₂ = ψ₂ - ψ₁
     ↓
  5. 加载第 3 代权重（自监督）
     ↓
  6. 计算认知梯度 ∇₂₃ = ψ₃ - ψ₂
     ↓
  7. 叠加三代权重，注入模型
```

---

## 五、配置规范

### 5.1 weight_registry.yaml 扩展

```yaml
models:
  self_assembling_model:
    # ... 现有配置 ...
    
    # 新增：世代叠加配置
    generational_stack:
      enabled: true
      max_generations: 5
      blend_method: "weighted_sum"  # weighted_sum / exponential / ensemble / hilbert
      alpha_decay: 0.8  # 指数衰减系数
      consistency_loss_weight: 0.1  # 认知一致性损失权重
      
      # 世代记录（自动生成）
      generations:
        - generation: 1
          phase: "foundation"
          file: "self_assembling_model_g1.safetensors"
          loss: 0.5
          alpha: 0.3
        - generation: 2
          phase: "reality_calibration"
          file: "self_assembling_model_g2.safetensors"
          loss: 0.3
          alpha: 0.4
```

### 5.2 目录结构

```
data/weights/
  self_assembling_model_latest.safetensors  # 当前最佳（兼容旧路径
  generations/
    self_assembling_model_g1.safetensors     # 第1代
    self_assembling_model_g2.safetensors     # 第2代
    self_assembling_model_g3.safetensors     # 第3代
    manifest.json                            # 世代索引
```

---

## 六、验证标准

修复/验证标准：

1. ✅ 多代权重能正确加载到堆栈
2. ✅ 认知一致性损失可计算且梯度可回传
3. ✅ 世代叠加输出正确
4. ✅ Hilbert 空间投影可计算
5. ✅ 训练引擎支持世代叠加模式
6. ✅ 权重注册表支持世代记录自动管理

---

## 七、变更记录

| 时间 | 任务 | 状态 | 说明 |
|:----:|------|:----:|------|
| 2026-07-14 | 设计文档 | ✅ | 完成设计文档 |
| 2026-07-14 | CognitiveWeightStack | ✅ | 完成，4种叠加策略+认知梯度+Hilbert投影 |
| 2026-07-14 | CognitiveConsistencyLoss | ✅ | 完成，3种损失维度+Fisher信息估计 |
| 2026-07-14 | WeightRegistry 扩展 | ✅ | 完成，世代记录+堆栈加载 |
| 2026-07-14 | 训练引擎集成 | ✅ | 完成，4个世代训练接口 |
| 2026-07-14 | 验证测试 | ✅ | 8/8 PASSED |

---

## 八、实现文件清单

| 文件 | 说明 |
|:-----|:-----|
| [cognitive_stack.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/cognitive_stack.py) | CognitiveWeightStack 多代权重堆栈 |
| [cognitive_consistency.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/losses/cognitive_consistency.py) | CognitiveConsistencyLoss 认知一致性损失 |
| [weight_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/weight_registry.py) | WeightRegistry 世代配置扩展 |
| [training_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/training/whole_brain/training_engine.py) | WholeBrainTrainingEngine 世代集成 |

---

## 九、核心概念回应用户设想

### 用户的三个世代设想

```
第1代 W₁（基础认知：苹果是青色的）
  ↓
第2代 W₂（现实校准：物理环境数据）
  ↓
第3代 W₃（自监督：模型自搜索结果）
```

### 系统中的对应实现

| 用户设想 | 系统实现 | 位置 |
|:--------|:---------|:-----|
| 多代权重不覆盖 | `CognitiveWeightStack` 堆栈管理 | cognitive_stack.py |
| 世代差异 = 认知梯度 | `cognitive_gradient()` + `gradient_norm()` | cognitive_stack.py |
| 认知空间变化 | `project_to_hilbert()` + `hilbert_overlap()` | cognitive_stack.py |
| 新旧认知对照 | `CognitiveConsistencyLoss` 三损失维度 | cognitive_consistency.py |
| 防止灾难性遗忘 | EWC 弹性权重巩固 | cognitive_consistency.py |
| 迭代加载 | `iter_load()` 生成器 | cognitive_stack.py |

### 关于"这种变化叫什么"

在本系统中，我们称之为 **"认知梯度（Cognitive Gradient）"**。

在 Hilbert 空间中：
- **认知梯度向量**：∇_cog = |ψₙ⟩ - |ψₙ₋₁⟩
- **认知变化强度**：‖∇_cog‖（梯度范数）
- **认知演化方向**：cos(∇ₙ, ∇ₙ₋₁)（梯度方向余弦）

对应学术领域：
- 机器学习 → 持续学习 / 终身学习 / EWC
- 神经科学 → 记忆巩固 / 突触可塑性
- 认知科学 → 认知不一致性效应
- 量子认知 → 叠加态 / 干涉
