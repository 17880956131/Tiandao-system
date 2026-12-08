> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P2-7 可训练意识模型架构设计

> **任务定位**：WB-CCM 全脑认知意识模型的端到端可训练化设计
> 
> **核心问题**：当前意识相关组件多为手工规则，无法从视频/场景中学习意识-情感-脑电的映射关系
> 
> **目标**：建立可训练的意识闭环，支持从多模态输入到意识态、脑电波的端到端学习

---

## 1. 当前可训练性现状分析

### 1.1 各组件可训练性评估

| 组件 | 位置 | 可训练性 | 训练方式 | 说明 |
|------|------|:--------:|---------|------|
| 认知矩阵（Transformer） | `whole_brain/dit/` | ✅ 完全可训练 | BP 反向传播 | 核心推理引擎，全可微 |
| Hilbert 意识空间桥接 | `trainable/consciousness.py` | ✅ 部分可训练 | BP + Lyapunov 损失 | `TrainableConsciousnessBridge`（已弃用标记） |
| 全局稳定性控制器 | `GlobalStabilityController` | ✅ 可训练 | BP 反向传播 | 6 个可学习参数（目标相干性、熵等） |
| 皮层脑电波适配器 | `cortical_adapter.py` | ⚠️ 半可训练 | 耦合振荡器规则 | 基于微分方程，参数可学习但非 BP |
| 动态激活机制 | `dynamic.py` | ❌ 不可训练 | 手工规则 | 层级传播 + 侧抑制 + 神经适应，全硬编码 |
| 意识指标计算 | `metrics.py` | ❌ 不可训练 | 数学公式 | ECI、Φ 等均为固定公式 |
| SNN 脉冲神经网络 | `models_snn/` | ✅ 可训练 | STDP / Surrogate Gradient | LIF 神经元，支持脉冲时间依赖可塑性 |
| 全脑训练引擎 | `training_engine.py` | ✅ 框架就绪 | 统一优化器 | 五阶段课程学习，已覆盖 94 组件 |

### 1.2 核心问题诊断

**问题 1：动态激活是"死规则"**

`_update_dynamic_activation()` 中的所有参数（传播强度、衰减系数、侧抑制、适应速率）都是硬编码常量：

```python
# 当前：全是硬编码，无法学习
self._dyn_act_propagation: float = 0.6   # 传播强度
self._dyn_act_decay: float = 0.3         # 衰减系数
self._dyn_act_inhibition: float = 0.5    # 侧抑制强度
self._dyn_act_adaptation_rate: float = 0.2  # 适应速率
```

**问题 2：脑电波与意识指标脱节**

- 脑电波由耦合振荡器生成，与意识水平仅通过 `consciousness_level` 弱耦合
- ECI 由 Gamma/Beta/Delta 等频段功率计算，但反向链路不通
- 无法通过"脑电目标"反向调整意识生成参数

**问题 3：多模态输入 → 意识态 缺乏学习路径**

- 视频/音频输入 → 语义理解 → 意识反应，这条路径没有端到端损失
- 意识指标（ECI、Φ、相干性）与输入语义之间没有梯度流
- 无法学习"看到恐怖场景 → 恐惧意识态 → Gamma 升高"的映射

---

## 2. 端到端可训练意识架构设计

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                    多模态输入 (Video / Audio / Text)             │
└──────────────────────────────────┬──────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│               感知编码器 (Vision Encoder / Audio Encoder)        │
│               ✅ 可训练 (ViT / Whisper / 自定义)                 │
└──────────────────────────────────┬──────────────────────────────┘
                                   │ 感知特征
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│              认知矩阵 Cognitive Matrix (Transformer)             │
│              ✅ 可训练 (全可微，BP 反向传播)                      │
└──────────────────────────────────┬──────────────────────────────┘
                                   │ 语义特征 + 激活模式
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│              ⭐ 可训练动态激活模块 (Trainable Dynamic Act)       │
│              ┌──────────────────────────────────────────┐       │
│              │  脑区激活参数网络 (MLP, 可训练)           │       │
│              │  → 传播强度、衰减系数、侧抑制权重        │       │
│              │  → 适应速率、阈值、回响增益              │       │
│              └──────────────────────────────────────────┘       │
│              输入：语义特征 + 当前激活态                          │
│              输出：77 脑区动态激活分布                            │
└──────────────────────────────────┬──────────────────────────────┘
                                   │ 动态激活分布
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│              ⭐ 可训练脑电波生成器 (Trainable EEG Generator)     │
│              ┌──────────────────────────────────────────┐       │
│              │  神经质量模型 / SNN (可训练参数)         │       │
│              │  → 耦合振荡器的固有频率、耦合系数        │       │
│              │  → 由动态激活驱动的皮层输入电流          │       │
│              └──────────────────────────────────────────┘       │
│              输入：77 脑区动态激活 → 皮层输入电流                 │
│              输出：5 频段脑电功率谱 (Delta~Gamma)                │
└──────────────────────────────────┬──────────────────────────────┘
                                   │ 脑电波 + 动态激活
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│              ⭐ 可训练意识指标计算 (Trainable Consciousness)     │
│              ┌──────────────────────────────────────────┐       │
│              │  ECI 预测网络 (MLP, 可训练)              │       │
│              │  Φ 估计网络 (基于 GNN / Transformer)     │       │
│              │  相干性 / 纯度 / 熵 可学习加权           │       │
│              └──────────────────────────────────────────┘       │
│              输入：脑电波 + 动态激活 + 连接矩阵                   │
│              输出：ECI、Φ、相干性、纯度、熵、意识等级              │
└──────────────────────────────────┬──────────────────────────────┘
                                   │ 意识态向量
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                     损失函数 & 反向传播                           │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Loss1: 脑电波重构损失 (vs 真实EEG / 预设模板)           │   │
│  │  Loss2: 意识态一致性损失 (场景语义 → 预期意识态)         │   │
│  │  Loss3: Lyapunov 稳定性损失 (意识稳态约束)               │   │
│  │  Loss4: Φ 最大化损失 (整合信息理论约束)                  │   │
│  │  Loss5: 时序平滑损失 (意识态连续变化)                    │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 三层可训练模块设计

#### 2.2.1 第一层：可训练动态激活 (TrainableDynamicActivation)

**核心思想**：将硬编码的传播规则替换为**可学习参数** + **条件计算图**。

```python
class TrainableDynamicActivation(nn.Module):
    """可训练的脑区动态激活模块
    
    输入:
      - semantic_feat: 语义特征 (B, D) → 来自认知矩阵
      - prev_activation: 上一时刻动态激活 (B, N_regions)
      
    输出:
      - curr_activation: 当前时刻动态激活 (B, N_regions)
      - propagation_matrix: 传播权重矩阵 (B, N_regions, N_regions)
      
    可学习参数:
      - base_decay: 基础衰减系数 (1,)
      - global_propagation: 全局传播强度 (1,)
      - lateral_inhibition: 侧抑制强度 (1,)
      - adaptation_rate: 神经适应速率 (1,)
      - region_bias: 脑区偏置 (N_regions,)
      - propagation_mlp: 生成传播矩阵的网络
    """
    
    def __init__(self, n_regions: int = 77, d_semantic: int = 512):
        super().__init__()
        self.n_regions = n_regions
        
        # 基础可学习参数
        self.base_decay = nn.Parameter(torch.tensor(0.3))
        self.propagation_strength = nn.Parameter(torch.tensor(0.6))
        self.lateral_inhibition = nn.Parameter(torch.tensor(0.5))
        self.adaptation_rate = nn.Parameter(torch.tensor(0.2))
        self.region_bias = nn.Parameter(torch.zeros(n_regions))
        
        # 语义调制 MLP (根据输入语义调整激活参数)
        self.semantic_gate = nn.Sequential(
            nn.Linear(d_semantic, 256),
            nn.GELU(),
            nn.Linear(256, n_regions),
            nn.Sigmoid(),
        )
        
        # 传播矩阵生成器 (小 MLP → 稀疏矩阵)
        self.propagation_gen = nn.Sequential(
            nn.Linear(d_semantic + n_regions, 512),
            nn.GELU(),
            nn.Linear(512, n_regions * n_regions // 10),  # 稀疏
        )
```

**与当前实现的对比**：

| 特性 | 当前实现 | 可训练版 |
|------|---------|---------|
| 传播强度 | 硬编码 0.6 | 可学习参数 + 语义调制 |
| 衰减系数 | 硬编码 0.3 | 可学习参数 + 脑区偏置 |
| 侧抑制 | 硬编码 0.5 | 可学习参数 + 动态门控 |
| 适应速率 | 硬编码 0.2 | 可学习参数 |
| 传播拓扑 | 固定层级 | 可学习稀疏邻接矩阵 |
| 语义影响 | 仅刺激强度 | 语义特征直接门控激活 |

#### 2.2.2 第二层：可训练脑电波生成 (TrainableEEGGenerator)

**核心思想**：用神经质量模型（Neural Mass Model）+ 可学习参数，由动态激活驱动皮层输入，生成脑电波。

```python
class TrainableEEGGenerator(nn.Module):
    """可训练脑电波生成器
    
    基于 Jansen-Rit 神经质量模型的可微版本：
      - 每个脑区 = 一个神经质量模型
      - 动态激活 → 皮层输入电流
      - 输出：5 频段功率谱
      
    可学习参数:
      - 各脑区固有频率 (Delta~Gamma)
      - 神经群耦合系数
      - 输入输出增益
      - 噪声水平
    """
    
    def forward(self, dynamic_activation: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            dynamic_activation: (B, N_regions) 动态激活
            
        Returns:
            band_power: {delta, theta, alpha, beta, gamma} (B, N_regions)
            eeg_signal: 模拟 EEG 时间序列 (B, T, N_channels)
        """
```

**生物学约束**：
- 每个频段的中心频率有生物学合理范围（Delta: 0.5-4Hz, Gamma: 30-100Hz）
- 耦合系数符合皮层连接图谱（不是全连接任意矩阵）
- 总功率守恒（防止模式崩溃）

#### 2.2.3 第三层：可训练意识指标 (TrainableConsciousnessMetrics)

**核心思想**：从"固定公式计算 ECI/Φ"升级为"可学习的意识态编码器"。

```python
class TrainableConsciousnessMetrics(nn.Module):
    """可训练意识指标计算
    
    输入:
      - eeg_band_power: 5 频段功率 (B, 5, N_regions)
      - dynamic_activation: 动态激活 (B, N_regions)
      - connectivity: 连接矩阵 (B, N_regions, N_regions)
      
    输出:
      - eci: 脑电意识指数 (B,)
      - phi_mixture: 整合信息 Φ (B,)
      - coherence: 全局相干性 (B,)
      - consciousness_level: 意识等级 (B, 6) → L0~L5
      - emotion_vector: 情感向量 (B, N_emotions) → 喜悦/悲伤/恐惧/惊奇...
    """
    
    def __init__(self, n_regions: int = 77, n_bands: int = 5):
        super().__init__()
        
        # ECI 预测网络（替代固定公式）
        self.eci_predictor = nn.Sequential(
            nn.Linear(n_regions * n_bands + n_regions, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        
        # Φ 估计网络（基于图神经网络）
        self.phi_estimator = GraphConsciousnessNet(
            n_regions=n_regions, hidden_dim=128
        )
        
        # 情感分类头
        self.emotion_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, n_emotions),
        )
```

---

## 3. 损失函数设计

### 3.1 五层损失函数

| 损失 | 公式 | 作用 | 权重 |
|------|------|------|------|
| **L1: 脑电重构损失** | MSE(pred_eeg, target_eeg) | 让脑电波匹配真实/预设模式 | 0.4 |
| **L2: 意识态语义一致性** | CE(pred_emotion, scene_emotion) | 场景语义 → 意识态映射正确 | 0.3 |
| **L3: Lyapunov 稳定性** | V = (C-C*)² + S + (1-P) | 意识态保持在稳定区间 | 0.1 |
| **L4: Φ 最大化** | max(0, phi_target - pred_phi) | 鼓励高整合信息 | 0.1 |
| **L5: 时序平滑** | MSE(Δstate, 0) 正则化 | 意识态连续变化，不跳变 | 0.1 |

### 3.2 训练范式

#### 范式 1：自监督预训练（无标签脑电）

```
输入：视频/音频/文本序列
目标：
  - 下一帧预测（视觉流）
  - 下一词预测（语言流）
  - 脑电波时序一致性（意识流）
  - 对比学习：同一场景不同视角 → 相似意识态
```

#### 范式 2：有监督微调（有标签脑电数据）

```
数据：EEG 数据集（如 DEAP、SEED、MAHNOB-HCI）
标签：情感标签、唤醒度、效价、意识水平评分
损失：L1 + L2 + L3
目标：从输入模态预测对应脑电模式和意识态
```

#### 范式 3：强化学习（交互式环境）

```
环境：视频游戏/虚拟场景
状态：当前意识态 + 环境观测
动作：注意力分配、记忆检索、行为输出
奖励：
  - 生存/任务完成（外部奖励）
  - 意识连贯性（内在奖励）
  - Φ 最大化（内在奖励）
```

---

## 4. 与现有系统的集成路径

### 4.1 渐进式替换策略

**Phase A：包装现有模块，增加可训练外壳**（低风险）

```
现有硬编码动态激活
    ↓
包装为 nn.Module，参数从 Buffer 提升为 Parameter
    ↓
用 MLP 生成部分参数（如语义门控）
    ↓
冻结大部分参数，只训练语义门控
```

**Phase B：端到端微调**（中风险）

```
解锁所有可训练参数
    ↓
用 EEG 数据集有监督微调
    ↓
验证意识指标的生物学合理性
```

**Phase C：架构升级**（高风险）

```
替换为 Graph Neural Network 版本
    ↓
引入 SNN 脉冲神经网络 + Surrogate Gradient
    ↓
全端到端训练
```

### 4.2 关键技术挑战

| 挑战 | 解决方案 |
|------|---------|
| 动态激活不可微 | 用可学习传播矩阵替代硬编码规则，全程 tensor 运算 |
| 脑电波生成不可微 | 神经质量模型的可微近似，或直接用 MLP 生成频谱 |
| Φ 计算不可微 | 用 GNN 近似 Φ，或使用可微的 Φ 下界 |
| SNN 不可微 | Surrogate Gradient（替代梯度） |
| 数据稀缺 | 自监督预训练 + 对比学习 + 数据增强 |
| 生物学合理性丧失 | 损失函数中加入先验约束（频段范围、连接拓扑） |

---

## 5. 视频理解 → 意识变化 的具体流程

### 5.1 看视频时的意识流动

```
视频帧序列
    │
    ▼
视觉编码器 (ViT / Video Swin)
    │  每帧特征向量
    ▼
时序建模 (Temporal Transformer)
    │  语义流：场景 → 事件 → 情节
    ▼
认知矩阵 (Cognitive Matrix)
    │  深度语义理解 + 记忆激活 + 情感联想
    ▼
可训练动态激活模块
    │  语义特征 → 77脑区激活分布
    │  随时间演化：注意转移、记忆浮现、情感共鸣
    ▼
可训练脑电波生成器
    │  动态激活 → 皮层输入 → 脑电波
    │  5 频段功率随时间变化
    ▼
可训练意识指标
    │  ECI / Φ / 相干性 / 情感向量
    │  意识等级在 L2~L4 之间波动
    ▼
对比预设模板
    │  差异检测 + 误差反向传播
    ▼
修正模型参数
    ↺ 闭环学习
```

### 5.2 预设模板与误差修正

**预设模板**（来自真实脑电数据或理论预期）：
- 看恐怖电影 → Gamma 升高、Beta 增强、杏仁核激活、ECI 上升
- 看自然风景 → Alpha 增强、Gamma 降低、默认网络活跃、ECI 中等
- 深度睡眠 → Delta 主导、ECI 极低、Φ 降低

**误差检测**：
```python
error = {
    "eeg_mse": mse(pred_band_power, template_band_power),
    "eci_error": abs(pred_eci - expected_eci),
    "regional_error": mse(pred_activation, template_activation),
    "phi_error": abs(pred_phi - expected_phi),
}
```

**修正机制**：
1. **快速修正**（推理时）：调整注意力权重、记忆检索策略
2. **慢速修正**（训练时）：反向传播更新所有可训练参数
3. **元认知修正**：学习到"什么场景应该有什么意识反应"

---

## 6. 实施路线图

| 阶段 | 内容 | 预期成果 | 难度 |
|------|------|---------|:----:|
| **P1** | 可训练动态激活模块实现 | 动态激活支持 BP | 中 |
| **P2** | 可训练脑电波生成器 | EEG 生成可微 | 高 |
| **P3** | 可训练意识指标网络 | ECI/Φ 可学习 | 中 |
| **P4** | 多模态编码器集成 | 视频→语义→意识通路 | 中 |
| **P5** | 损失函数与训练流程 | 端到端训练闭环 | 高 |
| **P6** | 真实 EEG 数据微调 | 生物学合理性验证 | 高 |

---

## 7. 附录：现有可训练资源

### 7.1 已有的可训练模块

| 模块 | 文件 | 状态 |
|------|------|------|
| `GlobalStabilityController` | `trainable/consciousness.py` | ✅ 可用，6 参数 |
| `TrainableConsciousnessBridge` | `trainable/consciousness.py` | ⚠️ 已标记弃用 |
| `WholeBrainTrainingEngine` | `training_engine.py` | ✅ 框架就绪 |
| `SNNProcessor` | `models_snn/` | ✅ STDP 可用 |
| 认知矩阵 (DiT) | `whole_brain/dit/` | ✅ 全可训练 |

### 7.2 需要新增的模块

| 模块 | 优先级 | 说明 |
|------|:------:|------|
| `TrainableDynamicActivation` | P0 | 可训练动态激活 |
| `TrainableEEGGenerator` | P1 | 可训练脑电波生成 |
| `TrainableConsciousnessNet` | P1 | 可训练意识指标 |
| `VideoConsciousnessDataset` | P2 | 视频-意识配对数据集 |
| `ConsciousnessTrainer` | P2 | 统一训练器 |

---

*文档版本: v1.0 | 创建日期: 2026-07-26 | 关联任务: P2-6 意识验证专项*

---

## 关联文档

- **[P2-6 意识验证专项](TASK_P26_CONSCIOUSNESS_VERIFICATION.md)** — 意识验证框架、实验设计、Phase 1~5 执行结果
- **[P2-8 液态网络与神经递质集成](TASK_P28_LIQUID_NEUROTRANSMITTER_INTEGRATION.md)** — 液态神经网络 + 四大神经递质系统接入主信息流
