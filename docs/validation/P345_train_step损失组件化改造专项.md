# P345 train_step 损失组件化改造专项

> 项目：天道系统 P145 治理 · train_step 配置化子项
> 目标：将 trainer_step.py 中 2342 行硬编码损失逻辑（M2-M12）组件化、配置化
> 日期：2026-09-19

---

## 一、现状分析

### 1.1 文件定位

| 项 | 值 |
|----|-----|
| 文件 | `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer_step.py` |
| 总行数 | 2500+ |
| 核心方法 | `train_step`（行 23-2365，**2342行**） |
| 当前角色 | 降级回退路径（正式路径已被 run_unified_step 接管） |

### 1.2 train_step 内部结构

| 段落 | 行范围 | 内容 | 行数 |
|------|--------|------|------|
| 引擎调度 | 30-44 | run_unified_step 接管检查 | 15 |
| 初始化/频率控制 | 46-221 | 扩展模块独立频率控制 | 176 |
| 多模态数据采集 | 222-356 | 传感器池获取视觉/音频/触觉 | 135 |
| 编码预处理 | 357-386 | sensor_acquire → encode_pre | 30 |
| 主前向传播 | 387-1185 | 全脑认知信息流（BrainSoul.think） | 799 |
| 辅助损失(早期) | 1186-1439 | hilbert/multimodal_feat/audio_encoded/snn/jepa | 254 |
| **M3 多模态损失** | 1440-1558 | vision_recon/audio_recon/cross_align | 119 |
| **M4 感知重建** | 1559-1580 | sensory_encoder/decoder 自重建 | 22 |
| **M5 SNN梯度桥** | 1581-1621 | pulse_encoder + spiking_models | 41 |
| **M6 触觉重建** | 1622-1650 | TouchEncoder | 29 |
| **M7 记忆可塑性** | 1651-1668 | 海马体 + 工作记忆 | 18 |
| **M9 注意力蒸馏** | 1669-1897 | 语言→感知注意力模式迁移 | 229 |
| **M8 正则化** | 1898-1930 | 神经递质/脑区组件 | 33 |
| **M10 记忆序列蒸馏** | 1931-2002 | 语言→海马体 | 72 |
| **M11 意识门控正则化** | 2003-2036 | 意识调制门控 | 34 |
| **M12 知识图谱自演化** | 2037-2249 | 概念提取 + 知识一致性 | 213 |
| backward+后处理 | 2250-2365 | loss_compute/aux_post | 116 |

### 1.3 现有配置化程度

| 层面 | 配置化程度 | 说明 |
|------|-----------|------|
| 模块参与训练 | ✅ 已配置 | `train_topology.yaml` DAG 拓扑 |
| 损失权重 | ✅ 已配置 | `unified_training.yaml` loss_weights / phase_weights |
| 阶段切换 | ✅ 已配置 | PhaseConfig.steps_per_epoch |
| 优化器/调度器 | ✅ 已配置 | OptimizerConfig / SchedulerConfig |
| **损失计算逻辑** | ❌ 硬编码 | M2-M12 每个损失怎么算都写死在代码里 |

---

## 二、设计方案

### 2.1 LossComponent 基类接口

```python
class LossComponent:
    """损失组件基类：每个辅助损失实现 compute() 接口"""

    name: str = "base"  # 组件名（对应配置 key）

    def __init__(self, weight: float = 0.0, enabled: bool = True):
        self.weight = weight
        self.enabled = enabled

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        """计算损失，返回 None 表示本组件本步不参与"""
        raise NotImplementedError

    def get_weight(self, phase: str = "") -> float:
        """获取当前阶段的损失权重（支持阶段覆盖）"""
        return self.weight
```

### 2.2 LossContext 上下文对象

```python
@dataclass
class LossContext:
    """损失计算上下文：封装所有损失组件共享的输入"""
    # 主链输出
    hidden: Optional[torch.Tensor]       # 语言模型 hidden state
    loss_total: torch.Tensor             # 当前累计损失
    # 多模态输入
    sensory_context: Optional[torch.Tensor]  # 视觉输入
    audio_context: Optional[torch.Tensor]   # 音频输入
    tactile_context: Optional[Any]          # 触觉输入
    # 模型引用
    model: Any                           # 主模型（含 layers 字典）
    # 阶段信息
    current_phase: str                   # 当前训练阶段
    should_compute_aux: bool             # 是否计算辅助损失
    # 扩展模块
    extension_modules: Dict[str, Any]    # 扩展模块字典
    trainable_parts: list                # 可训练部件列表
```

### 2.3 组件注册与调度

```python
# 配置文件示例：configs/training/loss_components.yaml
loss_components:
  vision_recon:
    enabled: true
    weight: 0.1
    class: "common.L4_0_engines.training.losses.VisionReconLoss"
  audio_recon:
    enabled: true
    weight: 0.1
    class: "common.L4_0_engines.training.losses.AudioReconLoss"
  attention_distill:
    enabled: true
    weight: 0.05
    class: "common.L4_0_engines.training.losses.AttentionDistillLoss"
  # ...
```

```python
# train_step 中的调度逻辑（目标形态）
loss_ctx = LossContext(
    hidden=hidden,
    loss_total=loss_total,
    sensory_context=self._sensory_context,
    audio_context=self._audio_context,
    model=self.model,
    current_phase=getattr(self, '_current_phase', ''),
    should_compute_aux=should_compute_aux,
    extension_modules=getattr(self, '_extension_modules', {}),
    trainable_parts=getattr(self, '_trainable_parts', []),
)

for component in self._loss_components:
    if not component.enabled:
        continue
    loss_val = component.compute(loss_ctx)
    if loss_val is not None and loss_val.requires_grad:
        loss_ctx.loss_total = loss_ctx.loss_total + component.get_weight(loss_ctx.current_phase) * loss_val
```

### 2.4 改造收益

| 指标 | 改造前 | 改造后 |
|------|--------|--------|
| train_step 行数 | 2342 | ~800（减少66%） |
| 损失计算逻辑 | 硬编码散落 | 独立组件，可单独测试 |
| 配置化程度 | 权重配置化，逻辑硬编码 | 权重+开关都配置化 |
| 新增损失 | 改 train_step 主文件 | 新增组件文件+配置注册 |

---

## 三、落地计划

### 第一批：简单重建类损失（3个）

| 组件名 | 对应原代码 | 复杂度 | 优先级 |
|--------|-----------|--------|--------|
| VisionReconLoss | M3 视觉重建损失 | 低（20行） | P0 |
| AudioReconLoss | M3 音频重建损失 | 低（40行） | P0 |
| CrossAlignLoss | M3 跨模态对齐损失 | 中（30行） | P0 |

### 第二批：感知/脉冲类损失（3个）

| 组件名 | 对应原代码 | 复杂度 |
|--------|-----------|--------|
| SensoryReconLoss | M4 感知编解码器自重建 | 低 |
| SNNGradientBridgeLoss | M5 SNN脉冲网络梯度桥 | 中 |
| TouchReconLoss | M6 触觉重建损失 | 低 |

### 第三批：蒸馏/可塑性类损失（4个）

| 组件名 | 对应原代码 | 复杂度 |
|--------|-----------|--------|
| AttentionDistillLoss | M9 注意力模式蒸馏 | 高（229行） |
| MemoryPlasticityLoss | M7 记忆可塑性梯度激活 | 中 |
| MemorySequenceDistillLoss | M10 记忆系统序列蒸馏 | 中 |
| ConsciousnessGatingLoss | M11 意识调制门控正则化 | 低 |

### 第四批：高级损失（2个）

| 组件名 | 对应原代码 | 复杂度 |
|--------|-----------|--------|
| NeurotransmitterRegLoss | M8 神经递质/脑区正则化 | 中 |
| KnowledgeGraphEvolutionLoss | M12 知识图谱自演化 | 高（213行） |

---

## 四、执行记录

### 第一批：简单重建类损失

（待落地后补充）










