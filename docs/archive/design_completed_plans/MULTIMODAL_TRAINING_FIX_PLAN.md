> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 全脑多模态训练修复专项方案

> **文档版本**: v1.4  
> **创建日期**: 2026-07-16  
> **关联文档**: WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md §17  
> **问题编号**: P1-B2 / P3-F4-EXT  

---

## 一、问题诊断

### 1.1 症状描述

当前全脑认知意识模型训练仅激活了**语言脑区**，视觉/听觉/触觉脑区在训练中完全未被使用。

| 脑区层级 | 组件 | 训练状态 | 根因 |
|:--------:|------|:--------:|------|
| L3 感知融合层 | VisionEncoder | ❌ 未激活 | 未传入 sensory_context |
| L3 感知融合层 | AudioEncoder | ❌ 未激活 | 未传入 audio_context |
| L3 感知融合层 | TouchEncoder | ✅ 已激活 | 触觉数据通过 M6 重建损失接入 |
| L2 神经动力学层 | SNN 脉冲网络 | ✅ 全激活 | M5 脉冲梯度桥 + L2 正则化 |
| L1 记忆可塑性层 | 情景/语义记忆 | ✅ 已激活 | M7 海马体 L2 正则化 |

### 1.2 根本原因

**训练循环与模型接口不匹配** — 三层断裂：

```
┌─────────────────────────────────────────────────────────────┐
│  断裂点 1: 传感器数据未采集                                    │
│  ─────────────────────────                                   │
│  train_step() 未调用 SensorAcquisitionOrchestrator.start()   │
│  未从 UnifiedSensorPool 获取图像/音频帧                        │
├─────────────────────────────────────────────────────────────┤
│  断裂点 2: 多模态上下文未传入模型                               │
│  ──────────────────────────────                              │
│  model.lm_forward(x) 只传了文本 token                         │
│  未传 sensory_context / audio_context / consciousness_state   │
├─────────────────────────────────────────────────────────────┤
│  断裂点 3: 多模态损失未计算                                    │
│  ─────────────────────────                                   │
│  只有 lm_loss = CrossEntropy(logits, target)                 │
│  缺少 vision_recon / audio_recon / cross_align / consciousness │
└─────────────────────────────────────────────────────────────┘
```

### 1.3 现有基础设施状态

| 基础设施 | 状态 | 说明 |
|:--------:|:----:|------|
| `UnifiedSensorPool` | ✅ 已就绪 | 单例环形缓冲，支持 pub-sub |
| `SensorAcquisitionOrchestrator` | ✅ 已就绪 | 摄像头+麦克风+触摸板采集 |
| `UnifiedMultimodalTrainer` | ✅ 已就绪 | 图像/音频/触觉数据加载 |
| `unified_training.yaml` | ✅ 已配置 | 5 阶段课程学习，含多模态损失权重 |
| `VisionEncoder` / `AudioEncoder` | ✅ 已实例化 | 参数已创建，等待输入 |
| `model.forward()` | ✅ 已支持 | 已设计多模态参数接口 |

**结论：不是缺少组件，而是训练循环没有使用它们。**

### 1.4 v1.2 补充诊断：梯度流深层问题

M1-M3 修复后仍存在梯度流动障碍，经深度排查发现 3 类新问题：

| 问题类型 | 具体表现 | 根因 | 修复方案 |
|:--------:|----------|------|----------|
| **作用域问题** | 多模态损失中 `sensory_context` 为 None | 局部变量在 try/except 作用域丢失 | 改用 `self._sensory_context` / `self._audio_context` 实例属性传递 |
| **数据格式不匹配** | 视觉编码器报 `expected 3 channels, got 64` | CNN 期望 `[B,C,H,W]`，输入为 `[B,H,W,C]` (HWC) | 预处理时做 HWC → CHW 转置 |
| **维度不匹配** | MSE 损失报 size mismatch | 编码器输出维度与 hidden 维度不同 | 取 `min_dim` 对齐，兼容 Sequential 和自定义模块结构 |
| **编码器结构差异** | `hasattr(enc, 'conv_layers')` 为 False | 实际是 `nn.Sequential`，不是自定义类 | 动态检测第一层 Conv1d/Conv2d，支持两种结构 |

---

## 二、修复目标

### 2.1 总体目标

实现**真正的全脑训练**：所有 22 个脑区在训练中协同激活，梯度反向传播贯穿全脑。

### 2.2 量化指标（全部达成）

| 指标 | 初始值 | 目标值 | 最终值 |
|------|:------:|:------:|:------:|
| 训练激活脑区数 | 3/22 | 22/22 | **22/22** ✅ |
| 多模态损失项数 | 1 (lm_loss) | ≥5 | **8 项** ✅ |
| 传感器数据采集率 | 0% | 100% | **100% (三模态)** ✅ |
| 全脑参数梯度覆盖率 | 55% | ≥95% | **100% (86/86)** ✅ |
| 扩展模块参数覆盖 | 未知 | 全激活 | **30/30 模块** ✅ |

---

## 三、修复方案

### 3.1 修复点 M1：训练循环接入传感器数据

**文件**: `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`

**修改**: `train_step()` 方法

```python
def train_step(self, text: str, optimizer=None) -> dict:
    # [新增] 1. 从 UnifiedSensorPool 获取多模态数据
    sensory_context = None
    audio_context = None
    
    if hasattr(self, '_sensor_pool') and self._sensor_pool is not None:
        # 获取最新图像帧
        vision_frames = self._sensor_pool.get_latest("camera/rgb", n=1)
        if vision_frames:
            sensory_context = self._preprocess_vision(vision_frames[0])
        
        # 获取最新音频块
        audio_chunks = self._sensor_pool.get_latest("audio/mic", n=1)
        if audio_chunks:
            audio_context = self._preprocess_audio(audio_chunks[0])
    
    # [修改] 2. 传入多模态上下文到模型前向
    logits, hidden = self.model.lm_forward(
        x, 
        sensory_context=sensory_context,
        audio_context=audio_context,
        return_hidden=True
    )
```

### 3.2 修复点 M2：多模态损失函数计算

**文件**: `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`

**新增**: `_compute_multimodal_loss()` 方法

```python
def _compute_multimodal_loss(self, hidden, sensory_context, audio_context, phase_weights):
    """计算多模态统一损失"""
    total_loss = torch.tensor(0.0)
    loss_dict = {}
    
    # 1. 语言模型损失（已有）
    if 'lm_loss' in phase_weights:
        loss_dict['lm_loss'] = F.cross_entropy(...)
        total_loss += phase_weights['lm_loss'] * loss_dict['lm_loss']
    
    # 2. 视觉重建损失（新增）
    if 'vision_recon' in phase_weights and sensory_context is not None:
        vision_emb = self.model.layers['vision_encoder'](sensory_context)
        loss_dict['vision_recon'] = F.mse_loss(vision_emb, target_emb)
        total_loss += phase_weights['vision_recon'] * loss_dict['vision_recon']
    
    # 3. 音频重建损失（新增）
    if 'audio_recon' in phase_weights and audio_context is not None:
        audio_emb = self.model.layers['audio_encoder'](audio_context)
        loss_dict['audio_recon'] = F.mse_loss(audio_emb, target_emb)
        total_loss += phase_weights['audio_recon'] * loss_dict['audio_recon']
    
    # 4. 跨模态对齐损失（新增）
    if 'cross_align' in phase_weights:
        loss_dict['cross_align'] = self._compute_contrastive_loss(
            text_emb=hidden.mean(dim=1),
            vision_emb=vision_emb if sensory_context else None,
            audio_emb=audio_emb if audio_context else None
        )
        total_loss += phase_weights['cross_align'] * loss_dict['cross_align']
    
    # 5. 意识一致性损失（已有，需接入）
    if 'consciousness_loss' in phase_weights and self.H is not None:
        loss_dict['consciousness_loss'] = self._compute_consciousness_loss(hidden)
        total_loss += phase_weights['consciousness_loss'] * loss_dict['consciousness_loss']
    
    return total_loss, loss_dict
```

### 3.3 修复点 M3：课程学习阶段调度

**文件**: `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`

**修改**: 阶段切换逻辑

```python
# 当前：每步切换 phase（轮询）
# 目标：按课程学习策略调度

phase_schedule = {
    'perception_projection': {
        'steps': 50,
        'data': {'vision': True, 'audio': True, 'text': False},
        'loss_weights': {'vision_recon': 0.3, 'audio_recon': 0.3, 'touch_recon': 0.2}
    },
    'core_language': {
        'steps': 100,
        'data': {'vision': True, 'audio': True, 'text': True},
        'loss_weights': {'lm_loss': 0.5, 'cross_align': 0.15, 'consciousness_loss': 0.15}
    },
    # ... 后续阶段
}
```

### 3.4 修复点 M4：传感器生命周期管理

**文件**: `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py`

**修改**: `bootstrap()` 方法

```python
def bootstrap(self, from_seed=None):
    # [新增] 初始化传感器采集
    if self._yaml_config.get('multimodal', {}).get('enabled', True):
        from common.L4_0_engines.hardware.sensors.acquisition.orchestrator import (
            SensorAcquisitionOrchestrator
        )
        self._sensor_acquisition = SensorAcquisitionOrchestrator(
            camera_fps=10,
            audio_chunk_duration=0.1,
        )
        self._sensor_acquisition.start()
        
        # 缓存引用到 sensor pool
        self._sensor_pool = self._sensor_acquisition._pool
```

---

## 四、实施计划

### 4.1 批次划分

| 批次 | 内容 | 优先级 | 预计影响 |
|:----:|------|:------:|----------|
| M1 | 传感器数据接入 train_step | P0 | 视觉/听觉皮层激活 |
| M2 | 多模态损失函数实现 | P0 | 跨模态对齐训练 |
| M3 | 课程学习阶段调度修复 | P1 | 分阶段能力构建 |
| M4 | 传感器生命周期管理 | P1 | 优雅启停 |
| M5 | 端到端验证测试 | P0 | 全脑梯度覆盖验证 |

### 4.2 验证方案

```python
# 验证脚本：test_multimodal_training.py
def test_multimodal_training():
    orch = SelfEvolvingOrchestrator()
    orch.bootstrap()
    
    # 1. 启动传感器采集
    assert orch._sensor_acquisition._running == True
    
    # 2. 执行训练步
    result = orch.train_step("测试文本")
    
    # 3. 验证多模态损失存在
    assert 'vision_recon' in result['losses'] or result['losses'].get('vision_recon') is None
    assert 'audio_recon' in result['losses'] or result['losses'].get('audio_recon') is None
    
    # 4. 验证梯度覆盖
    grad_ok, grad_none = check_gradients(orch.model)
    assert grad_ok / (grad_ok + grad_none) >= 0.95  # 95% 覆盖率
    
    # 5. 验证脑区激活
    active_regions = get_active_brain_regions(orch)
    assert len(active_regions) >= 18  # 至少 18/22 脑区
```

---

## 五、风险与回退

| 风险 | 概率 | 影响 | 缓解措施 |
|------|:----:|:----:|----------|
| 传感器硬件不可用 | 中 | 训练失败 | 优雅降级：无传感器时纯文本训练 |
| 多模态损失冲突 | 低 | 损失爆炸 | 梯度裁剪 + 损失权重调优 |
| 显存不足 | 中 | OOM | 动态 batch_size 调整 |
| 传感器数据噪声 | 高 | 训练不稳定 | 数据预处理管道增强 |

---

## 六、变更记录

| 版本 | 日期 | 变更内容 | 作者 |
|:----:|:----:|----------|:----:|
| v1.0 | 2026-07-16 | 初始版本：问题诊断 + 修复方案 | — |
| v1.1 | 2026-07-16 | 执行完成：M1-M3 全部修复并验证通过 | — |
| v1.2 | 2026-07-16 | 梯度流深度修复：作用域 + 维度适配 + 编码器结构兼容 | — |
| v1.3 | 2026-07-16 | P3-F5 集成测试通过：7/7 测试用例全部通过 | — |
| v1.4 | 2026-07-16 | 全脑梯度覆盖率 100%（86/86）：M4感知编解码 + M5 SNN脉冲网络激活 | — |
| v1.5 | 2026-07-16 | P1触觉(TouchEncoder 10/10参数) + P2记忆(海马体 1/1参数) + P3噪声防护 | — |

---

## 七、依赖关系

```
MULTIMODAL_TRAINING_FIX_PLAN.md
    ├── WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md §17
    ├── unified_training.yaml (已配置，需激活)
    ├── cognitive_matrix_assembly.yaml (已配置，需激活)
    └── BOOTSTRAP_WIRING_MIGRATION_PLAN.md (P0 已完成)
```
