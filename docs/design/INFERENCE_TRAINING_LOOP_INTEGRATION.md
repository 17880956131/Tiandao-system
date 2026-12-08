# 推理-训练闭环接入专项文档

## 1. 问题诊断

### 1.1 现状：三个关键脱节

| 脱节点 | 根因 | 影响 |
|--------|------|------|
| 推理走numpy，不走PyTorch forward | `_loop()` 中 `_decide()` 调用 `DecisionSystem.make_decision(np.ndarray)` | forward() 训练的参数在推理时未被使用 |
| 17个组件未注册到训练协调器 | `TrainerRegistry` 只注册了5个基础组件 | 脑区组件的 train_step 永远不被调用 |
| RL更新用随机state | `_update_rl()` 用 `np.random.randint` 生成 state/action | 推理结果不产生有效训练信号 |

### 1.2 数据流断点图

```
感知(numpy) → 融合(numpy) → 决策(numpy) → 执行 → RL更新(随机state)
                                         ╳ 断 ╳
forward(tensor) → action_logits → ??? → reward → train_step(真实信号)
```

## 2. 优化方案

### 2.1 接入优化1：推理路径接入PyTorch forward

**目标**：`_decide()` 中同时走可微forward，产生action_logits用于训练信号

**改动文件**：`src/common/L4_1_models/decision/execution/loop.py <!-- 死路径治理核查 -->`

**策略**：在 `_loop()` 中，将融合后的特征转为tensor，调用 `self.forward()` 获取 action_logits，
保留原有 numpy 决策路径用于实际执行，同时将 tensor 路径的输出缓存供 RL 更新使用。

### 2.2 接入优化2：脑区组件注册到TrainerRegistry

**目标**：让 UnifiedTrainingOrchestrator 能调用17个脑区组件的 train_step

**改动文件**：`src/common/L5_2_services/orchestrators/unified/training/orchestrator.py`

**策略**：新增 `register_brain_components()` 方法，批量注册脑区组件到 registry，
在 `train_step()` 中增加脑区组件训练阶段。

### 2.3 接入优化3：推理输出产生训练信号

**目标**：`_update_rl()` 使用真实感知特征和决策结果，而非随机数

**改动文件**：`src/common/L4_1_models/decision/execution/loop.py <!-- 死路径治理核查 -->`

**策略**：将 forward 的 action_logits 传入 `_update_rl()`，
配合 `UnifiedRL.train_step()` 做真正的策略梯度更新。

### 2.4 统一架构：硬件感知的统一训练桥接层

**目标**：合并两条训练路径，硬件自动适配，配置联动，数据流通

**核心模块**：`src/common/L4_0_engines/training/unified_bridge/`

**架构图**：
```
┌─────────────┐     自动发现      ┌──────────────────┐
│  全脑装配器   │ ──────────────→ │  统一训练编排器   │
│ (DynamicBA)  │ ←────────────── │  (UnifiedOrch)   │
└──────┬──────┘    反向同步      └────────┬─────────┘
       │                                   │
       │ think() 推理输出                  │ train_step()
       │                                   │
       └─────────── 桥接层 ────────────────┘
            bridge_inference_to_training()
```

**四大能力**：
1. **硬件自动检测**：CPU/GPU/MPS 自动识别，MKL-DNN/AMP 自动应用
2. **组件自动发现**：从 `_regions`/`_neurotransmitter`/`_brain_fluid` 扫描可训练组件
3. **双向实例共享**：同一批 nn.Module 实例，两边都能调用，不重复创建
4. **数据流桥接**：`think()` 输出 → `bridge_inference_to_training()` → `train_step()` → 参数更新

**改动文件**：
- `src/common/L4_0_engines/training/unified_bridge/__init__.py` — 桥接器主类
- `src/common/L4_0_engines/training/unified_bridge/auto_trainable_adapter.py` — 装配器扫描
- `src/common/L3_0_base/base/mixin/auto_trainable.py` — 新增 `sync_to_unified_orchestrator()`
- `src/whole_brain/interfaces/brain_soul.py` — `awaken()` 初始化桥接，`think()` 触发训练

## 3. 验证标准

### 3.1 第一阶段（已完成）：单组件接入
1. `_loop()` 执行后，forward() 被调用且 action_logits 非空
2. TrainerRegistry 中脑区组件数 >= 10
3. `_update_rl()` 使用真实 state tensor 而非 np.random.randint
4. 端到端测试：推理→forward→reward→train_step→参数变化

### 3.2 第二阶段（已完成）：统一架构
1. 硬件自动检测：CPU/GPU/MPS 正确识别，优化设置自动应用
2. 组件自动发现：从装配器扫描 >= 2 个可训练组件
3. 实例共享：两边组件是同一个对象（`is` 验证通过）
4. 数据流：推理输出 → 桥接 → 训练 → >= 1 个参数更新
5. 双向同步：编排器组件能反向同步到装配器的 `_regions`
