# P0 训练安全护栏 — 质量门控 + 版本管理 + 自动回滚

**日期**: 2026-07-23  
**任务**: P0 安全护栏（闭环联动文档识别的高优先级缺失项）  
**状态**: 已完成  
**关联文档**: 
- [FULL_MODAL_LEARNING_TRAINING_INFERENCE_SERVICE_20260723.md](FULL_MODAL_LEARNING_TRAINING_INFERENCE_SERVICE_20260723.md) — 闭环联动（识别护栏缺失）
- [TASK_A_AUXILIARY_LOSS_INTEGRATION_20260723.md](TASK_A_AUXILIARY_LOSS_INTEGRATION_20260723.md) — Task A（辅助损失依赖门控审计）

---

## 一、背景

闭环联动文档识别的三项缺失护栏：

> 1. **训练质量门控** — 训练后 loss 不降反升时自动阻止权重更新
> 2. **参数版本管理** — 每次训练保存 checkpoint 支持回滚
> 3. **自动回滚机制** — loss 连续 N 步不收敛时自动恢复上一版本

这些护栏确保训练过程不会因为单次异常（噪声尖峰、梯度爆炸、数据异常）而毁坏已学习到的权重。

---

## 二、实现

所有代码修改集中在 `src/common/L5_2_services/orchestrators/unified/training/orchestrator.py`。

### 2.1 P0-1: 训练质量门控

**设计**:

```
每个 train_step:
  ├─ 计算 total_loss
  ├─ _check_quality_gate(current_loss)
  │   ├─ 预热期 (前5步): 不启用
  │   ├─ 计算近期窗口 (10步) 均值
  │   ├─ current_loss > 均值 × 1.5 → 拒绝 (跳过 backward)
  │   └─ 连续拒绝 ≥ 3次 → 强制放行 (防止死锁)
  └─ 放行 → backward + optimizer.step()
```

**配置参数**:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `_gate_enabled` | `True` | 是否启用质量门控 |
| `_gate_warmup_steps` | `5` | 预热步数，初期不稳定不启用 |
| `_gate_window_size` | `10` | 滑动窗口大小 |
| `_gate_threshold_ratio` | `1.5` | loss > 1.5×近期均值 → 拒绝 |
| `_gate_consecutive_limit` | `3` | 连续拒绝上限，超限强制放行 |

**输出指标** (result 新增字段):
- `gate_rejects`: 当前连续拒绝次数
- `reason: "quality_gate_blocked"`: 被门控拦截时返回

### 2.2 P0-2: 参数版本管理 + 自动回滚

**设计**:

```
每个 train_step 后:
  ├─ 自动检查点: 每50步保存内存快照
  ├─ 首次检查点: 第10步后保存
  └─ _check_auto_rollback(current_loss)
       ├─ loss < best → 更新 best，重置计数
       ├─ loss ≥ best → 计数+1
       └─ 连续 ≥ 5步不改善 → _revert_to_checkpoint()
```

**检查点内容**:
- 所有注册组件的 `state_dict`（深拷贝）
- 优化器 `state_dict`
- 当前 step / loss

**配置参数**:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `_auto_rollback_enabled` | `True` | 是否启用自动回滚 |
| `_rollback_patience` | `5` | 连续不改善步数阈值 |
| `_max_checkpoints` | `5` | 内存中保留的最大检查点数 |
| `_auto_checkpoint_interval` | `50` | 自动存盘间隔 |

**输出指标**:
- `best_loss`: 历史最佳 loss
- `checkpoints`: 当前内存检查点数量

### 2.3 train_step 完整流程（最终版）

```
train_step(sensory, text_tokens, coherence, entropy, purity):
  ├─ optimizer.zero_grad()
  ├─ unified_forward()          → lm_loss
  ├─ consciousness_loss          → wave_delta × 0.1
  ├─ _compute_auxiliary_losses() → Σ(component_loss × 0.01)
  ├─ controller losses           → brain_fluid_loss × 0.1
  ├─ _check_quality_gate(loss)   → [P0-1] 异常时跳过
  ├─ total_loss.backward()
  ├─ clip_grad_norm(1.0)
  ├─ optimizer.step()
  ├─ scheduler.step()
  ├─ 自动检查点保存              → [P0-2]
  ├─ _check_auto_rollback(loss)  → [P0-2] 必要时回滚
  └─ return result (含 gate_rejects, best_loss, checkpoints)
```

---

## 三、文件变更

| 操作 | 文件 | 说明 |
|------|------|------|
| **修改** | `src/common/L5_2_services/orchestrators/unified/training/orchestrator.py` | 新增 ~120 行：质量门控 + 检查点 + 回滚 |

---

## 四、与闭环联动的关系

```
服务中推理 → 推理中学习 → 学习中训练 → 训练改进服务
                    ↑                    ↑
            质量门控在此检查      回滚保护训练产出质量
```

- **质量门控**确保"训练改进服务"环节的改进是真正的改进，而非噪声伪改进
- **版本管理 + 自动回滚**确保训练失败时不会退步，系统总能回到最近的有效状态
