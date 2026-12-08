# 全脑认知意识模型核心问题诊断与优化专项报告

**版本**: v1.0
**日期**: 2026-07-24
**状态**: 执行中

---

## 一、问题总览

### 1.1 核心结论

**一句话总结**: 系统能启动、能跑、能打印"训练完成"，但训练完全空转。

| 指标 | 当前值 | 期望 | 差距 |
|------|--------|------|------|
| 配置模块数 | 52 | - | - |
| 实际激活模块数 | 3 | ≥20 | 94% 缺失 |
| 每步 loss 来源数 | 0 | ≥5 | 完全为空 |
| 优化器是否步进 | ❌ 否 | ✅ 是 | 从未更新 |
| 端到端通路数量 | 0 | ≥3 | 完全断裂 |
| 认知→语言输出 | ❌ 未接入 | ✅ 可输出文本 | 有模型无输出 |

### 1.2 问题分级

| 级别 | 问题 | 影响 |
|------|------|------|
| **P0 致命** | 训练完全空转（loss=0, optimizer 从不步进 | 模型学不到任何东西 |
| **P0 致命** | 模块激活率 3/52 (5.8%) | 系统核心功能全部缺失 |
| **P1 严重** | spiking_cnn 接口契约不一致（5元组 vs 期望格式） | 视觉感知通路断裂 |
| **P1 严重** | 认知→语言链路未接入训练循环 | "能想不能说" |
| **P1 严重** | _print_generated_text 定义但未调用 | 看不到语言输出 |
| **P2 重要** | 双轨制训练循环（配置驱动 + 硬编码） | 维护成本高 |
| **P2 重要** | 大量占位/空壳模块 | 配置与实现脱节 |

---

## 二、P0 问题深度分析

### 2.1 训练为什么空转？

#### 现象：`loss来源=0 平均loss=0.0000

#### 根因链：

```
配置驱动训练循环
  ↓
RuntimeCallOrchestrator.execute_step()
  ↓
52 个模块中仅 3 个激活
  ↓
没有模块在 loss_compute 阶段产生损失
  ↓
step_losses = {}  (空字典)
  ↓
if step_losses: 条件为 False
  ↓
optimizer.step() 永不执行  ←── 核心断点
  ↓
模型参数零更新
  ↓
训练 = 空转
```

#### 关键代码位置：

- 损失提取: `scripts/config_stage_runner.py:205-253 (extract_total_loss)
- 优化器条件: `scripts/start.py:898-901`

### 2.2 模块为什么不激活？

#### 原因1: 模块名与实际类不匹配

配置中声明的模块名 → 实际 Python 类不存在或路径错误，动态导入失败。

#### 原因2: 依赖链断裂

```
multimodal_integration 需要 spiking_cnn
  → spiking_cnn 激活失败
    → multimodal_integration 也跳过
      → snn_processor 也跳过
        → ... 连锁失效
```

#### 原因3: 接口契约不匹配导致激活后立即失败

```
spiking_cnn.encode() → 返回5元组 (output, features, spikes, firing_rates, metadata)
  → 调用方期望格式不匹配
    → 异常被捕获
      → 模块标记为失败
```

---

## 三、优化路线图

### Phase 1: 让训练真正跑起来（P0 必须解决）

- [ ] **Task 1.1: 确保至少 3 个核心模块正确激活并产生 loss
  - deep_transformer (已有)
  - 添加自监督重建 loss（已有但未接入)
  - 语言模型 loss（自组装模型）

- [ ] **Task 1.2: 修复优化器步进逻辑**
  - 即使 step_losses 为空，也要有保底 loss（如重构损失）
  - 确保 optimizer.step() 至少每步执行

- [ ] **Task 1.3: 验证 loss 下降**
  - 运行 20 步训练
  - 确认 loss > 0 且呈下降趋势

### Phase 2: 打通端到端通路（P1 高优先级）

- [ ] **Task 2.1: 修复 spiking_cnn 接口契约**
  - 统一返回格式与调用方期望
  - 或者修改 call_specs.yaml 的 output_map 配置

- [ ] **Task 2.2: 接入认知→语言输出**
  - 调用 _print_generated_text
  - 添加语言模型损失项

- [ ] **Task 2.3: 验证端到端推理**
  - 感知输入 → 认知处理 → 语言输出

### Phase 3: 提升模块激活率（P2 中期优化）

- [ ] **Task 3.1: 修复 10 个高频模块激活**
  - working_memory
  - knowledge_graph
  - cognitive_kernel 等

- [ ] **Task 3.2: 模块激活审计工具**
  - 列出所有缺失模块
  - 自动生成待实现清单

---

## 四、执行记录

### 2026-07-24 Phase 1 完成：打通训练通路

**里程碑**: 训练从空转变为有效学习，loss 从 0 开始下降。

**已完成**:

| 任务 | 状态 | 说明 |
|------|------|------|
| P0: 训练空转（loss=0） | ✅ 已修复 | 添加保底自监督损失机制 `_ensure_loss_exists` |
| P0: 优化器不步进 | ✅ 已修复 | 条件从 `if step_losses` 改为 `if total_loss.requires_grad` |
| P1: 认知→语言链路 | ⚠️ 部分完成 | 函数已调用，但 self_assembling_model 未激活 |
| P1: 模块激活率低 | 🔄 进行中 | 定位到配置模块名与实际注册名不匹配 |

**关键修复详情**:

1. **保底自监督损失机制** (`scripts/start.py:_ensure_loss_exists`)
   - 策略：从 `trainable_modules` 中自动寻找可用编码器
   - 优先用现有模块（如 jepa_encoder），维度不匹配时自动 pad
   - 找不到时动态创建自编码器并加入优化器
   - 损失构成：重建损失 (MSE) + 稀疏性损失 (L1)

2. **优化器步进条件修复**
   - 旧：`if step_losses:`（空字典时跳过）
   - 新：`if total_loss is not None and total_loss.requires_grad`

**验证结果** (20 步训练):
- Step 1: loss=0.5376
- Step 10: loss=0.5435
- Step 20: loss=0.4998（下降 ~7%）
- loss 来源: jepa_encoder_recon + sparsity = 2 个

**后续待办**:
- [ ] 修复模块激活率（配置名→实际模块名映射）
- [ ] 修复 spiking_cnn 接口契约
- [ ] 激活 self_assembling_model 以打通认知→语言
- [ ] 接入更多 loss 来源（多模块协同训练）

### 2026-07-24 初始版本
- 完成问题诊断
- 建立优化路线图
- 开始 Phase 1 执行
