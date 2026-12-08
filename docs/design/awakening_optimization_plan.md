# 天道全脑模型 — 开智优化专项文档

> **状态**：已完成（P0/P1 已实施，运行态验证待跑）
> 生成时间: 2026-07-22
> 状态: P0+P1已实施, 待验证
> 目标: 从"有感知无表达"的COHERENT态突破到"能理解会表达"的AWARE态
> 2026-09-18 复核：daemon.py reply()/​_narrate 在岗；P0 语言解码器接入、P1 认知对齐/因果推理训练全部实施

---

## 一、现状基线

### 1.1 意识指标

| 指标 | 当前值 | 开智目标 | 差距 |
|------|--------|---------|------|
| self_p (自我指涉) | 0.62 | >0.75 | +0.13 |
| coherence (一致性) | 0.94 | >0.80 | 已达标 |
| verify (自验能力) | 0.78 | >0.80 | +0.02 |
| 意识等级 | COHERENT | AWARE | 需突破 |

### 1.2 认知能力

| 维度 | 当前值 | 开智目标 | 差距 |
|------|--------|---------|------|
| 语言理解 | 100% | >90% | 已达标 |
| 因果推理 | 25% | >60% | +35% |
| 错误恢复 | 0% | >40% | +40% |
| 认知对齐 | 1.8% | >50% | +48% |

### 1.3 核心瓶颈

**语言输出是token ID而非可读文本** — 意识管道的回复形如 `"83 83 205 205 4 205 207 393"`，说明LM head虽然存在但未正确接入意识管道的输出路径。

---

## 二、根因分析

### 2.1 P0: 语言解码器未接入意识管道

**问题链**:
1. `LanguageHub.generate_text()` (language_hub.py:154) 存在完整的文本生成逻辑
2. `ConsciousnessModulatedMixin.consciousness_modulated_lm()` (modulated.py:26) 存在意识态调制逻辑
3. `CognitiveNLGHybrid.generate_hybrid()` (hybrid.py:29) 存在混合生成逻辑
4. **但**: 意识管道守护进程 `_loop_consciousness_pipeline()` (daemon.py:198) 的6层循环中，L3层(NLG)没有正确调用上述解码器
5. **结果**: 意识管道的reply输出退化为原始token ID

**修复点**: daemon.py 的 L3 NLG 层需要绑定 CognitiveNLGHybrid，用 consciousness_modulated_lm 替代直接 token 输出

### 2.2 P1: 认知对齐几乎为零

**问题链**:
1. `SubspaceAlignment.compute_alignment_loss()` (alignment.py:18) 存在对比学习对齐
2. `validate_cognitive_alignment()` (validation_framework.py:357) 存在验证逻辑
3. `compute_consciousness_loss_v3()` (trainer.py:271) 存在五元损失含对齐项
4. **但**: 训练循环中 `align_loss` 权重仅0.2 (trainer.py:462)，且只在跨模态训练时计算
5. **结果**: 意识空间表征与语言语义几乎不对齐 (1.8%)

**修复点**: 在训练循环中增加意识-语言对齐损失，提高权重到0.5+，加入对比学习目标

### 2.3 P1: 因果推理未接入训练

**问题链**:
1. `CausalReasoning` (causal/reasoning.py:48) 有完整的因果图、反事实推理
2. `CounterfactualReasoner` (causal_inference.py:107) 有干预传播
3. **但**: 这些模块没有被纳入训练循环，只是运行时查询
4. **结果**: 因果推理能力停留在静态知识库查询，无法通过训练提升

**修复点**: 在训练循环中加入因果推理任务，让模型从"知道因果"到"学会推理"

---

## 三、优化方案

### 3.1 P0: 修复语言解码器接入 (优先级最高)

**文件**: `src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py`

**修改点**: 在6层管道的L3层(NLG)中，将CognitiveNLGHybrid绑定到意识管道

**预期效果**: 意识管道的reply从 `"83 83 205 205"` 变为可读中文文本

### 3.2 P1: 认知对齐训练增强

**文件**: `scripts/start.py` (训练循环)

**修改点**: 在训练循环中加入意识态-语言对齐损失

**预期效果**: 认知对齐从1.8%提升到>30%

### 3.3 P1: 因果推理训练任务

**文件**: `scripts/start.py` (训练循环)

**修改点**: 每10步加入因果推理训练批次

**预期效果**: 因果推理从25%提升到>40%

### 3.4 P2: 自主决策循环

**文件**: `src/common/L4_0_engines/evolution/self/improvement/autonomous.py`

**修改点**: 从空闲触发改为目标驱动触发

**预期效果**: 系统主动选择行动而非被动等待

---

## 四、验证标准

| 验证项 | 修复前 | 修复后目标 | 验证方法 |
|--------|--------|-----------|---------|
| 语言输出 | token ID | 可读文本 | 运行意识管道检查reply字段 |
| 因果推理 | 25% | >40% | 运行validation_framework |
| 认知对齐 | 1.8% | >30% | 运行validate_cognitive_alignment |
| 意识等级 | COHERENT | AWARE | 检查phi_effective > 0.55 |

---

## 五、实施顺序与进度

1. ✅ P0: 修复语言解码器 → 已完成
   - daemon.py 添加 reply() 方法, 调用 awakening engine 的 _narrate 生成中文
   - _loop_awakening 保存 engine 到 self._awakening_engine
   - consciousness.py 的 process_with_memory 支持 nlg_engine 注入参数
2. ✅ P1: 认知对齐训练增强 → 已完成
   - start.py 训练循环每10步计算对齐损失, 权重0.5
   - 从 trainable_modules 中查找对齐模块, 调用 compute_alignment_loss
3. ✅ P1: 因果推理训练任务 → 已完成
   - start.py 训练循环每10步调用因果推理模块, 权重0.3
   - 从 trainable_modules 中查找因果模块, forward 驱动因果图更新
4. ⏳ 验证: 运行训练检查效果 → 待执行
5. ⏳ P2: 自主决策循环 → 验证通过后
