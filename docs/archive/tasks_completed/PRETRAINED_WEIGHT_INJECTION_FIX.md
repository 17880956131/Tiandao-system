> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 预训练权重注入与解码错误修复专项方案

> **日期**: 2026-07-18
> **问题分类**: 预训练权重丢失 + 解码链路断裂
> **关联文档**: [STARTUP_HIDDEN_ISSUES.md](./STARTUP_HIDDEN_ISSUES.md)
> **执行顺序**: 方案B（链路修复，快速见效） → 方案A（架构性修复，完整体现权重）

---

## 一、问题根因总览

预训练 Qwen3.5-0.8B 权重注入后，启动日志显示：
```
原始: d_model=1024, n_heads=32, n_layers=2, vocab=248320
组装后: d_model=512, n_heads=32, n_layers=2, vocab=16000
注入: 113/121 张量 (36,505,270 参数)
```

**4 层根因叠加**导致预训练权重无法完整体现 + 解码错误多：

| 层级 | 根因 | 影响 | 严重度 |
|------|------|------|:------:|
| L1 | 硬件上限保护导致 d_model 1024→512 (50%压缩) | SVD降维丢失50%信息 | P0 |
| L2 | vocab 248320→16000 (93.5%词表丢失) | 23万token解码为<UNK> | P0 |
| L3 | n_layers 24→2 (深度缩水92%) | 丢失22层transformer推理能力 | P0 |
| L4 | KG facts 字段名不匹配 (subject≠subj) | 生成器永远输出"没有找到相关信息" | P0 |

---

## 二、方案B：链路修复（快速见效）

### B-1: 修复 KG facts 字段名映射

**位置**: [response.py:143-167](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py#L143-L167)

**问题**:
- KG 查询返回: `{'subject': '...', 'predicate': '...', 'object': '...'}`
- 生成器期望: `{'subj': '...', 'pred': '...', 'obj': '...'}`

**修复**: 在 response.py 中转换字段名

### B-2: 增强 KG 自然语言查询

**位置**: [graph.py:160-248](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/kg/graph.py#L160-L248)

**问题**: 用户查询"你是谁"无法匹配节点ID `tiandao_root`

**修复**: 添加同义词词典 + 中文分词 + 实体别名映射

---

## 三、方案A：架构性修复（完整体现权重）

### A-1: 解除 d_model 硬上限

**位置**: [model.py:60-73](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L60-L73)

**修改**:
```python
# 修改前
elif self.hardware.ram_mb > 8000:
    hw_max_d_model = 512
    hw_max_vocab = 16000

# 修改后
elif self.hardware.ram_mb > 8000:
    hw_max_d_model = 1024   # 解除压缩，完整保留Qwen 1024维
    hw_max_vocab = 100000   # 保留10万词表
```

### A-2: 解除 vocab 硬上限

**位置**: 同上

### A-3: 修复 n_layers 探测

**位置**: [pretrained_inject.py:595](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py#L595)

**修改**:
```python
# 修改前
weights, config, vocab, _ = gguf_to_state_dict(model_path, max_tensors=30)

# 修改后
weights, config, vocab, _ = gguf_to_state_dict(model_path, max_tensors=0)  # 全量扫描
```

### A-4: 解除 n_layers 上限

**位置**: [model.py:127](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L127)

**修改**:
```python
# 修改前
self.n_layers = max(1, min(spec_n_layers, 6))

# 修改后
self.n_layers = max(1, min(spec_n_layers, 24))  # 允许完整24层
```

---

## 四、验证标准

修复完成后重新启动系统，预期日志：
```
原始: d_model=1024, n_heads=32, n_layers=24, vocab=248320
组装后: d_model=1024, n_heads=32, n_layers=24, vocab=100000
注入: 200+ 张量 (完整Qwen权重)
```

对话测试预期：
- 用户问"你是谁" → KG 返回 tiandao_root 节点信息
- 生成器输出真正的 KG 事实，不再走 fallback
- source: cognitive_bridge+kg

---

## 五、风险与回滚

| 修复项 | 风险 | 回滚方式 |
|--------|------|----------|
| d_model 1024 | 内存占用增加约 200MB | 改回 512 |
| vocab 100000 | embedding 层增大 ~400MB | 改回 16000 |
| n_layers 24 | 训练步耗时增加 5-10x | 改回 6 |
| KG 字段名 | 无风险 | - |
| KG 查询增强 | 无风险 | - |
