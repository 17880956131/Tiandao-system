# P211 分类文档: KV cache 分层管理 (模型+系统侧协同)

> 本文件从 `P211_第三方项目参考机制分析与优化落地.md` 拆分而来
> 归类: 3_model_system_side (模型+系统侧协同)
> 日期: 2026-09-08

---

## 文件归类说明

**归类**: 3_model_system_side (模型+系统侧协同 — 需要模型和系统协同优化)

**归类原因**: 本机制 (llama.cpp 的 KV cache 分层管理) 的落地需要两侧同时改动:
- **模型侧**: `StandardTransformerBlock` 需要暴露 `_kv_cache` 接口,让系统侧可以分别管理推理 cache 和训练 cache;
- **系统侧**: `ContextLifecycleManager` 需要从"压缩+精炼"线性流程改为"分层管理",将推理 cache 与训练 cache 分离,避免混合循环中互相覆盖。

仅修改一侧无法完成 — 仅改系统侧,模型不暴露 `_kv_cache` 则无法外部接管;仅改模型侧,系统侧仍是线性流程则无法实现分层切换。两侧必须协同优化。

**机制说明**: 借鉴 llama.cpp 的"主 cache + indexer cache"分层设计,在项目中实现推理 KV cache 与训练 KV cache 的分离管理,按场景 (DSA 推理 / 检索训练) 切换,避免混合循环中互相覆盖。

---

## 第二章: 机制一说明 (llama.cpp 的 KV cache 分层管理)

### 机制一: llama.cpp 的 KV cache 分层管理

**项目**: llama.cpp (170 MB)
**核心设计**: KV cache 分层管理 — 主 cache + indexer cache, 按场景切换

```
llama.cpp 的做法:
  主 KV cache (全量) ←→ indexer KV cache (索引复用)
  ↓
  按场景切换: DSA 场景用主 cache, 检索场景用 indexer
  ↓
  init_batch / init_full / init_update 控制预取和复用
  ↓
  按序列删除/复制/保留/缩放, 统计内存占用
```

**对项目的参考价值**:
- 当前 ContextLifecycleManager 是"压缩+精炼"线性流程
- 可改为"分层管理": 推理 cache + 训练 cache 分离
- 避免混合循环中推理和训练的 KV cache 互相覆盖
- **作用点**: 模型侧 (StandardTransformerBlock) + 系统侧 (ContextLifecycleManager) → 3_model_system_side

---

## 第三章: 优化落地计划 (本机制对应行)

| 机制 | 修改文件 | 优先级 |
|------|---------|--------|
| KV cache 分层管理 | context_lifecycle_manager.py + four_head_model.py | P0 |

---

## 第四章: 验证标准 (本机制对应项)

1. KV cache 分层管理: 推理 cache 和训练 cache 独立, 互不覆盖

---

## 原文档位置

- 原文档: `c:\Users\17880\Desktop\Tiandao-system\docs\problems\P211_第三方项目参考机制分析与优化落地.md` (已改为总览索引)

## 实现代码文件路径

- 系统侧: `context_lifecycle_manager.py` (改为分层管理,分离推理/训练 cache)
- 模型侧: `four_head_model.py` 中的 `StandardTransformerBlock` (暴露 `_kv_cache` 接口供系统侧接管)
