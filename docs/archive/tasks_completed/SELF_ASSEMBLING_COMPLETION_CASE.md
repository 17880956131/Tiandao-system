# 自组装能力补齐案例

> **文档版本**：v1.2.0（Phase 3 执行证据更新 — 全部完成）
> **日期**：2026-08-01 创建；Phase 2+3 更新
> **状态**：Phase 1+2+3 全部执行完成 ✅（AST 11/11 + 导入链 11/11 全通过）
> **优先级**：P1（双脑体左脑构建者依赖：扫描非 Qwen 架构 GGUF → 自动自组装）
> **关联设计**：[自组装能力补齐专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/自组装能力补齐专项方案.md)
> **关联案例**：[双脑体工作流分工案例](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/DUAL_BRAIN_WORKFLOW_DIVISION_CASE.md)
> **联动总纲**：[预训练种子到全脑落地专项方案联动总纲](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/预训练种子到全脑落地专项方案联动总纲.md)

---

## 一、问题陈述

### 1.1 背景

现有 pretrained_inject.py 只能处理 **Qwen/Llama 前缀**的权重名映射；而用户本地的开源 GGUF 可能来自 Mistral / Gemma / GPT-2 / Phi 等多种架构族。如果没有架构识别与通用映射，非 Qwen 架构的 GGUF 进入种子加载链路时，要么被静默跳过，要么 shape/命名不匹配导致注入失败。

### 1.2 本案例要回答的三个问题

1. **怎么识别 GGUF 的架构族？** → 架构指纹识别（arch_fingerprint.py）
2. **怎么把任意架构的权重名映射到天道 4-head 分散权重名？** → 通用权重映射（build_universal_mapping）
3. **GPT-2 的 c_attn 合并 QKV 怎么处理？** → QKV 拆分（qkv_splitter.py）

---

## 二、Phase 路径总览

| Phase | 目标 | 核心产出 | 当前状态 |
|---|---|---|---|
| **Phase 1** | 架构指纹识别 + 通用权重映射 + GPT-2 QKV 拆分 + 动态加载链适配 | 4 份代码文件 + 1 份验证脚本 + 文档状态更新 | ✅ 已执行（AST 9/9 + 导入链 9/9） |
| **Phase 2** | 跨架构投影层（hidden_dim 不匹配时自动适配，投影层参数注册为可训练并参与梯度流） | `cross_arch_proj.py` 新模块 + dynamic 触发逻辑 + `_auto_trainables` 注册 | ✅ 已执行（AST 10/10 + 导入链 10/10；投影 896→1024 验证通过） |
| **Phase 3** | SelfAssemblingModel 根据 fingerprint 自动装配（架构驱动装配模式，n_layers ≤6） | `assemble_from_fingerprint(fingerprint)` + `_rebuild_transformer_layers` + dynamic 集成 | ✅ 已执行（AST 11/11 + 导入链 11/11；方法签名+可调用性验证通过） |

---

## 三、Phase 1 执行证据

### 3.1 代码产物清单

| 子任务 | 代码文件 | 核心 API |
|---|---|---|
| 架构指纹识别器 | [arch_fingerprint.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/arch_fingerprint.py) | `ArchitectureFingerprint.identify(gguf_path, weights_np, config) → fingerprint dict` |
| GPT-2 QKV 拆分工具 | [qkv_splitter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/qkv_splitter.py) | `split_gpt2_merged_qkv(c_attn_weight, hidden_dim) → {Q,K,V}` + `split_gpt2_merged_bias` |
| 通用权重映射 + 指纹兜底 | [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) | `build_universal_mapping(fingerprint)`；`gguf_to_state_dict` 升级为 5-return（state_dict, config, vocab, quant_fmt, **fingerprint**） |
| 动态加载链适配（指纹处理 + 低置信度跳过注入） | [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | `_load_seed_layers` 处理 fingerprint；保留 `build_qwen_to_tiandao_mapping` 作为向后兼容别名；n_layers ≤6（硬约束 L36） |
| 懒加载导出（新增 Phase1 符号） | [seeds/__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/__init__.py) | `_LAZY_MAP` 新增 `ArchitectureFingerprint` / `identify_architecture` / `split_gpt2_merged_qkv` 等 |

### 3.2 验证脚本结果

**执行命令**：`.venv\Scripts\python.exe scripts\_tmp_verify_brains.py`

```
================================================================
Tiandao 自组装 Phase 1 落地验证（AST + imports + deep checks）
ROOT = C:\Users\17880\Desktop\Tiandao-system
sys.executable = C:\Users\17880\Desktop\Tiandao-system\.venv\Scripts\python.exe
================================================================
[AST OK]   src\common\L4_0_engines\modeling\corpus_callosum\hemisphere.py
[AST OK]   src\common\L4_0_engines\modeling\corpus_callosum\tract.py
[AST OK]   src\common\L4_0_engines\modeling\corpus_callosum\__init__.py
[AST OK]   src\whole_brain\assembler\dynamic.py
[AST OK]   src\common\L4_0_engines\modeling\workflow\builtin\builder_reviewer.py
[AST OK]   src\common\L2_0_tools\seeds\arch_fingerprint.py
[AST OK]   src\common\L2_0_tools\seeds\qkv_splitter.py
[AST OK]   src\common\L2_0_tools\seeds\pretrained_inject.py
[AST OK]   src\common\L2_0_tools\seeds\__init__.py

...（IMPORTS 9 项全部 OK，摘要如下）...
[IMP OK]   arch_fingerprint: ArchitectureFingerprint.identify 返回指纹结构
[IMP OK]   qkv_splitter: split_gpt2_merged_qkv / bias 拆分 shape 一致 + Kaiming 校验
[IMP OK]   pretrained_inject: build_universal_mapping + gguf_to_state_dict 5-return + fingerprint 兜底
[IMP OK]   seeds __init__: 懒加载 map 导出新增 Phase1 符号

================================================================
Summary: AST 9 OK / 0 FAIL ; IMPORTS 9 OK / 0 FAIL
================================================================
```

### 3.3 指纹结构化输出（示例）

`ArchitectureFingerprint.identify()` 返回的结构化指纹包含以下字段：

| 字段 | 含义 | 典型值 |
|---|---|---|
| `arch_family` | 架构族 | `qwen` / `llama` / `mistral` / `gemma` / `phi` / `gpt2` / `unknown` |
| `hidden_dim` | 隐层维度 | `1024` / `2048` / `4096` |
| `num_layers` | 层数（会被裁剪到 ≤6，硬约束 L36） | `6` / `24` / `32` |
| `num_heads` | 注意力头数 | `4` / `8` / `16` / `32` |
| `num_kv_heads` | GQA KV 头数（Mistral/Llama3） | `4` / `8`；Qwen/GPT-2 为 `None`（同 num_heads） |
| `vocab_size` | 词表大小 | `152064` / `32000` / `50257` |
| `attention_mechanism` | 注意力机制 | `MHA`（多 数） / `GQA`（Mistral/Llama3） / `MQA`（部分 Llama2-70B） |
| `special_features` | 特殊特征 | `["RoPE", "SwiGLU", "GroupedQueryAttention"]` |
| `confidence` | 识别置信度（0–1） | Qwen 族 ≥0.97，GPT-2 ≥0.92，未知架构 ≈0.30 |
| `user_confirmation_required` | 是否需要用户确认 | `False`（已知高置信度） / `True`（未知/低置信度，跳过注入等待用户确认） |
| `source` | 识别来源 | `gguf_metadata` / `weights_names` / `weights+config` |

### 3.4 硬约束合规性核查

| 硬约束 | 核查项 | 结果 |
|---|---|---|
| L22 | W_I（工作记忆权重）不注入外部权重，必须随机初始化 | ✅ 通用映射表中**无任何 `w_i` / `w_o` 条目**；dynamic._load_seed_layers 仅按指纹配置超参，不向 W_I 注入值 |
| L36 | n_layers 硬上限 = 6 | ✅ `build_universal_mapping()` 中 `n_layers = min(int(fingerprint.get("num_layers", 1)), 6)` |
| L13 | 激活状态报告 + 优雅降级 | ✅ 未知架构 → `user_confirmation_required=True` → dynamic 跳过注入 + 记录告警（不是静默 try/except） |

---

## 四、Phase 2 执行证据

### 4.1 代码产物清单

| 子任务 | 代码文件 | 核心 API |
|---|---|---|
| 跨架构投影层模块 | [cross_arch_proj.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/cross_arch_proj.py) | `CrossArchitectureProjection(target_dim)` — needs_projection / project_weight / project_state_dict / _numpy_fallback_project / get_stats |
| 投影触发逻辑集成 | [dynamic.py L1114-L1206](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L1114-L1206) | _load_seed_layers 注入循环：shape 匹配→直接注入，shape 不匹配→project_weight 自动投影 |
| 投影层注册为可训练 | [cross_arch_proj.py L218-L225](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/cross_arch_proj.py#L218-L225) | `_auto_trainables[f"proj_{arch}_{src}_to_{tgt}_{suffix}"] = proj`（硬约束 L13） |

### 4.2 验证脚本结果

```
[IMP OK]   cross_arch_proj: CrossArchitectureProjection 投影 896→1024 成功
    shape=(1024, 896)
    stats={'projections_created': 1, 'projections_reused': 0,
           'tensors_projected': 1, 'tensors_skipped_same_dim': 0,
           'active_projections': 1}
```

### 4.3 投影初始化策略

| 情况 | 初始化方式 | 说明 |
|---|---|---|
| source_dim == target_dim | `eye_`（近似恒等映射） | 理论上不需要投影，但保持一致性 |
| source_dim < target_dim | eye 填充 + Kaiming 补充 | 升维：保留原始信息 + 随机初始化新增维度 |
| source_dim > target_dim | Kaiming 均匀 | 降维：随机投影保留最大信息量 |
| torch 不可用/stub 环境 | numpy 截断/零填充 | 降级方案，保证不崩溃 |

### 4.4 投影层缓存与复用

同一 `(source_dim, target_dim, param_suffix)` 组合只创建一个投影层并缓存：
- `q_proj` / `k_proj` / `v_proj` / `o_proj` 各有独立投影层（suffix 区分）
- 同一 `q_proj` 的所有 6 层共享一个投影层（因为 source→target 维度一致）
- 统计：`projections_created` vs `projections_reused` 反映缓存命中率

---

## 五、与双脑体 / 预训练种子链路的联动

### 5.1 在双脑体工作流中的位置（左脑构建者）

```
双脑体主循环 _run_dual_brain_workflow
    └─→ _builder_process（左脑，构建者）
            ├─→ 扫描用户 GGUF
            ├─→ 【本案例 Phase 1】ArchitectureFingerprint.identify() → 判定架构族
            ├─→ 【本案例 Phase 1】build_universal_mapping(fingerprint) → 权重名映射
            ├─→ 【本案例 Phase 2】shape 不匹配时 CrossArchitectureProjection → 投影适配
            ├─→ 【本案例 Phase 3】SelfAssemblingModel.assemble_from_fingerprint() → 自动装配
            ├─→ 通过 BuilderResultTract 把构建结果发给右脑
            └─→ _reviewer_process（右脑，审查者）→ ReviewerFeedbackTract 回传修正
```

### 5.2 在预训练种子链路中的位置（顶层联动总纲）

```
预训练种子到全脑落地专项方案联动总纲
    ├─→ 预训练种子三版本世代化叠加（已完成）
    ├─→ 能力参数扩散（Phase 2 待执行）
    ├─→ 全脑架构整合（已完成）
    ├─→ 双脑体工作流分工（Phase 1-2 已落地）
    │       └─→ 【本案例】自组装能力补齐 ← 构建者的「扫描→映射→自组装」能力底座
    ├─→ 时空分片加载（大权重时分片）
    └─→ 大模型低内存流式加载（远期，权重 ≥5GB 时触发）
```

---

## 六、Phase 3 执行证据

### 6.1 代码产物清单

| 子任务 | 代码文件 | 核心 API |
|---|---|---|
| 架构驱动装配方法 | [model.py L355-L477](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L355-L477) | `SelfAssemblingModel.assemble_from_fingerprint(fingerprint) → report` |
| 层重建方法 | [model.py L479-L605](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L479-L605) | `SelfAssemblingModel._rebuild_transformer_layers(old_layers)` |
| dynamic 集成调用 | [dynamic.py L1117-L1157](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L1117-L1157) | _load_seed_layers 权重注入前遍历组件 → assemble_from_fingerprint |

### 6.2 验证脚本结果

```
[IMP OK]   SelfAssemblingModel: assemble_from_fingerprint(fingerprint) + _rebuild_transformer_layers 均存在且可调用
```

### 6.3 装配策略

| 指纹字段 | 装配逻辑 | 硬约束 |
|---|---|---|
| `hidden_dim` | `target_d_model = min(fp_hidden, 1024)` | 硬件上限 1024 |
| `num_layers` | `target_n_layers = max(1, min(fp_layers, 6))` | **L36: ≤6** |
| `num_heads` | 确保 d_model % n_heads == 0，否则递减 | 整除约束 |
| `vocab_size` | `min(fp_vocab, hw_max_vocab)` | GPU: 200K / CPU: 50K |

### 6.4 层重建策略

| 模块 | 重建？ | 原因 |
|---|---|---|
| embedding | ✅ 重建 | vocab_size 和 d_model 可能变化 |
| core_encoder | ✅ 重建 | d_model / n_heads / n_layers 可能变化 |
| lm_head | ✅ 重建 | vocab_size 和 d_model 可能变化 |
| sensory_encoder/decoder | ✅ 重建 | sensory_dim = d_model * 2 可能变化 |
| cognitive_to_language | ✅ 重建 | d_model 可能变化 |
| vision_encoder | ❌ 保留 | 不依赖 d_model 重建 |
| audio_encoder | ❌ 保留 | 不依赖 d_model 重建 |
| MoE | ⚠️ 条件保留 | d_model 匹配则保留，否则重建 |

---

## 七、全部完成后的后续方向

| 方向 | 说明 |
|---|---|
| 端到端验证 | 用户提供真实 GGUF 样本路径时，在 `_tmp_verify_brains.py` 追加端到端注入+forward 烟雾测试 |
| 投影层训练 | 确保 `_auto_trainables` 中投影层参数被优化器收集（已有 `_collect_trainable_params` 支持） |
| 双脑体联动 | 左脑构建者调用 assemble_from_fingerprint → 投影注入 → BuilderResultTract 发给右脑审查 |
