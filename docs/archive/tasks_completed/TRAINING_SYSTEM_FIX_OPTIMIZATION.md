> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 训练系统修复与优化专项文档

> **版本**: v5.0
> **日期**: 2026-07-18
> **状态**: 🟢 核心问题已修复 + 架构适配层 + 模型驱动组装 + 自适应限制已实现
> **范围**: 种子模型注入、架构适配层、模型驱动组装、教师服务、自适应扫描限制

---

## 一、问题清单与优先级

### P0 阻塞问题

| ID | 问题 | 影响 | 状态 |
|:--:|------|------|:----:|
| P0-1 | 种子模型搜索路径未解析为绝对路径 | hybrid 模式降级为 realtime，从零开始训练 | ✅ 已修复 |
| P0-2 | 种子模型选择逻辑错误（选了架构不匹配的GGUF） | 权重注入失败，训练从零开始 | ✅ 已修复 |
| P0-3 | safetensors 单文件提取不支持 | 同架构 safetensors 权重无法加载 | ✅ 已修复 |

### P1 功能问题

| ID | 问题 | 影响 | 状态 |
|:--:|------|------|:----:|
| P1-1 | `train_e2e.py` 引用不存在的 `TiandaoCoreModel` | 端到端训练脚本无法运行 | ✅ 已修复 |
| P1-2 | `FeedbackAdaptiveScheduler` 未定义 | 拓扑执行器初始化失败，回退硬编码 | ✅ 已修复 |
| P1-3 | `train_meditation_os.py` 导入路径错误 | 冥想操作系统训练脚本无法运行 | ✅ 已修复 |
| P1-4 | 种子模型扫描无数量限制（内存溢出风险） | RAM 不足时可能 OOM | ✅ 已修复 |
| P1-5 | 教师模型硬编码（granite/qwen/llama） | 不随 Ollama 服务动态变化 | ✅ 已修复 |
| P1-6 | 多教师数量硬编码 `max_teachers=4` | 无法根据 RAM 自适应 | ✅ 已修复 |

### P2 优化问题

| ID | 问题 | 影响 | 状态 |
|:--:|------|------|:----:|
| P2-1 | 层配置未注入（大量警告） | 组件使用默认配置而非优化配置 | ⏳ 待修复 |
| P2-2 | 梯度张量转标量警告 | 不影响正确性，但可能影响梯度传播 | ✅ 已修复 |
| P2-3 | bootstrap 初始化慢（15.8s） | 启动延迟高 | 🔍 分析中 |

---

## 二、P0-1: 种子模型搜索路径问题

### 根因分析

**位置**: [bootstrap.py:189](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py#L189)

**问题**:
- 配置中的搜索路径是相对路径：`["./", "./data/seeds/", "./data/weights/"]`
- 原代码使用 `parents[5]` 计算项目根目录，层级错误
- 正确的项目根应该是 `parents[7]`（从 bootstrap.py 往上 7 层

**修复方案**:
- 将 `parents[5]` 改为 `parents[7]`
- 搜索路径统一使用 `PROJECT_ROOT` 常量（优先从 path_constants 导入）

---

## 三、P0-2: 种子模型选择逻辑错误

### 问题描述

**现象**: hybrid 模式下，系统能扫描到种子模型，但注入失败（"⚠️ 注入未生效: None"）

### 根因分析

通过诊断发现三层问题：

1. **架构完全不匹配**:
   - GGUF 模型（Qwen3.5-0.8B）：标准 Transformer Decoder，24层×1024维，词表248K
   - SelfAssemblingModel：自组装多模态认知架构，core_encoder+多模态编码器，128维，词表821
   - 两者参数名、维度、架构完全不同，无法直接注入

2. **模型选择逻辑错误**:
   - `scan_pretrained_models` 按文件名排序，第一个是 `mmproj-Qwen...gguf`
   - bootstrap 直接选 `_models[0]`，导致选了完全不匹配的 GGUF
   - 而同架构的 safetensors 排在后面，从未被尝试

3. **可用的同架构权重**:
   - `self_assembling_model_v1.0.0.safetensors`：匹配 66/86 个参数（76.7%）
   - `tiandao_main_lm_test.safetensors`：匹配 50/86 个参数（52.3%）

### 修复方案

在 [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) 中新增：

1. **`evaluate_model_compatibility()`** — 评估模型文件与目标模型的架构匹配度
   - 自动检测格式（gguf/safetensors/pytorch）
   - 读取候选模型的 key 和 shape
   - 与目标模型对比，计算匹配度评分

2. **增强 `scan_pretrained_models()`** — 支持按匹配度排序
   - 新增 `model` 参数：传入目标模型实例
   - 新增 `sort_by_match` 参数：是否按匹配度排序
   - 有 model 参数时，先逐个评估匹配度，再从高到低排序
   - 无 model 参数时，按文件大小从大到小排序

3. **bootstrap 逻辑升级**:
   - 扫描时传入 `model=self.model`，自动按匹配度排序
   - 输出每个模型的匹配度百分比
   - 匹配度 < 10% 时，跳过直接注入，标记为"教师模型仅作蒸馏用"
   - 匹配度 ≥ 10% 时，正常注入

### 验证结果:
```
🌱 预训练种子注入 (hybrid模式)
  发现 6 个模型: self_assembling_model_v1.0.0(safetensors, match=77%), ...
  选用: self_assembling_model_v1.0.0 (safetensors None, 5.7MB, match=77%)
  ✅ 注入成功: 66/74 张量 (1,505,053 参数)
```

---

## 四、P0-3: safetensors 单文件提取不支持

### 根因分析

**位置**: [extractors.py:21](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/extractors.py#L21)

`extract_huggingface()` 假设 `model_path` 是一个**目录**（包含 config.json 和 safetensors 文件）。
当传入单个 `.safetensors` 文件路径时，把文件路径当目录处理，什么也没提取到。

### 修复方案

在 `extract_huggingface()` 开头增加单文件支持：

```python
if p.is_file():
    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        # 单个 safetensors 文件直接加载
    elif suffix in (".pt", ".pth", ".bin"):
        # 单个 PyTorch checkpoint 文件直接加载
```

---

## 五、P1-1: train_e2e.py 模型引用错误

### 问题描述

`train_e2e.py` 引用不存在的 `TiandaoCoreModel` 类。

### 修复方案

改为使用 `SelfEvolvingOrchestrator`，与当前架构对齐。

---

## 六、P1-2: FeedbackAdaptiveScheduler 未定义

### 问题描述

拓扑执行器初始化失败：`name 'FeedbackAdaptiveScheduler' is not defined`

### 修复方案

- 在 `feedback.py` 中增加别名 `FeedbackAdaptiveScheduler = AdaptiveScheduler`
- 在 `executor.py` 中增加正确的 import

---

## 七、P2-1: 层配置注入未打通（待修复）

### 问题描述

大量警告：`使用默认层配置，建议通过 layer_config 参数注入配置`

### 根因分析

- 配置文件 `configs/training/component_layer_configs.yaml` 存在
- 但 wiring_rules 中组件初始化的 `init_args` 不包含 `layer_config`
- BootstrapWiringAdapter 实例化组件时没有自动从配置文件读取 layer_config

### 修复思路（待实施）

1. 在 BootstrapWiringAdapter 中增加 layer_config 自动加载逻辑
2. 读取 `component_layer_configs.yaml`
3. 根据组件名匹配对应的 layer_config
4. 实例化时自动传入 `layer_config=...`

---

## 八、P2-2: 梯度张量转标量警告

### 问题描述

`brain_core.py:285` 出现警告：
```
UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.clone()...
```

### 修复方案

在转标量前使用 `.detach()` 分离梯度：

**位置**: [brain_core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/brain_core.py)

- 动作选择的 probs → `probs_detached = probs.detach()`
- 策略熵计算 → `probs_for_entropy = probs.detach()`

---

## 九、架构适配层（v3.0 新增）

### 背景

用户质疑：**"模型架构不是号称可以自适应吗？为什么加载不进去？"**

调研发现 SelfAssemblingModel 的"自组装"只对**硬件**自适应（GPU/RAM/NPU），不对**输入模型**自适应。GGUF 大模型（Qwen3.5-0.8B, 1024D, 248K 词表）与 SelfAssemblingModel（128D, 821 词表）架构完全不兼容。

### 设计

在 [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) 中新增架构适配层，实现跨架构降维注入：

```
外部模型 (1024D, 248K vocab)
    ↓
预处理: QKV 拆分 + 多层→单层 (blk.N → 单层)
    ↓
语义映射: token_embd → embedding, attn_q → W_Q, ffn_gate → ff1, ...
    ↓
维度适配: SVD 降维 (1024→128), 截取 (248K→821), 填充
    ↓
load_state_dict(strict=False)
```

### 核心函数

| 函数 | 作用 |
|------|------|
| `_preprocess_external_state_dict()` | QKV 合并矩阵拆分 + 多层 blk.N 只保留第 0 层 |
| `_build_semantic_key_mapping()` | 基于 attention/ffn/norm 等语义模式匹配参数名 |
| `_adapt_weight_to_shape()` | SVD 降维 / 截取 / 填充，适配维度差异 |
| `adapt_state_dict_to_model()` | 架构适配层主入口，编排上述三步 |
| `evaluate_model_compatibility()` | 评估模型文件与目标模型的架构匹配度 |
| `inject_pretrained_weights()` | 注入入口，新增 `enable_adaptation` 参数 |

### 验证结果

```
[Test 1] Safetensors 同架构注入（基线）
  成功: True, 加载: 66/74 张量 (直接匹配)

[Test 2] GGUF 跨架构降维注入（架构适配层）
  成功: True, 加载: 11/154 张量 (全部经 SVD 降维)
  统计: {direct:0, mapped:0, adapted:11, skipped:75, failed:0}
```

### bootstrap 逻辑升级

匹配度 < 10% 时不再直接跳过，而是尝试架构适配层降维注入：
- 降维注入成功 → 标记为 `pretrained_adapted_gguf`
- 降维注入失败 → 标记为 `hybrid_teacher_only`（教师蒸馏用）

### 后续计划

| 方案 | 内容 | 状态 |
|------|------|:----:|
| 方案1 | 架构适配层（SVD 降维注入） | ✅ 已完成 |
| 方案2 | 语言区域切换到 hermes_transformer(768D) | ⏳ 待实施 |
| 方案3 | SelfAssemblingModel 支持模型驱动组装 | ✅ 已完成 |
| 方案4 | 自适应扫描限制（基于 RAM 动态计算） | ✅ 已完成 |
| 方案5 | 教师模型从硬编码改为 Ollama 服务发现 | ✅ 已完成 |

---

## 十、方案3: 模型驱动组装（v4.0 新增）

### 背景

方案1 的架构适配层虽然能降维注入，但目标模型维度（128D）与预训练模型（1024D）差距太大，SVD 降维损失严重。方案3 从根源解决：让 SelfAssemblingModel 在创建时就根据预训练模型调整自身架构。

### 设计

```
预训练模型 spec (d_model=1024, n_heads=32, n_layers=24, vocab=248K)
    ↓
硬件能力上限 (RAM=8G → max_d_model=512, max_vocab=16000)
    ↓
模型驱动组装: d_model=512, n_heads=32, n_layers=6, vocab=16000
    ↓
权重注入: 1024→512 SVD 降维（比 1024→128 损失小得多）
```

### 改动文件

| 文件 | 改动 |
|------|------|
| [model.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py) | `__init__` 增加 `model_spec` 参数；硬件上限保护；多层 core_encoder |
| [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) | 新增 `extract_model_spec()` 从模型文件提取架构规格 |
| [bootstrap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py) | 创建模型前先扫描预训练模型，提取 spec 传入 |

### 组装规则

| 参数 | 预训练 spec | 硬件上限 | 最终值 | 逻辑 |
|------|------------|---------|--------|------|
| d_model | 1024 | 512 (RAM>8G) | **512** | 取硬件上限内最大值 |
| n_heads | 32 | - | **32** | 保持，确保整除 d_model |
| n_layers | 24 | 6 | **6** | 上限 6 层 |
| vocab | 248K | 16K (RAM>8G) | **16000** | 取 min |

### 验证结果

```
[Step 2] 提取架构 spec
  原始 d_model: 1024, n_heads: 32, n_layers: 2, vocab: 248320

[Step 3] 模型驱动组装
  组装模式: model_driven
  d_model: 1024 → 512
  n_heads: 32 → 32
  n_layers: 2 → 2
  vocab_size: 248320 → 16000
  总参数: 34,929,846

对比（硬件驱动）:
  d_model: 128, n_heads: 2, vocab: 821
  总参数: 1,550,247

[Step 4] 权重注入: 16 个张量经 SVD 降维成功
[Step 5] forward: 输出正常，无 NaN
```

### 效果对比

| 指标 | 硬件驱动（之前） | 模型驱动（现在） | 提升 |
|------|:--------------:|:--------------:|:----:|
| d_model | 128 | 512 | 4x |
| n_heads | 2 | 32 | 16x |
| vocab_size | 821 | 16000 | 19x |
| 总参数 | 1.55M | 34.9M | 22x |
| 权重注入 | 11 个 | 16 个 | 45%↑ |
| SVD 降维损失 | 1024→128 (87.5%) | 1024→512 (50%) | 大幅减少 |

---

## 十一、方案4: 自适应扫描限制（v5.0 新增）

### 背景

用户指出：**"怎么会没有限制呢？系统或者说硬件设施本身支持不了那么多模型，必须要做出一定的限制。"**

之前 `scan_pretrained_models` 没有数量限制，扫描到多少就返回多少，RAM 不足时可能导致 OOM。

### 实现

在 [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) 中新增：

**`calculate_max_models(ram_mb, avg_model_gb, reserve_ratio, max_limit)`**：
- 可用内存 = RAM × (1 - reserve_ratio)
- max_models = 可用内存 / avg_model_gb
- 最终取 [1, max_limit] 范围内
- 默认 `avg_model_gb=1.0`, `reserve_ratio=0.6`, `max_limit=8`

**`scan_pretrained_models(..., max_models=None, ram_mb=None)`**：
- `max_models=None` 时自动调用 `calculate_max_models()`
- 排序后截断到 max_models 个

### RAM 自适应表

| RAM | max_models |
|-----|:----------:|
| 4GB | 1 |
| 8GB | 3 |
| 16GB | 6 |
| 32GB | 8（上限） |
| 64GB+ | 8（上限） |

### 配置

在 [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) 的 `seed_model` 段新增：
```yaml
seed_model:
  max_models: 0   # 0 = 自动根据 RAM 计算
```

---

## 十二、方案5: 教师模型服务发现（v5.0 新增）

### 背景

用户指出：**"教师模型为什么是硬编码呢？那是从欧拉马模型那边拉取过来服务的。在圆桌空间协议当中。在系统层提供这个教育服务。用来教育项目模型的。"**

之前的问题：
1. 教师模型名硬编码（granite4.1:8b, qwen2.5:7b, llama3.1:8b）
2. `max_teachers=4` 硬编码
3. 不随 Ollama 服务动态变化

### 改造

**5.1 多教师数量自适应**

[MultiTeacherManager._calc_max_teachers()](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/teaching/multi/teacher/manager.py)：
- 可用内存 = RAM × 0.3（留 70% 给系统+训练+学生模型）
- 每个教师平均占 4GB
- max_teachers = 可用内存 / 4GB
- 范围 [1, 8]

| RAM | max_teachers |
|-----|:------------:|
| 4GB | 1 |
| 8GB | 1 |
| 16GB | 1 |
| 32GB | 2 |
| 64GB | 4 |

**5.2 移除硬编码默认教师**

删除 `_default_teachers` 列表，完全走 Ollama `/api/tags` 服务发现。

**5.3 单教师也走服务发现**

[DistillationTrainer.boot()](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/distill_trainer.py) 中 `teacher_model="auto"` 时：
- 调用 Ollama `/api/tags` 获取所有模型
- 按大小排序，选最大的那个
- Ollama 不可用时回落到 `granite4.1:8b`

**5.4 配置化**

在 [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) 新增 `teacher_service` 段：
```yaml
teacher_service:
  enabled: true
  provider: ollama
  ollama_url: http://localhost:11434
  auto_discover: true
  max_teachers: 0         # 0 = 自动根据 RAM 计算
  min_size_gb: 0.5
  ensemble_method: weighted_average
  fallback_enabled: true
  cache_enabled: true
  role_mapping:
    primary: "主力教师（≥13B）"
    secondary: "辅助教师（7-13B）"
    diversity: "多样性教师（<7B）"
    specialist: "专科教师"
```

### 验证结果

```
Ollama 服务: ✅ 运行中
发现 8 个模型:
  - gemma4:e2b (7.2 GB)
  - qwen3.5:latest (6.6 GB)
  - ibm/granite4.1:8b (5.3 GB)
  - granite4.1:8b (5.3 GB)
  - llama3.1:8b (4.9 GB)
  - llava:latest (4.7 GB)
  - qwen2.5:7b (4.7 GB)
  - qwen2.5:7b-instruct (4.7 GB)

RAM 自适应: 32GB → max_teachers=2
```

---

## 十三、修复进度

| 任务 | 优先级 | 状态 |
|------|:------:|:----:|
| P0-1: 种子模型搜索路径 | P0 | ✅ 已修复 |
| P0-2: 种子模型选择逻辑（匹配度排序） | P0 | ✅ 已修复 |
| P0-3: safetensors 单文件提取支持 | P0 | ✅ 已修复 |
| P0-4: 架构适配层（跨架构降维注入） | P0 | ✅ 已完成 |
| P0-5: 模型驱动组装（model_spec 参数） | P0 | ✅ 已完成 |
| P1-1: train_e2e.py 修复 | P1 | ✅ 已修复 |
| P1-2: FeedbackAdaptiveScheduler | P1 | ✅ 已修复 |
| P1-3: train_meditation_os.py 导入 | P1 | ✅ 已修复 |
| P1-4: 种子模型自适应扫描限制 | P1 | ✅ 已修复 |
| P1-5: 教师模型硬编码 → 服务发现 | P1 | ✅ 已修复 |
| P1-6: 多教师数量硬编码 → RAM 自适应 | P1 | ✅ 已修复 |
| P2-1: 层配置注入 | P2 | ⏳ 待执行 |
| P2-2: 梯度警告 | P2 | ✅ 已修复 |
| P2-3: bootstrap 性能优化 | P2 | 🔍 分析中 |

---

## 十四、验证标准

修复完成后需验证：
- [x] hybrid 模式正常加载种子模型（不再降级）
- [x] 同架构 safetensors 注入成功（匹配度 77%，66/74 张量）
- [x] 跨架构 GGUF 降维注入成功（11 个张量经 SVD 降维）
- [x] 模型驱动组装：d_model 128→512，参数 1.55M→34.9M
- [x] 模型驱动组装后权重注入 16 个张量成功
- [x] forward 输出正常无 NaN
- [x] train_meditation_os.py 可正常运行
- [x] train_e2e.py 可正常运行
- [x] 拓扑执行器初始化无报错
- [x] 种子模型自适应扫描限制（基于 RAM 动态计算）
- [x] 教师模型从 Ollama 服务发现（不再硬编码）
- [x] 多教师数量 RAM 自适应（32GB → 2 个）
- [ ] 层配置警告减少/消除
- [x] 训练损失正常下降（有预训练基础）

---

## 十五、关于种子模型的说明

### 已下载的模型

| 模型文件 | 格式 | 大小 | 用途 |
|---------|------|------|------|
| `Qwen_Qwen3.5-0.8B-Q3_K_M.gguf` | GGUF Q3_K_M | 494MB | 教师模型（知识蒸馏用） |
| `mmproj-Qwen_Qwen3.5-0.8B-f16.gguf` | GGUF F16 | 195.5MB | 多模态投影（教师用） |
| `self_assembling_model_v1.0.0.safetensors` | safetensors | 5.7MB | 同架构种子（直接注入） |
| `tiandao_main_lm_test.safetensors` | safetensors | 3.3MB | 同架构备选 |

### hybrid 模式的真实含义

hybrid 模式不是"直接加载 GGUF 大模型直接当权重用，而是：

1. **同架构 safetensors** → 直接注入权重作为冷启动（76.7%匹配）
2. **GGUF 大模型** → 作为教师模型，用于知识蒸馏（指导小模型学习大模型的输出分布）

这样设计是"预训练模型的价值在于：
- 小模型有基础权重：快速启动
- 大模型：提供知识蒸馏的监督信号
- 两者结合：既有冷启动 + 持续进化

---

*最后更新: 2026-07-18*
