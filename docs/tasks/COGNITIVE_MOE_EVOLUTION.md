# 认知域 MoE 演进方向 — 第三方项目分析与天道系统映射

**日期**: 2026-07-30  
**关联**: [INJECTION_UNIFICATION_CASE.md](INJECTION_UNIFICATION_CASE.md) · [WEIGHT_SHARD_PERSISTENCE_CASE.md](WEIGHT_SHARD_PERSISTENCE_CASE.md)  
**前置条件**: 天道系统当前模型为 dense 全激活，4头 transformer（Q+K+V+I），无 MoE 路由。MoE 在模型规模 > 1B 后才有收益，当前阶段（~100M）暂不实现，但需提前设计认知域映射架构。

---

## 1. 第三方项目扫描结果

`services/third_party/` 目录下共 40+ 个项目，经筛选后 **3 个项目** 与天道系统的 MoE / 稀疏激活 / 专家路由演进方向高度相关。

### 1.1 colibri — 最值得深度借鉴（★★★★★）

**项目**: `services/third_party/colibri-main/`  
**定位**: 纯 C 实现的 MoE 推理引擎，744B GLM-5.2 在 25GB RAM 上运行  
**核心**: `c/glm.c`（单文件引擎，零依赖）+ `c/olmoe.c`（OLMoE 支持）

| 设计亮点 | 天道系统可借鉴点 |
|---------|---------------|
| **19,456 专家流式加载** — 总参数 744B，每 token 只激活 ~40B（5.4%），其余专家驻留磁盘按需流式加载 | 天道已有 delta 增量差异 + 空间分片（P4-fix），天然适配"按需加载基线+差异"的三维存储。未来认知域专家可直接映射为 delta 分片。 |
| **三级存储层级** VRAM → RAM → NVMe，专家按路由热图自动晋升/降级 | 天道 `CognitiveWeightStack` 的世代堆栈 + `WeightSharder` 分片，可直接引入"热世代驻留内存、冷世代流式加载"的层级策略。 |
| **学习缓存 `.coli_usage`** — 记录每轮对话的专家路由热图，自动 pin 最热专家；越用越快 | 与天道 "认知梯度 + 世代叠加" 理念完全契合。意图分布（I头输出）可作为热图输入，高频认知域专家自动常驻。 |
| **路由可预测性 71.6%** — 下一层路由可提前一层预测，配合 PILOT prefetch 隐藏加载延迟 | 天道的 `IntentAwareWrapper` 已有动量平滑（momentum=0.9），可扩展为"意图路由预测"，提前加载下一认知域所需 delta。 |
| **专家图谱（Expert Atlas）** — 13,260 个专家按主题聚类（诗歌、法律、中文、SQL...），亮度 = 路由热度 | 天道 I头已有 20 类意图分类。可将"意图类别"直接映射为"认知域专家"，形成显式可解释的专家分工（而非数据驱动的隐式分工）。 |
| **路由算法透明** — `sigmoid(x·W_e + bias)` → `choice = logit + bias` → top-K → 可选 TOPP 截断 | 天道可直接复用该路由公式，将 `x` 替换为 I头输出的意图分布向量，`W_e` 为认知域专家的意图亲和权重矩阵。 |

**关键发现 — 专家专业化分布**（来自 `tools/expert_atlas/README.md`）：

- 仅 **7.9%** 专家是强专家（spec ≥ 0.5），**92%** 是通才
- 专业化随深度递增：layer 3 ≈ 0.07（token/语法级）→ layers 18-58 ≈ 0.19-0.27（语义级）
- **验证稳定性 96.7%**（leave-one-prompt-out）——专家分工是稳定的主题属性，不是 prompt 措辞的 artifact

→ 这直接支持天道的"认知域分层"假设：**浅层通用（所有认知域共享），深层专用（按意图路由到不同认知域专家）**。

**代码引用**:
- 路由算法参考: [test_router_cuda.cu#L22-L42](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/colibri-main/c/tests/test_router_cuda.cu#L22-L42)（sigmoid → bias-augmented top-K → TOPP → norm_topk）
- 专家图谱工具: [tools/expert_atlas/](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/colibri-main/c/tools/expert_atlas/)（probe → analyze → validate 的完整测量流水线）
- 三级存储/流式加载: [README.md §The idea](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/colibri-main/README.md#L63-L91)

### 1.2 airllm — 工程参考价值（★★★☆☆）

**项目**: `services/third_party/airllm-main/`  
**定位**: PyTorch 层级别逐层/逐 expert 流式加载，大模型在小显存上运行

| 设计亮点 | 天道系统可借鉴点 |
|---------|---------------|
| **逐层加载** — 任意时刻 GPU 上只有一层，VRAM 需求取决于层大小而非模型总大小 | 天道已有分片（<500MB），可引入"当前推理只加载活跃世代 + 活跃认知域"的逐层策略。 |
| **MoE 逐 expert 流式** — Kimi K3 (2.8T) 在 4GB 显存运行，每次只加载路由到的 expert | 验证天道 delta+分片方案在 MoE 场景下的可行性。 |
| **Prefetch 重叠** — 加载与计算重叠，10% 速度提升 | 天道加载链（manifest → chain校验 → 分片合并 → delta重建 → blend）可引入异步 prefetch。 |

**代码引用**:
- 逐层加载入口: [README.md §Tiny GPU, huge models](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/airllm-main/README.md#L277-L290)

### 1.3 exo — 分布式参考价值（★★☆☆☆）

**项目**: `services/third_party/exo-main/`  
**定位**: 跨设备分布式 AI 推理（手机+笔记本+服务器协同）

| 设计亮点 | 天道系统可借鉴点 |
|---------|---------------|
| **设备间模型分片 + 路由** — 根据设备算力自动分配层/专家 | 天道未来多脑区部署时，可将不同认知域专家分配到不同设备（如语言中枢在本地，视觉中枢在云端）。 |
| **节点选举 + 故障容错** — 动态发现可用设备，掉线自动重路由 | 天道多脑区编排器可参考其选举/容错机制。 |

**代码引用**:
- 路由模块: [src/exo/routing/router.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/exo-main/src/exo/routing/router.py)
- 节点放置: [src/exo/master/placement.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/exo-main/src/exo/master/placement.py)

### 1.4 其他项目（暂不相关）

| 项目 | 内容 | 评估 |
|-----|------|------|
| microGPT-main | 82M 参数极简 GPT | 学习价值 > 工程价值，规模太小无 MoE |
| DeepSpec-main | train.py / eval.py | 通用训练脚本，无 MoE 特色 |
| GenericAgent-main | ga.py 通用智能体 | 高层 agent 框架，无底层路由机制 |
| A2A-main | Agent-to-Agent 协议 | 通信协议层，与 MoE 无关 |
| MNN / LiteRT | 端侧推理框架 | 推理后端，天道已有 PyTorch 路线 |

---

## 2. 天道系统 vs 第三方：核心差异

| 维度 | colibri / Kimi K3（传统 MoE） | 天道系统（认知域 MoE 演进方向） |
|-----|------------------------------|-------------------------------|
| **路由依据** | token 内容相似度 → `Linear(d, E) → softmax → top-K` | **意图类别分布**（I头 `IntentClassificationHead` 输出 softmax）→ 认知域亲和权重矩阵 → top-K |
| **专家分工** | 数据驱动的**隐式分工**（19,456 个专家，只有 7.9% 可解释） | **显式认知域分工**（语言、视觉、逻辑、记忆、情感…），每个域对应一个可解释的 delta 堆栈 |
| **共享基础** | 2 个共享 FFN + 注意力密集部分 | **I头 + 基础语言中枢**始终激活，其余认知域按需路由 |
| **存储形态** | 完整权重文件（int4 容器）+ 专家按需流式 | **delta 增量差异 + 空间分片**（P4-fix），每认知域 = 基线 + 该域的 delta 链 |
| **学习机制** | `.coli_usage` 记录专家路由热图，LRU + pin 热专家 | **认知梯度堆栈**（CognitiveWeightStack）记录每代 delta，blend 加权融合形成整体态 |
| **可解释性** | 专家图谱（Atlas）是**事后测量**（probe → analyze → validate） | **意图分类天然可解释**（query_weather、device_control 等 20 类），路由决策可直接读出 |
| **安全校验** | 容器级完整性（mirror 校验） | **分片级 chain_hash + 聚合 sha**（10层校验），篡改任何单分片 → chain 断裂 |

---

## 3. 认知域 MoE 架构设计（未来演进）

### 3.1 架构总览

```
                        ┌─────────────────────────────────────┐
                        │     天道系统：认知域 MoE（未来版）     │
                        └─────────────────────────────────────┘

   输入 token ──→ IntentClassificationHead(I头) ──→ softmax(意图分布)
                                                        │
                                                        ▼
                              ┌─────────────────────────────────┐
                              │   认知域亲和权重矩阵 W_domain     │
                              │   [N_intent × N_cognitive_domain]│
                              │   可学习，冷启动时按先验初始化      │
                              └─────────────────────────────────┘
                                                        │
                      ┌───────────────┬───────────────┬──────────────┐
                      ▼               ▼               ▼              ▼
               ┌──────────┐    ┌──────────┐    ┌──────────┐   ┌──────────┐
               │ 语言中枢  │    │ 视觉中枢  │    │ 逻辑中枢  │   │ 记忆中枢  │
               │ (始终激活)│    │ (按需)   │    │ (按需)   │   │ (按需)   │
               └──────────┘    └──────────┘    └──────────┘   └──────────┘
                    │                │               │              │
                    ▼                ▼               ▼              ▼
               ┌─────────────────────────────────────────────────────────┐
               │   每个认知域 = 独立的 CognitiveWeightStack（世代 delta）  │
               │   基线: 通用能力 (shared)                                │
               │   delta: 该认知域在各世代的差异积累                        │
               │   加载时: 基线 + 该域 active 世代的 delta 叠加 → blend     │
               └─────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                           ┌────────────────┐
                           │  blend 整体态   │  ← 等价于传统模型"整体加载"
                           │  (weighted_sum) │
                           └────────────────┘
                                    │
                                    ▼
                              输出 / 推理
```

### 3.2 路由公式（借鉴 colibri + 天道 I头）

```python
# 来自 colibri 的路由算法（test_router_cuda.cu 参考）
# 适配天道：将 token 特征 x 替换为意图分布 intent_dist

def cognitive_domain_route(intent_dist: Tensor,  # [batch, N_intent]
                           W_domain: Tensor,      # [N_intent, N_domain]
                           bias_domain: Tensor,   # [N_domain]
                           top_k: int = 2,
                           topp: float = 0.0) -> Tuple[Tensor, Tensor]:
    """
    intent_dist: I头输出的 softmax 意图分布（含动量平滑 + 认知能量温度调节）
    W_domain: 意图→认知域的亲和权重矩阵（可学习）
    bias_domain: 认知域偏置（类比 colibri 的 bias-augmented top-K）
    """
    # 1. 计算每个认知域的亲和分数
    logit = torch.sigmoid(intent_dist @ W_domain + bias_domain)  # [batch, N_domain]
    choice = logit + bias_domain                                   # bias-augmented

    # 2. top-K 选择（始终包含"语言中枢"作为共享域）
    #    语言中枢 = index 0，强制 always active
    values, indices = torch.topk(choice, k=top_k, dim=-1)
    # 确保语言中枢在 indices 中（若不在则替换最低分）

    # 3. 可选 TOPP 截断（累积概率阈值，减少边缘域激活）
    if topp > 0 and topp < 1:
        sorted_v, sorted_i = torch.sort(values, descending=True, dim=-1)
        cumsum = torch.cumsum(sorted_v, dim=-1)
        mask = cumsum <= topp * cumsum[:, -1:]
        Keff = mask.sum(dim=-1) + 1  # 有效域数

    # 4. 归一化路由权重
    weights = F.softmax(values, dim=-1)  # norm_topk

    return indices, weights  # indices=[batch, Keff], weights=[batch, Keff]
```

### 3.3 认知域专家的存储形态

每个认知域 = 独立的 `CognitiveWeightStack`，共享同一套基线（通用能力）：

```
data/weights/cognitive_domains/
├── manifest.json                    # 全局 chain_hash 链（跨认知域）
├── shared/
│   └── baseline.safetensors         # 通用基线（注意力+嵌入+语言中枢基础 FFN）
│       # 若 >500MB 自动分片: baseline.part_0000/0001...
├── language/                        # 语言中枢（始终激活）
│   ├── manifest.json                # 该域的世代 manifest
│   ├── gen_0001.safetensors         # 基线 = shared/baseline + 语言域特有层
│   ├── gen_0002.delta.safetensors   # delta = gen2 - gen1
│   └── gen_0003.delta.safetensors
├── vision/                          # 视觉中枢（按需）
│   ├── manifest.json
│   ├── gen_0001.safetensors
│   └── ...
├── logic/                           # 逻辑中枢（按需）
│   └── ...
└── memory/                          # 记忆中枢（按需）
    └── ...
```

**加载流程**（借鉴 colibri 流式 + 天道 delta 重建）：

```
1. 路由决策: I头 → softmax → cognitive_domain_route() → [语言, 逻辑]
2. 并行加载:
   - 语言域: shared/baseline + language/gen_0003(delta重建) → blend → 驻留内存
   - 逻辑域: shared/baseline + logic/gen_0002(delta重建) → blend → 驻留内存
   - 视觉域: 未路由 → 不加载（磁盘休眠）
   - 记忆域: 未路由 → 不加载（磁盘休眠）
3. 前向计算: 各域输出按路由权重加权融合 → 最终 hidden state
4. 学习缓存: 更新 .coli_usage 等价物（意图→域热图），高频域自动 pin
```

### 3.4 专家图谱的先天优势

colibri 的 Expert Atlas 是**事后测量**（probe 30 个 prompt → analyze → validate），因为传统 MoE 的 19,456 个专家是不可解释的隐式分工。

天道的认知域是**先天可解释**：

| 对比 | colibri Expert Atlas | 天道认知域 |
|-----|---------------------|-----------|
| 专家数量 | 19,456 | 5~10 个（语言/视觉/逻辑/记忆/情感/运动/听觉…） |
| 分工来源 | 数据驱动，训练后测量 | **意图分类先验定义**，训练前已知 |
| 可解释性 | 7.9% 强专家可贴标签，92% 通才不可解释 | **100% 可解释**，每个域有明确语义 |
| 验证方式 | leave-one-prompt-out (96.7%) | **直接读取 intent_dist 即可知激活了哪些域** |
| 专业化度量 | spec = 1 − H(p(c\|e)) / log C | **域内参数变化率**（delta 稀疏度）直接量化 |

---

## 4. 当前不实现的原因

| 约束 | 详情 |
|-----|------|
| **模型规模太小** | 天道当前 6 层 512 维，参数量 ~100M。MoE 的稀疏激活在 < 1B 时无收益（Router 网络本身有开销，模型太小反而变慢）。 |
| **dense 全激活足够** | 当前 Q/K/V/I 4头全部计算，FFN 也是 dense。这是正确的——在模型规模上来之前，dense 更简单、更稳定、更易调试。 |
| **基础架构未闭环** | 认知梯度（CognitiveWeightStack）、delta 存储、分片安全、层映射注入等基础设施刚建成，需先验证端到端工作流。 |
| **I头意图分类精度未知** | `IntentClassificationHead` 的 20 类意图分类目前未经大规模数据验证，意图分布的可靠性是 MoE 路由的前提。 |

**触发实现条件**（满足任一）：

1. 模型规模 ≥ 1B（专家数量 ≥ 8，每个专家参数量 ≥ 100M 才有稀疏收益）
2. I头意图分类在真实数据上准确率 ≥ 85%
3. 多模态输入（图像/音频）接入，需要视觉/听觉认知域与语言域分离
4. 跨设备部署需求（不同认知域运行在不同硬件上）

---

## 5. 代码级参考清单

### 5.1 可直接复用的算法/设计

| 来源 | 文件 | 可复用内容 | 天道映射位置 |
|-----|------|-----------|------------|
| colibri | [c/tests/test_router_cuda.cu#L22-L42](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/colibri-main/c/tests/test_router_cuda.cu#L22-L42) | sigmoid → bias-augmented top-K → TOPP → norm_topk 路由公式 | `L4_1_models/transformer/variants/cognitive_router.py`（未来） |
| colibri | [c/tools/expert_atlas/analyze.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/colibri-main/c/tools/expert_atlas/analyze.py) | 专家主题亲和度计算 + 专业化度量 spec | `L4_0_engines/analysis/cognitive_domain_profiler.py`（未来） |
| colibri | [README.md §The idea](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/colibri-main/README.md#L63-L91) | 三级存储 + JIT 权重加载 + 学习缓存 | `L2_0_tools/modeling/weights/cognitive_stack.py` 的 `load_from_disk` 可扩展层级策略 |
| airllm | [README.md §Tiny GPU](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/airllm-main/README.md#L277-L290) | 逐层/逐 expert 流式加载的 PyTorch 实现 | `L4_0_engines/infra/storage/layer.py` 的 `AutoShard` 可扩展按需加载 |
| exo | [src/exo/routing/router.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/exo-main/src/exo/routing/router.py) | 分布式节点路由 + 动态发现 | `L5_2_services/orchestrators/`（未来多设备部署时） |

### 5.2 天道系统现有基础（无需外部依赖）

| 组件 | 状态 | 在认知域 MoE 中的角色 |
|-----|------|---------------------|
| [ModularAttention](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/modular_attention.py) | ✅ 已实现 | 注意力基础，认知域共享 |
| [IntentVectorMatrix + IntentClassificationHead](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/intent.py) | ✅ 已实现 | **路由信号源** — 意图分布 → 认知域路由 |
| [IntentAwareWrapper](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/intent.py) | ✅ 已实现 | 动量平滑 + 认知能量温度调节 → 稳定路由输入 |
| [CognitiveWeightStack](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/cognitive_stack.py) | ✅ 已实现 | **认知域存储单元** — 每域独立的世代 delta 堆栈 |
| [save_to_disk / load_from_disk](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/cognitive_stack.py) | ✅ 已实现 | delta 存储 + 自动分片 + 10 层安全校验 |
| [weight_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/weight_registry.py) | ✅ 已实现 | 世代索引持久化，YAML 写回 |
| [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) | ✅ 已实现 | 外部模型参数注入，支持比例映射 + 断点填充 |
| [configs/dimension.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/dimension.yaml) | ✅ 已有 | `transformer.four_head` 配置块，可扩展 `cognitive_moe` 配置 |

---

## 6. 演进路线图

```
Phase 0 (当前): dense 全激活 4头 transformer
                ↓ 模型规模 ≥ 1B 或 多模态接入
Phase 1: 认知域分离（存储级）
         - 每个认知域独立 CognitiveWeightStack
         - 共享基线 + 域特有 delta
         - 路由固定（如：图像输入 → 激活视觉域），无动态路由
                ↓ I头意图分类准确率 ≥ 85%
Phase 2: 意图驱动的动态路由（计算级稀疏）
         - I头输出 → cognitive_domain_route() → top-K 域激活
         - 未路由域不加载、不计算
         - 引入负载均衡 loss（防止所有 token 都路由到语言域）
                ↓ 跨设备部署需求
Phase 3: 分布式认知域（部署级分离）
         - 不同认知域运行在不同设备（本地/云端/边缘）
         - exo 式节点发现 + 故障容错
         - 域间通信通过 delta 差异同步（而非全量权重）
```

---

## 7. 结论

1. **第三方最佳参考 = colibri**：其路由算法（sigmoid+bias top-K）、专家图谱测量方法、三级存储流式加载、学习缓存等设计，与天道系统的 delta 增量差异 + I头意图分类 + 认知梯度堆栈高度契合，可直接映射。
2. **天道系统的核心差异化优势**：传统 MoE 是"数据驱动的隐式分工 + 事后测量解释"，天道是"意图先验的显式分工 + 先天可解释"。I头已有的 20 类意图分类可直接映射为认知域，无需 19,456 个专家的海量 probe 测量。
3. **当前不实现，但架构已预留**：模型规模 (~100M) 尚不足以从 MoE 稀疏激活中获益；但 `CognitiveWeightStack`、`IntentClassificationHead`、delta 分片存储等基础设施已全部就绪，规模上来后可在 1~2 周内完成认知域 MoE 的 Phase 1~2 落地。
4. **下一步**：继续扩大模型规模 + 验证 I头意图分类在真实数据上的准确率，达到触发条件后优先实现 Phase 1（存储级认知域分离）。
