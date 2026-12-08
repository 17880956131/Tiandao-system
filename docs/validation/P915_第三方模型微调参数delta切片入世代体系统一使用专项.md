# P915 第三方模型微调参数 delta 切片入世代体系统一使用专项

> **任务性质：立项探路（只读，零生产改动）——交回拍板**
> 本线只做六项只读探查 + 方案设计，不改 src/configs/scripts 任何生产文件；探针如需验证放 `tmp/`（P297 隔离），本线未跑生产探针。
> **编号闸门**：`python scripts/allocate_p_number.py --next` 权威返回 **915**（P914 已用=硬件自适应增长管理控制；实查 docs/validation 与统一索引均无 P915 文件/登记行，零占用）。
> **关于 P913**：统一索引 P914 登记行明确记载"P913 已被 RTSP 视觉源引用（P898后/R8 文档关联编号）"——即 P913 已被 RTSP 视觉线在关联文档中**引用占用**（非独立 P913 文档，故无 P913_*.md 文件），P914 当时据此避开。本线按规则 M 顺延采用 P915。
>
> **署名（规则 U）**：作者=AI 子代理（受用户委派执行立项探路）；生成模型=豆包 Doubao（具体版本号运行时不可见，不编造版本号）；生成日期=2026-10-29；AI 代理标识=是。

---

## 〇、立项动机（用户拍板原文要点）

- **统一建模是基础**：第三方微调知识必须过「对齐 / 统一表征 / 参数对齐」才能用——依托 P911 unified_latent + 标准层容纳（P226）+ 参数扩散链（P518/P554/P678/P702/P818/P408）。
- **本质价值=减少训练时间**：知识迁移替代从头训练——省掉"学知识本体"的算力，只花"对齐"的算力；净收益=省下的 > 花掉的。
- **最终形态="模型即数据"**：第三方微调知识以 **delta 切片**形式入世代库，共享基底、统一表征出口、可叠加 / 可切换 / 可度量进化；存储从 `GB×N` 降到 `MB×N`。

---

## 一、探查1：第三方权重资产盘点（实查 data/models）

### 1.1 实查文件清单（2026-10-29 全盘 Glob + 尺寸实测）

| 路径 | 文件 | 大小(MB) | 角色 |
|------|------|---------:|------|
| `data/models/llm/qwen_gguf/` | Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | 379.4 | Qwen2 架构种子 |
| `data/models/llm/qwen_gguf/` | Qwen3-0.6B-Q4_K_M.gguf | 461.8 | Qwen3 架构种子 |
| `data/models/llm/qwen_gguf/` | Qwen_Qwen3.5-0.8B-Q3_K_M.gguf | 494.0 | Qwen3.5(SSM 混合) |
| `data/models/gguf/deepseek/` | DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf | 1065.6 | DeepSeek 蒸馏种子 |
| `data/models/gguf/mistral/` | Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf | 2047.1 | Mistral 系种子 |
| `data/models/embedding/` | embeddinggemma-300m-Q4_0.gguf | 265.0 | 嵌入模型（非语言主干） |
| `data/models/gguf/mmproj/` | mmproj-Qwen_Qwen3.5-0.8B-f16.gguf | 195.5 | 视觉投影（多模态侧车） |
| `data/models/gguf/mmproj/` | mmproj-gemma-4-E2B-it-BF16.gguf | 941.1 | 视觉投影 |
| `data/models/gguf/mmproj/` | mmproj-Ministral-3-3B-Reasoning-2512-F16.gguf | 801.4 | 视觉投影 |
| `data/models/gguf/tiandao/` | tiandao-own-v1-Q8_0.gguf | 68.0 | **自研**（非第三方） |

### 1.2 架构差异矩阵（承袭 P191 §6.7 盘点，实值）

| 模型 | d_model | n_layers | head_dim | KV头 | d_ff | vocab |
|------|--------:|---------:|---------:|-----:|-----:|------:|
| Qwen2.5-0.5B | 896 | 24 | 64 | 2 | 4864 | 151936 |
| Qwen3-0.6B | 1024 | 28 | 128 | 2 | 3072 | 151936 |
| Qwen3.5-0.8B | 1024 | 25(SSM混合) | 128 | — | — | 248320 |
| DeepSeek-R1-Distill-1.5B | 1536 | 28 | 128 | 2 | 8960 | 151936 |
| Ministral-3-3B | 3072 | 26 | 128 | — | — | 131072 |

### 1.3 推理侧加载路径（已实测安全，登记可复用）

- **GGUF→模型加载**：`GGUFWeightLoader.load_to_model`（P226 实测 Qwen2.5 290 张量全部加载、0 失败；内部 `map_to_whole_brain_keys` 完成 GGUF→标准键名映射，`strict=False`）。
- **llama.cpp mmap 内存实测**（P910_gguf_mmap_ws，已登记）：
  - Qwen2.5-0.5B-Q4（379MB）：rss `0.017→0.151→峰值0.494→释放0.041 GiB`，mmap 驻留比 0.36（按页映射，非整体驻留）。
  - DeepSeek-1.5B-Q4：峰值 1.61 GiB。
  - 叠加全量训练：8.04–9.16 GiB ≪ 红线 20.43 GiB；释放干净无内存泄漏。
- **结论**：第三方权重"推理侧读入"通道已安全，可直接复用，无需重造。

---

## 二、探查2：世代 delta 机制现状（现有 vs 缺口）

### 2.1 现有三件套（实查代码/配置）

| 机制 | 位置 | 现状 |
|------|------|------|
| **TrainingGenerationStack** | `src/common/L2_0_tools/modeling/weights/training_generation.py` | `push_training_generation`；`full`/`delta` 两模式（baseline+相邻差稀疏，`|Δ|>1e-5`）；`quantization_bits=8` int8 对称量化（161MB→40MB；760MB→约190MB/代，余弦0.9998）；`reconstruct_weights(up_to_gen)=baseline+ΣΔ` |
| **CognitiveWeightStack** | `…/weights/cognitive_stack.py` | `push/blend`（weighted_sum / exponential / equal / latest_only）/ `cognitive_gradient()` 世代差度量 |
| **WeightHotSwitcher** | `src/common/L4_0_engines/cognitive/weight_hot_switch.py` + `configs/common/weights/weight_hot_switch.yaml` | `enabled:true`，60s 节流；sources 优先级 `brain_region_experts(P893) → generation(P684 主路径 data/weights/generations/gen_001_system_core_base/shards/) → intelligent_core`；`blend.enabled:true / method:exponential / max_generations:5`；`quality_gate` 探针退化检测（输出≥2条+跨输入区分度≥2，失败回滚旧权重）+ `enable_bias_check:true` |
| **WeightSharder** | `src/common/L4_0_engines/infra/refine/shard.py` | `max_chunk_mb=500`，`chunk_xxxx.nshard + manifest.json(chunk→shape+dtype+hash) + version.txt`，manifest 原子写（tmp→os.replace），空权重守卫 |

### 2.2 gen_chain 实况（P818 §2.3 实查 data/generations/gen_chain.yaml）

```
gen_001  mode=base   shards_dir=gen_001…/shards  shard_count=36
gen_002  mode=delta  base_ref=gen_001  delta_norm=11311.98（稀疏npz，1188文件/1133MB，重建 max-abs-diff=0.016 量化误差）
gen_003  mode=delta  base_ref=gen_002  delta_norm=36.13
gen_004  mode=delta  base_ref=gen_003  delta_norm=29.58
```
**严格单链**：每代 `base_ref` 唯一指向上一代，无分支、无并行种子链。

### 2.3 缺口（诚实三态：现有机制 ≠ 本线目标）

1. **delta 的语义目前是"自研训练产物相邻差"**：P189 里第三方权重是以**整模型当 baseline** push 为世代0（`gen_001_third_party_base_full.pt` 375键），后续 delta 是自研训练在其上的增量。**没有"第三方微调知识本身→MB级 delta 切片"的入库通道**。
2. **第三方知识当前是 GB 级整模型入世代**（Qwen2.5=379MB、DeepSeek=1065MB），不是 MB 级 delta。用户要的 `GB×N→MB×N` 收益尚未实现。
3. **shape 漂移键在 delta 链被剔除**（P818 §3.1，P690 `training_step_p690_mixin.py` L53-54：`if shape mismatch: skip`）——这是本线形状对齐的核心拦路虎（见探查4）。

---

## 三、探查3：统一建模对齐链路现状（进得来 / 对齐得上 / 出得去）

| 环节 | 机制 | 实查结论 |
|------|------|----------|
| **进得来** | GGUFWeightLoader + ArchitectureAdapter | ✅ 290 张量加载 0 失败（P226）；跨家族 Qwen2.5+DeepSeek 融合 423 键前向非NaN（P191 §6.5） |
| **统一表征（出得去）** | P911 unified_latent[B,256] | ✅ 已挂 stage4 fusion；P911_gradient_share_settled：autograd.grad 直测 contra 梯度占比 **0.945 稳定**（末次10步0.944），对比对齐压倒性主导；原65-72%带按梯度范数口径重标定 |
| **标准层容纳** | P226 SelfAssemblingModel + Qwen 权重 | ✅ 标准层 `requires_grad=False` 冻结推理，提取意图/语义向量→四头层注入认知→标准层生成；生产活实例 `self.layers=89.5M` 标准层内嵌（P910_language_dual_readonly），`language_four_head` 118.9M compact 折叠版（P910_motorkeys），`vocab_compact 32k` 折叠落点 |
| **参数扩散（累进使用）** | `parameter_diffusion_engine.py`（356行） | ⚠️ **单源**：把自研语言区 `standard_hidden_states` 经每脑区 `Linear(source_dim→target_dim, bias=False)+sigmoid门控`，以 `MSE(projected,0)×gate` 锚定损失累进；**第三方权重本身不进入这条扩散路径**。种子注入期 `pretrained_inject_tree.inject_language_model_tree_weights()` 有一次性加权融合（`merge_strategy=weighted_fusion_with_breakpoint_fill`，`_param_accumulator` 逐键加权，`_branch_score≈d_model×n_layers×log(size_mb+1)`），但**构建期一次性融合与线上单源累进之间没有桥**（P818 §2.2 明确） |

**链路判断**："进得来"✅、"对齐得上"✅（见探查4）、"统一表征出口"✅（unified_latent 0.945）；**真正的断点在"第三方知识如何进入累进扩散链"**——目前第三方只在构建期被一次性吸收为基底，之后的累进扩散只认自研 standard_hidden_states。本线 delta 切片若建成，正是要补这个桥。

---

## 四、探查4：形状对齐工程量评估（最大风险项）

### 4.1 可直接复用的对齐资产（已验证）

| 资产 | 位置 | 能力 | 验证状态 |
|------|------|------|----------|
| **ArchitectureAdapter** | `src/common/L4_1_models/transformer/architecture_adapter.py`（488行） | 8 策略：`copy / crop / extend / block_map / layer_copy / layer_init / vocab_ext / skip`；`ArchitectureDescriptor.from_gguf`；`migrate_state_dict` **以目标 state_dict 为遍历基准**（修复了源键遍历漏掉新层的 bug） | ✅ 三场景+跨家族 Qwen2.5+DeepSeek+Ministral 融合验证；配置驱动 `gen4_fused_qwen25_deepseek` 已接 `generation_cycle_mixin._load_fused_generation()` |
| **CrossArchitectureProjection** | `src/common/L2_0_tools/seeds/cross_arch_proj.py` | per-`(source_dim,target_dim,param_suffix)` 缓存可训练 `nn.Linear`；source<target 时 `eye_` 补对角+Kaiming 补外维；source>target 时 Kaiming 降维；注册 `_auto_trainables`（不冻结）；numpy 降级=截断/零填充。P843 做过二次投影修复 | ✅ 种子注入路径在用 |
| **growth_shape_contract** | SIOF 配置（P912） | `enabled:true`，4 键 `shape_version` 全 v1 | ✅ 已启用（但无限 tick 未触发 grow） |

### 4.2 已暴露的硬缺口（工程量集中点）

1. **"融合期对齐" vs "累进期剔除"两套语义未桥接**（P818 §3.4）：种子注入期可投影融合，但 delta sidecar 链遇 shape 漂移直接 `skip`（gen_002 note：1747 共有键中 shape_diff=139，含 `language_four_head.0: 8×1024 vs 8×896` 双装配维度漂移，全部剔除不投影）。**本线 delta 切片叠加时必须显式把 cross_arch_proj 投影补齐引入 delta 重建路径**，否则第三方 delta 一旦维度漂移就被静默丢弃。
2. **vocab 不可平均**：embedding 层 vocab 不同（151936 / 248320 / 131072 / vocab_compact 32k），`strict=False` 自然丢弃；需走 `vocab_grower` 或共享投影，**不能直接加权平均**。
3. **delta 切片 ≠ 整模型融合**：现有 ArchitectureAdapter 解决"整模型→目标架构"；本线要的是"第三方微调 delta 切片→叠加到共享基底上"。差异点在于：
   - delta 切片必须自带**源架构指纹 + 目标基底指针 + 对齐元数据**（用哪个投影、alpha、shape_version）；
   - 叠加时要过 cross_arch_proj 把切片投影到共享基底空间，再 `baseline + α·Δ_proj`；
   - 不可投影的键（vocab/SSM/新组件）按 skip/breakpoint_fill 处理并显式登记贡献键数。
4. **SSM 架构限制**：Qwen3.5 的 SSM+融合QKV 层仅约 62% 加载（P191 §6.7，138 键 vs Qwen3 255 键），四头模型需支持 SSM 才能完整利用。
5. **融合认知模糊化已实测**（P191 §6.8）：高冲突模型 KL=10.66、余弦=-0.485，加权平均后熵 +3.29（更"犹豫"）；梯度通路健康（消失率1.3%、浅深梯度比1.042），**delta 叠加后必须配合训练收敛**，不能当静态融合终点。

### 4.3 工程量粗估（三态：仅工程判断，非排期承诺）

| 工作项 | 复用度 | 新增量 | 风险 |
|--------|--------|--------|------|
| delta 切片 manifest 格式（切片+对齐元数据+SHA256+许可证标记） | 高（WeightSharder manifest 原子写可复用） | 中 | 低 |
| delta 重建路径接入 cross_arch_proj 投影补齐 | 低（现链遇漂移即 skip，需改语义） | 中-高 | **高**（动 P690 既有剔除语义，须向后兼容） |
| vocab/embedding 对齐（vocab_grower 或共享投影） | 低 | 中 | 中 |
| weight_hot_switch 增加 third_party_delta 源 | 高（sources 列表+quality_gate 可复用） | 低 | 低 |
| 参数扩散引擎接多源 delta（P818 桥接） | 低（现引擎单源单 source_dim） | 高 | **高**（动训练循环注入点） |
| 世代三查补结构指纹第四查（P883/P912） | 中 | 低 | 低 |

---

## 五、探查5：许可证现状登记

- **实查结果**：`data/models/**/*LICENSE*` Glob = **无随附许可证文件**。项目内 gen_001 note 仅一句"pretrained.enabled 管版权"，无逐模型许可证台账。
- **诚实声明（不编造条款）**：各模型许可证须按官方来源逐字核对后入库，本线不凭印象填条款。待核对清单（按公开发行惯例，具体版本以仓库 LICENSE 原文为准）：
  - Qwen 系列（Qwen2.5 / Qwen3 / Qwen3.5）：Qwen 社区许可（基于 Apache 2.0 的附加条款，注意商用规模/归属要求）；
  - DeepSeek-R1-Distill-Qwen-1.5B：DeepSeek 开源许可（历史 Distill 系列通常为 MIT，**以随模型 LICENSE 原文为准**）；
  - Ministral-3-3B / Mistral 系：Mistral 商业许可或 Apache 2.0（视具体版本）；
  - Gemma 系（embeddinggemma / mmproj-gemma）：Gemma Terms of Use。
- **建议**：本线落地前先建 `data/models/LICENSES/<model>.md` 台账（模型名+许可证全文摘要+商用边界+来源 URL），与 delta manifest 的 `license_tag` 字段联动；`pretrained.enabled` 作为版权闸门保留。

---

## 六、探查6：立项方案（P363 配置驱动）

> 原则：**能走配置不写代码**（P363）；复用 WeightSharder / WeightHotSwitcher / ArchitectureAdapter / cross_arch_proj，不重造轮子；新功能走核心扩展点，不建独立模块/训练器/验证脚本（P145）。

### 6.1 delta 入库格式（切片 + manifest）

```yaml
# configs/weights/third_party_delta/<delta_id>.yaml（新增配置，非新代码）
delta_id: qwen25_cot_r1_deltav1
source_gguf: data/models/llm/qwen_gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
source_arch: {d_model:896, n_layers:24, n_heads:14, num_kv_heads:2, d_ff:4864, vocab_size:151936, head_dim:64}
base_ref: gen_001_system_core_base          # 共享基底指针
align:
  projector: cross_arch_proj                 # 复用 CrossArchitectureProjection
  alpha: 0.3                                 # 叠加权重
  vocab_policy: vocab_grower                 # shared_projection / breakpoint_fill
shard:
  shards_dir: data/weights/third_party_delta/<delta_id>/shards/
  quantization_bits: 8                       # int8 对称（承袭 TrainingGenerationStack）
license_tag: qwen_community_license
sha256: <入库时算>
shape_version: v1                            # 挂 growth_shape_contract
```

### 6.2 世代登记条目（gen_chain.yaml 扩展）

新增 `mode: third_party_delta`：
```yaml
gen_005  mode: third_party_delta  base_ref: gen_001_system_core_base
         delta_ref: qwen25_cot_r1_deltav1  align_ref: <上述 align>
         delta_norm: <入库度量>  contributing_keys: <可投影键数/总键数>
```
与现有 `base / delta` 并存，**base_ref 仍唯一指向共享基底**，不破坏单链主骨架；第三方 delta 作为基底上的"可插拔 sidecar"，可叠加可切换可度量。

### 6.3 加载路径（基底共享 + delta 叠加）

```
共享基底 gen_001_system_core_base（36分片，WeightSharder）
   +  Δ_i  （第三方切片，先 cross_arch_proj 投影到基底空间）
        ──reconstruct──> baseline + Σ α_i·Δ_i,proj  ──推理/训练──> unified_latent 出口（0.945 已达标）
```

### 6.4 路由 / 切换（热切换扩展）

`weight_hot_switch.yaml` sources 增加：
```yaml
sources:
  - brain_region_experts
  - generation
  - third_party_delta      # 新增：第三方切片叠加态（复用 quality_gate 探针退化闸门+bias_check）
  - intelligent_core
```
叠加/切换复用现有 `blend.method=exponential / max_generations=5` 与质量回滚，**不新建切换逻辑**。

### 6.5 与相邻专项衔接点

| 专项 | 关系 |
|------|------|
| P910 bus_contract / unified_optimizer | delta 叠加后的 bus 8-stage 通路与统一优化器 15 参数组沿用 |
| P911 unified_latent | 统一表征出口，第三方 delta 对齐后的表示必须过此契约键 |
| P912 growth_shape_contract | shape_version 纳入 delta manifest；结构增减补世代三查第四查 |
| P914 硬件自适应增长 | 内存水位卡 65%（规则W，31.4GiB 不可扩），delta 叠加态 WS 须过 WholeBrainBudgetPlanner |
| P818 参数扩散桥接 | 本线中期要补"构建期一次性融合→线上单源累进"的桥（多源 source_dim） |
| P191 ArchitectureAdapter / P226 标准层 | 形状对齐与标准层冻结容纳直接复用 |
| P883 世代三查 / P908 SHA256 重复检测 | delta 入库前过 SHA256 铁证 + 无消费确认（规则X） |

---

## 七、候选实施路径（分期，交拍板）

- **Phase A（只读探路后第一步，低风险）**：建 delta manifest schema + `data/models/LICENSES/` 台账；在 `tmp/` 跑概念验证——取一个第三方切片，经 cross_arch_proj 投影到 gen_001 基底，前向非NaN + 贡献键数统计。**不改生产**。
- **Phase B（接入热切换，中风险）**：weight_hot_switch 增 `third_party_delta` 源，复用 quality_gate；实现基底+单切片叠加 reconstruct。
- **Phase C（形状对齐语义桥接，高风险）**：改 P690 delta 重建路径，把 shape 漂移从"直接 skip"升级为"cross_arch_proj 投影补齐 + 显式登记"；vocab 走 vocab_grower。须向后兼容旧 delta 链。
- **Phase D（累进扩散桥接，最高风险）**：parameter_diffusion_engine 从单源扩为多源，第三方 delta 进入训练循环注入点（P818 桥接）。

**建议**：本轮立项只走到 Phase A 的方案确认；Phase B/C/D 各自单独立项，避免一次动 P690+训练循环两处高风险语义。

---

## 八、风险登记

| # | 风险 | 等级 | 缓解 |
|---|------|------|------|
| R1 | delta 链 shape 漂移现被静默剔除（P690），第三方切片可能"入库即丢键" | 高 | Phase C 显式投影补齐+贡献键数登记，可投影键比写进 manifest |
| R2 | vocab 不可平均，embedding 维度对不齐 | 中 | vocab_grower / 共享投影，不直接加权 |
| R3 | 参数扩散引擎单源，第三方知识不进累进链 | 高 | Phase D 单独立项；本线不夹带 |
| R4 | 简单叠加认知模糊化（KL=10.66，熵+3.29） | 中 | delta 叠加后必配训练收敛，不当中静态终点 |
| R5 | SSM（Qwen3.5）仅62%加载 | 中 | 四头支持 SSM 前，该源贡献键数显式打折登记 |
| R6 | 许可证无随附文件，合规缺口 | 中 | Phase A 建 LICENSES 台账 + manifest license_tag 联动 |
| R7 | 内存红线（规则W，65%/31.4GiB 不可扩） | 高 | delta 叠加态 WS 过 BudgetPlanner 卡线；mmap 已实测可复用 |
| R8 | 动 P690 既有剔除语义可能回退已生效机制 | 高 | Phase C 向后兼容旧 delta；不回退 P883/P912 已生效机制 |
| R9 | 世代真增量三查（规则X）：切片哈希异于上代/trainable>0/mtime不冻结 | 中 | delta 入库前过 SHA256 + 无消费确认（P908） |

---

## 九、诚实边界与三态声明

- **已验证（有据）**：GGUF 清单与尺寸、mmap 内存实测、ArchitectureAdapter 跨家族融合、unified_latent 梯度占比 0.945、gen_chain 单链实况、weight_hot_switch 配置、shape_diff=139 剔除机制。
- **缺口（如实登记，未掩盖）**：①第三方知识无 MB 级 delta 切片入库通道（现是 GB 级整模型当基底）；②参数扩散单源、构建期融合与线上累进无桥；③delta 链 shape 漂移被剔除；④无逐模型许可证台账。
- **未做（明确声明）**：本线未跑生产/概念验证探针（留 Phase A）；未估算具体 delta 切片实测体积（依赖实际微调 delta 大小，非整模型 GB 数）；未动任何 src/configs/scripts。
- **不编造**：许可证条款按"以官方 LICENSE 原文为准"登记，未凭印象填充；P913 占用口径与实查有出入，已如实标注。

---

> 本文档为立项探路只读产物。Phase A 经用户拍板后再行实施；实施时另立执行专项并走规则 M/S/U。

---

## 十、Phase A 实施记录（2026-10-29，用户拍板后执行）

> 判据：Phase A 三项（schema 落地 / LICENSES 台账 / tmp 概念验证）全部完成，验证判据 A–E 全 PASS。Phase B/C/D 不启动（单独立项）。

### 10.1 delta manifest schema 落地

- **落点**：`configs/common/weights/third_party_delta.yaml`（沿用 `configs/common/weights/` 现有 11 个 weights 配置模式，P363 配置驱动）。
- **字段表**：

| 字段 | 说明 |
|------|------|
| `delta_id` | 全局唯一，`<model>_<task>_deltav<n>`，入库后不可变 |
| `source_gguf` | 第三方 GGUF 实查路径 |
| `source_arch` | 架构指纹 d_model/n_layers/n_heads/num_kv_heads/d_ff/vocab_size/head_dim/max_seq_len |
| `base_ref` | **唯一引用共享基底**（gen_001_system_core_base），禁止多基底并存（规则X） |
| `align.projector` | 当前固定 `cross_arch_proj`（复用 CrossArchitectureProjection） |
| `align.alpha` | 叠加系数 ∈[0,1]，baseline + α·Δ_proj |
| `align.vocab_policy` | vocab_grower / shared_projection / breakpoint_fill（embedding 不可直接加权） |
| `shard.shards_dir` | 走 WeightSharder（chunk+nshard+manifest.json 原子写） |
| `shard.quantization_bits` | 8=int8 对称（承袭 TrainingGenerationStack），0=不量化 |
| `license_tag` | 对应 data/models/LICENSES.md 条目 |
| `sha256` | 切片内容 SHA256（规则X 删重复铁证） |
| `shape_version` | 复用 growth_shape_contract 契约式版本化（当前 v1） |
| `contributing_keys` | 可投影键数/总键数（SSM/不可投影键显式打折） |
| `status` | registered/active/deprecated（规则V） |

- 内含示例条目 `qwen25_cot_r1_deltav1`（registered 状态，非生产启用）。

### 10.2 LICENSES 台账

- **落点**：`docs/validation/P915_第三方模型许可证台账.md`（规则 U 署名；data/models 被 .gitignore，台账入 docs 方可版本跟踪）。
- **条目数**：10（与实查 GGUF 一一对应）。
- **实查结论（诚实三态）**：data/models 递归盘点，**无任何随附 LICENSE/README/模型卡文件**；台账仅登记公开发行许可名称与核对位置，**具体条款未逐字核对、不编造**，落地前须按"核对位置"补齐（Qwen 社区许可 / DeepSeek 开源许可 / Mistral / Gemma Terms / 天道自研）。`pretrained.enabled` 为既有版权闸门。

### 10.3 tmp 概念验证（入库→叠加→使用闭合）

- **探针**：`tmp/p915_phase_a_probe.py`（一次性，不提交 git）。规则 W 前置查内存 14.14GB > 2GB 放行。
- **真实读取**：Qwen2.5-0.5B GGUF 架构指纹 `block_count=24 / embedding_length=896 / head_count=14 / head_count_kv=2 / feed_forward_length=4864 / context_length=32768`（与 multimodal_weights.yaml gen1 登记一致）；层0 真实张量 shape：attn_q [896,896]、attn_k/v [896,128]（GQA KV投影）、attn_output [896,896]、ffn_gate/up [896,4864]、ffn_down [4864,896]。
- **链路**：模拟基底（d_model=1024，4层28键）→ delta（7键，真实shape张量经 cross_arch_proj 896→1024，7个投影层创建）→ int8 对称量化切片 → manifest(sha256) → 叠加重建 W_recon = W_base + 0.3·Δ_dequant。

| 判据 | 结果 | 实测 |
|------|------|------|
| A 形状对齐（重建==基底） | ✅ PASS | 28键 shape 全对齐 |
| B 可区分（重建vs基底有差异） | ✅ PASS | max diff=0.6869，mean=0.1151 |
| C int8 可还原（相对误差<2%） | ✅ PASS | max rel_err=0.00394（理论上限 1/127≈0.0079） |
| D manifest 完整（sha256+切片可读） | ✅ PASS | sha=3a04030b3cf89fbe |
| E 无 crash | ✅ PASS | 脚本正常跑完 |

- **切片体积**：10.2MB（7键/10.5M参数 int8）。
- **诚实边界**：Q4_K_M 量化块未反量化（真实反量化需 llama.cpp 整模型加载，留 Phase B）；delta 数值为与真实 shape 一致的占位张量，本探针验证"切片→量化→投影→重建"链路闭合，非权重语义正确性。

### 10.4 Phase A 交付物与边界

- **本线文件（规则S）**：新增 `configs/common/weights/third_party_delta.yaml`、`docs/validation/P915_第三方模型许可证台账.md`；更新本文档 + 统一索引登记行。探针 tmp/ 不提交。
- **零生产改动**：未改 src/ 与既有生产配置；schema 文件不被生产加载（Phase B 才接 weight_hot_switch 源）。
- **不回退已生效机制**：SIOF growth_shape_contract / P911 unified_latent 梯度 0.945 / P914 硬件门均未动。
- **遗留（交 Phase B/C/D）**：①Q4 真实反量化经 llama.cpp；②shape 漂移 skip→投影补齐（动 P690，Phase C）；③参数扩散多源桥接（Phase D）；④逐模型许可证原文补齐。

---

## 十一、Phase B 实施记录（2026-10-29，用户拍板后执行）

> 前置条件：WeightHotSwitcher 生产在用（enabled:true，sources=brain_region_experts→generation→intelligent_core，quality_gate 探针退化闸门成熟）+ delta 切片入库链路 Phase A 已闭合。
> **零生产启用**：不改 weight_hot_switch.py 生产代码、不改 weight_hot_switch.yaml 生产 sources；third_party_delta 源仅在 P915 schema 登记为 registered/disabled 态。

### 11.1 增源落点（配置化登记，非生产启用）

- **落点**：`configs/common/weights/third_party_delta.yaml` 新增 `hot_switch:` 段。
- **接入声明**：
  - `enabled: false`（生产开关，false=零启用；异常即回滚零代码改动）
  - `status: registered`（规则V）
  - `source_name: third_party_delta`
  - 源优先级位置（Phase C 启用时插入）：`brain_region_experts → generation(共享基底) → third_party_delta(Δ叠加侧车) → intelligent_core`
  - `base_ref: gen_001_system_core_base`；叠加重建公式 `W_active = W_baseline(generation源 reconstruct) + α·Δ_dequant`
  - blend 复用 CognitiveWeightStack.exponential/max_generations=5；quality_gate 复用 P48-R2 探针退化闸门（on_probe_error=reject）
- **生产 weight_hot_switch.yaml / weight_hot_switch.py 均未动**；Phase C 才写 `_apply_third_party_delta` 分派 + `_source_fingerprint` 分支 + sources 插入。

### 11.2 切换实测（tmp/p915_phase_b_probe.py，一次性不提交）

- 规则W 前置查内存 14.63GB > 2GB 放行。
- 模拟切换语义：当前生产权重=共享基底（d_model=1024，4层28键）→ 热切到 delta 世代（7键，cross_arch_proj 896→1024，7投影层创建）→ 切回基底。

| 判据 | 结果 | 实测 |
|------|------|------|
| J1 切换生效（热切后权重差异可测） | ✅ PASS | max\|W_active-W_base\|=**0.6869**（delta键均值0.4602，与 Phase A 同 seed 一致） |
| J2 无 crash | ✅ PASS | 脚本正常跑完 |
| J3 回归通过（切回基底逐键一致） | ✅ PASS | max\|W_restored-W_base_snapshot\|=**0.0e+00**（现有世代切换零破坏） |
| J4 配置化接入（无硬编码） | ✅ PASS | hot_switch.enabled=false/status=registered/source_name=third_party_delta（yaml 实读验证） |

### 11.3 生产开关状态
- `hot_switch.enabled=False`（registered 态，零生产启用）；生产 weight_hot_switch.yaml sources 仍为 brain_region_experts→generation→intelligent_core，未插入 third_party_delta。
- 回滚方式：删 third_party_delta.yaml 的 hot_switch 段即完全回退（零代码改动）。

### 11.4 Phase B 边界
- **本线文件（规则S）**：更新 third_party_delta.yaml（hot_switch 段）+ 本文档 + 统一索引；探针 tmp/ 不提交。
- **不回退已生效机制**：WeightHotSwitcher 生产 sources/quality_gate/blend 未动；SIOF/unified_latent 0.945/P914 硬件门未动。
- **遗留（Phase C 才做）**：①写 `_apply_third_party_delta`（baseline reconstruct + delta int8 dequant + α 叠加）；②`_source_fingerprint` 增 delta 分支；③生产 sources 插入 third_party_delta（enabled 开关控制）；④Q4 真实反量化。

---

## 十二、Phase C 实施记录（2026-10-30，高风险动生产代码）

> git 回退锚点：**892bc8be**（Phase B HEAD）。高风险控制：enabled 开关默认 false + 单文件 diff 可撤销 + P48-R2 quality_gate 兜底。

### 12.1 生产分派落点（weight_hot_switch.py）

| 改动 | 位置 | 说明 |
|------|------|------|
| `_apply` 分派加分支 | L482-485 | `if source=="third_party_delta": return self._apply_third_party_delta(...)` |
| `_source_fingerprint` delta 分支 | L435-448 | 从 third_party_delta.yaml hot_switch.path 读目录，glob `delta_*.npz` mtime/size 指纹 |
| `_apply_third_party_delta` 新方法 | L688-760 | enabled=false→返回 False（零生产启用）；enabled=true→先 `_apply_generation` reconstruct baseline，再 load delta_*.npz（int8 dequant）+ α·Δ 叠加 |
| `_apply_compatible` 加 `alpha/additive` 参数 | L763-796 | additive=True 时 `target[k].add_(alpha*v)`（α·Δ 叠加到基底，非替换）；默认 additive=False 零回归 |

### 12.2 P690 shape 漂移投影补齐（training_step_p690_mixin.py，核心高风险项）

- **配置开关**：`unified_training.yaml` 读 `p690.shape_projection_align`（默认 false=零回归原 skip 行为；true=shape 不符时 numpy 截断/零填充补齐）。
- **新增静态方法** `_p690_numpy_shape_align(src, target_shape)`：维度数相同但某维度大小不同→大维截断/小维零填充；维度数不同→返回 None（诚实 skip）。
- **merge 循环改造**：L53-54 原 `shape 不符→skip` 改为 `开开关则 numpy 补齐→copy_；失败→仍 skip`；日志加 `形异补齐=N` 计数。
- **vocab 不可平均**：embedding 层词表差异（151936/248320/131072/32k）不走本方法（3Dvs2D/vocab 差异类诚实 skip，走 vocab_policy 三策略后续）。

### 12.3 生产 sources 插入（weight_hot_switch.yaml）

- sources 列表在 generation 后插入 `third_party_delta`；因 `_apply_third_party_delta` 内部查 enabled=false 返回 False，L8 降级继续后续源——**sources 已插入但零生产启用**。

### 12.4 验证结果（tmp/p915_phase_c_probe.py，一次性不提交）

规则 W 前置查内存 14.29GB > 2GB 放行。

| 判据 | 结果 | 实测 |
|------|------|------|
| J1 P690 shape 漂移补齐 | ✅ PASS | 139 键模拟漂移：**补齐 130**（100 键 8×1024→8×896 大维截断 + 30 键 8×896→8×1024 小维零填充）；**skip 9**（3Dvs2D/vocab 差异类，诚实登记） |
| J2a 零生产启用 | ✅ PASS | hot_switch.enabled=False；`_apply_third_party_delta(enabled=false)` 返回 False |
| J2b 热切生效（权重差异可测） | ✅ PASS | max\|W_active−W_base\|=43.46（>0.1，可测；delta 数值范围与 A/B 不同但同口径"可测即过"） |
| J3 回归（切回基底一致） | ✅ PASS | max\|W_restored−W_base\|=0.0e+00 < 1e-8（现有世代切换零破坏） |

### 12.5 生产开关状态
- `hot_switch.enabled=False`（third_party_delta.yaml）；`p690.shape_projection_align` 默认 false（unified_training.yaml）。
- 回滚方式：`git checkout 892bc8be -- src/common/L4_0_engines/cognitive/weight_hot_switch.py src/common/L5_1_system/training_step_p690_mixin.py configs/common/weights/weight_hot_switch.yaml` 单文件 diff 撤销。

### 12.6 Phase C 边界
- **本线文件（规则S）**：weight_hot_switch.py + training_step_p690_mixin.py + weight_hot_switch.yaml + 本文档 + 统一索引；探针 tmp/ 不提交。
- **不回退已生效机制**：WeightHotSwitcher 原 sources 顺序仅插入 third_party_delta（enabled=false 零启用）；`_apply_compatible` 默认 additive=False 零回归；P690 原 skip 行为在 shape_projection_align=false 时零变化。
- **遗留（Phase D 不启动，单独立项）**：①Q4_K_M 真实反量化经 llama.cpp；②vocab_policy 三策略（vocab_grower/shared_projection/breakpoint_fill）落地 embedding 词表差异；③参数扩散多源桥接（第三方 delta 进累进链）；④真实 gen_002 139 键实跑验证（本探针为模拟漂移）。
