# P693 维度契约 Tier 2 五组件修复——image_decoder / video_decoder / real_time_vision_encoder / optimized_four_head_attention / semantic_spike_encoder 配置化输入适配

> **状态**：已完成（Tier 2 五组件契约缺口修复 + CPU 装配验证 + pytest 656 过 + 审计零新增 + pre-commit Passed）
> **侧别**：系统侧
> **类型**：专项治理
> **作者**：豆包 Doubao · 子智能体 s_000EtPCMLFS
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：已独立复核（CPU 真前向断言 10/10=负控5复现+修复后5有限、pytest 656 passed、config_sync 0/0/0、config_linkage 0 错误、pre-commit 全 Passed、探针同种子两次数字一致）
> **生成日期**：2026-10-13
> **工具来源**：豆包

> 项目根：C:\Users\17880\Desktop\Tiandao-system
> 编号：`scripts/allocate_p_number.py --next` 实测输出 **693**（P692 原语归位已提交占用，如实顺延）。
> 关联：规格书 `tmp/dimension_contract_gaps.csv` + `.md`（P689 裁决接续，15 组件 shape_mismatch 名单 Tier 2 段）、P145（禁独立模块/训练器/补丁脚本）、P363（配置化优先）、P596（module_registry 真源分片）、P691（Tier 1 三组件 feed_contract 模式）、P692（原语归位 primitives.yaml，可读禁改）、规则 Q（诚实与独立判断）、规则 U（文档溯源标注）。

---

## 一、本轮目标

按规格书 Tier 2 序列，修复五个"配置化但未登记 trainable"组件的维度契约缺口：

| # | 组件 | CSV 标脑区 | 缺口类型（规格书） | 修复方向（规格书） |
|---|------|-----------|--------------------|--------------------|
| 9 | image_decoder | unknown | 维度不匹配 | 配置化：latent[B,128] |
| 12 | video_decoder | unknown | 维度不匹配 | 配置化：fused_state[B,256] |
| 14 | real_time_vision_encoder | retina_v1 | 维度不匹配 | 配置化：visual_obs[B,256] |
| 13 | optimized_four_head_attention | thalamic_relay | 维度不匹配 | 配置化：x[B,T,512] |
| 11 | semantic_spike_encoder | unknown（conflict） | 维度不匹配 | 配置化：semantic_vector[B,768] |

硬约束：配置化优先（P363）、零 .py 源码侵入、零电池改动、不碰禁碰清单、CPU 验证（TIANDAO_NO_GPU=1）、真前向断言非只打印。

---

## 二、源码级真相确认（动手前先读，不猜）

### 2.1 核心漂移发现：这 5 组件**没有 brain_regions yaml**

P691 Tier 1 三组件（memory/jepa/vision_localizer）均有对应 `configs/model/brain_regions/*.yaml`，故 feed_contract 加在该 yaml。本轮实读发现 **Tier 2 五组件均无 brain_regions yaml**：

- 全 `configs/model/brain_regions/*.yaml` grep 5 组件类名/module_id（ImageDecoder/VideoDecoder/RealTimeVisionEncoder/OptimizedFourHeadAttention/SemanticSpikeEncoder/image_decoder/...）= **0 命中**。
- `brain_region_loader.load_all_configs()` 按文件名加载含 `component:` 段的 yaml；5 组件无 yaml → **brain_region_loader 不实例化它们**。
- `attention.yaml` 的 component 是 `attention_network`/`AttentionNetwork`（待实现占位），**并非** OptimizedFourHeadAttention。
- registry 脑区字段（association/attention/multimodal_association/wernicke_area）在 brain_regions/ 下**均无同名 yaml**。

**故 P691"加 feed_contract 到 brain_regions yaml"模式对本 5 组件不适用**——无该文件可加。

### 2.2 真实实例化真源 = module_registry 无 default_params → 无参 `cls()` → `__init__` 默认值

P691 教训：电池 `geometry_diagnose.py` 无参 `cls()` 的维度可能非引擎实例化维度（jepa 案：yaml params 覆盖到 128，电池默认 512）。但本轮 5 组件：

- module_registry 分片对 5 组件**均无 default_params**（222 分片 real_time_vision_encoder `default_config:` 为空 null）；
- 无 brain_regions yaml 传 params → **引擎无任何 params 覆盖**；
- 故真实实例化维度 = **`__init__` 默认参数值**，与电池无参 `cls()` 路径一致。

即：本轮**不存在 jepa 式"yaml 覆盖 vs 电池默认"漂移**——电池报的维度就是引擎真实维度。

### 2.3 五组件 forward 真签名（实读源码）与 `__init` 默认

| 组件 | python_path / class（registry 真源） | `__init__` 默认（=引擎真源） | forward 期望 | train_step? |
|------|--------------------------------------|------------------------------|--------------|-------------|
| image_decoder | common.L4_1_models.multimodal.image_decoder.ImageDecoder | latent_dim=128, hidden=512, image_size=64 | `forward(latent)` (B,128)→图(B,3,64,64) | 无（仅 train_loop_consistency_loss） |
| video_decoder | common.L5_2_services.multimodal.decoder.VideoDecoder | state_dim=256, num_frames=8 | `forward(fused_state)` (B,256)→(video(B,8,3,32,32), loss) | 无（loss 仅传 target_frames 时算） |
| real_time_vision_encoder | common.L4_1_models.matrix.variants.multimodal_components.RealTimeVisionEncoder | feature_dim=256, buffer_size=10 | `forward(x)` (B,256)→(B,256) | 有 trainable mixin，无独立 train_step(batch,gs) |
| optimized_four_head_attention | common.L4_1_models.attention.variants.fourhead.OptimizedFourHeadAttention | d_model=512, d_k=64, heads=8 | `forward(x,mask)` 3D (B,seq,512)→(B,seq,512) | 无（仅废弃 train_sensory_step） |
| semantic_spike_encoder | common.L4_1_models.snn.encoding.semantic_spike_encoder.SemanticSpikeEncoder | semantic_dim=768, neuron_count=64, time_steps=16 | `forward(semantic_vector)` (B,768)→spike_probs(64,16) | 无（_tiandao_meta.train_method=forward） |

### 2.4 规格书维度核对结论：**CSV 维度全部属实**

探针实测（B=2，torch.manual_seed(42)）负控报错与 CSV（B=8）逐项对齐，仅批大小不同：

| 组件 | CSV 报错（B=8） | 探针负控（B=2） | 结论 |
|------|-----------------|-----------------|------|
| image_decoder | 8x64 vs 128x512 | 2x64 vs 128x512 | ✓ expand Linear(128→512) |
| video_decoder | 8x65 vs 257x256 | 2x65 vs 257x256 | ✓ cat t_norm[B,1]→[B,65] vs temporal_proj Linear(257→256) |
| real_time_vision_encoder | 8x64 vs 256x256 | 2x64 vs 256x256 | ✓ feature_projection Linear(256→256) |
| optimized_four_head_attention | 8x64 vs 512x512 | 2x64 vs 512x512 | ✓ Q/K/V 投影 Linear(512) |
| semantic_spike_encoder | 8x64 vs 768x64 | 2x64 vs 768x64 | ✓ _semantic_proj Linear(768→64) |

**无维度漂移需硬改**（与 jepa 不同——jepa 是规格书误记，本轮规格书维度正确）。

---

## 三、原语归位 → 契约设计对应表

读 `configs/model/primitives.yaml` mapping 段（P692 已提交，只读）：

| 组件 | 原语 | 变体 | verdict | 对契约设计的影响 |
|------|------|------|---------|------------------|
| image_decoder | fusion_encoding | multimodal_fusion | auto_keyword | 多模态解码器：按 latent→像素 输出侧设计 |
| video_decoder | **unmapped** | — | unmapped（规则表未命中待人工判定） | 无原语族锚点，按源码实义（意识态→帧序列多模态解码器）设计；unmapped 影响已如实标注 |
| real_time_vision_encoder | fusion_encoding | multimodal_fusion | auto_keyword（note：歧义候选 prediction_error） | 视觉编码器：按 visual_obs→特征 设计 |
| optimized_four_head_attention（主条目 line11184） | selection_competition | attention | auto_keyword | 序列注意力：按 3D (B,seq,512) 设计 |
| ├ archive 变体 line4998 | selection_competition | attention | auto_keyword | 同上（归档变体） |
| └ final 变体 line7412 | selection_competition | attention | auto_keyword | 同上（final 变体） |
| semantic_spike_encoder | temporal_spiking | snn | **manual**（note：语义脉冲编码器=时序脉冲编码） | 原 conflict 已人工裁决归 temporal_spiking/snn；契约按脉冲输出侧设计（输入仍为 semantic_vector[B,768]，输出 LIF 脉冲 64×16） |

> four_head 3 个变体条目区分：主条目 `optimized_four_head_attention`（116 分片登记，本轮挂 feed_contract）；`common_L4_1_models_transformer_archive_optimized_four_head_attention`（归档）、`final_optimized_four_head_attention`（final）同归 selection_competition/attention，不在本轮修复面。

---

## 四、修复 diff（改前 → 改后）

> 全部为配置层改动（**4 个 module_registry 分片**），零 .py 源码侵入、零电池改动（P363）。
> **落点修正（诚实）**：因 5 组件无 brain_regions yaml（§2.1），feed_contract 加在其**真实配置归属=module_registry 分片条目**上（仿 P691 声明式契约词汇：forward_expects+expected_dim+direction+has_train_step）。分片加载器仅消费 python_path/class_name/invoke 等已知键，新增 `feed_contract` 被忽略，**运行时行为不变**。
> config_sync.py 经实读（§脚本行 104-118）仅比对 `python_path`/`class_name` 是否在 src 命中，不校验额外键——故加分声明不引入 fixable/missing/conflict（§六实测 0/0/0）。

### 4.1 123_common_L4_1_models_multimodal.yaml（image_decoder + video_decoder）

image_decoder 改后（在 `# [P583 S4 接线]...` 注释与 `status: pending_owner` 之间插入）：
```yaml
  # [P693 维度契约] 诊断电池误喂 [B,64] -> expand Linear(128->512) 报 2x64 vs 128x512；
  # 真实例化=无参 cls()（无 brain_regions yaml 覆盖），__init__ latent_dim=128 即引擎真源。
  # 原语归位 fusion_encoding/multimodal_fusion；forward(latent) 期望 (B,128)->图(B,3,64,64)。
  feed_contract:
    forward_expects: latent        # (B, latent_dim=128)
    expected_dim: 128
    direction: decoder              # 融合潜空间 -> 像素
    has_train_step: false
```
video_decoder 改后（在 `output_key: video_decoder_out` 与 `status: infra_sink` 之间插入）：
```yaml
  feed_contract:
    forward_expects: fused_state   # (B, state_dim=256)
    expected_dim: 256
    direction: decoder              # 意识态 -> 帧序列
    has_train_step: false           # loss 仅在传 target_frames 时计算
```

### 4.2 222_common_L4_1_models_whole_brain_components.yaml（real_time_vision_encoder）

```yaml
  feed_contract:
    forward_expects: visual_obs    # (B, feature_dim=256)
    expected_dim: 256
    direction: encoder              # 视网膜帧 -> 256维特征
    has_train_step: false
```
注释如实记录：本条目 brain_region=retina_v1（123 分片另记 association，**双登记漂移**）；无 brain_regions/retina_v1.yaml 覆盖。

### 4.3 116_common_L4_1_models_attention.yaml（optimized_four_head_attention）

```yaml
  feed_contract:
    forward_expects: x              # (B, seq, d_model=512) 3D 序列
    expected_dim: 512
    rank: 3
    direction: attention            # Q+K+V+I 四头序列注意力
    has_train_step: false
```

### 4.4 086_common_L4_1_models_snn.yaml（semantic_spike_encoder）

```yaml
  feed_contract:
    forward_expects: semantic_vector  # (B, semantic_dim=768)
    expected_dim: 768
    direction: spike_encoder          # 语言语义 -> LIF 脉冲序列
    has_train_step: false             # _tiandao_meta.train_method=forward
```

---

## 五、装配验证数字（CPU，真前向断言）

脚本：`tmp/tier2_truth_probe.py`（CPU，TIANDAO_NO_GPU=1，CUDA_VISIBLE_DEVICES=''，torch.manual_seed(42) 幂等）。
真实例化路径：无参 `cls()`（子模块无 brain_regions yaml/无 default_params，§2.2），与引擎装配一致。

### 5.1 修复前负控复现（电池误喂 [B,64]）

| 组件 | 误喂调用 | 报错证据 |
|------|----------|----------|
| image_decoder | `forward(randn(2,64))` | mat1 and mat2 shapes cannot be multiplied (2x64 and 128x512) |
| video_decoder | `forward(randn(2,64))` | (2x65 and 257x256) |
| real_time_vision_encoder | `forward(randn(2,64))` | (2x64 and 256x256) |
| optimized_four_head_attention | `forward(randn(2,64))` 2D | (2x64 and 512x512) |
| semantic_spike_encoder | `forward(randn(2,64))` | (2x64 and 768x64) |

### 5.2 修复后正确契约前向（有限非 NaN）

| 组件 | 正确契约调用 | 输出形状 | mean | finite |
|------|--------------|----------|------|--------|
| image_decoder | `forward(randn(2,128))` | (2,3,64,64) | 0.08806 | True |
| video_decoder | `forward(randn(2,256))` | (2,8,3,32,32) | 0.50693 | True |
| real_time_vision_encoder | `forward(randn(2,256))` | (2,256) | 0.00000 | True |
| optimized_four_head_attention | `forward(randn(2,4,512))` | (2,4,512) | 0.00000 | True |
| semantic_spike_encoder | `forward(randn(2,768))` | (2,64,16) | 0.40186 | True |

> mean=0.00000 的两项：real_time_vision_encoder 末层 LayerNorm 输出居中、four_head 残差+LayerNorm 输出居中——均为归一化层的正常零均值，**有限非 NaN，非缺陷**。

### 5.3 幂等

同种子（42）探针两次运行输出逐数字一致（0.08806/0.50693/0.0/0.0/0.40186）。

---

## 六、回归门禁数字

| 门禁 | 命令 | 结果 |
|------|------|------|
| pytest 基线 | `pytest tests/perf/test_verify_basic_loss_fix.py tests/test_smoke.py` | **656 passed in 60.61s**（与 P691 基线 656 一致，零失败） |
| config_sync | `python scripts/config_sync.py --ci` | 可自愈 0 / 丢失 0 / 冲突 0，exit 0 ✓ |
| config_linkage | `python scripts/config_linkage_check.py` | **PASS** 错误 0 / 警告 10（存量）/ 信息 20，exit 0 |
| 架构审查 | `python scripts/architecture_audit.py` | 2 WARNING 均为存量 .py 行数（training_engine.py 1031、dashboard.py 1037，本轮未触碰）+ REG-001 存量未注册模块（xpu/hardware，未触碰）；**本轮零新增 WARNING**（改动仅 4 个 YAML 分片） |
| pre-commit | `pre-commit run --files <4 分片>` | Config Linkage Passed / Change Impact Passed（风险低）/ Config Sync Gate Passed；Python 类钩子 Skipped（无 .py）；exit 0 |
| 幂等 | torch.manual_seed(42) 同种子 | 探针两次运行数字一致 |

---

## 七、规格书漂移修正记录（如实）

1. **落点漂移（最主要）**：规格书假设 5 组件各有 brain_regions yaml（仿 P691 加 feed_contract）。实读：**5 组件均无 brain_regions yaml**（grep 0 命中），brain_region_loader 不加载它们。故落点改为其真实配置归属 module_registry 分片，未伪造 brain_regions yaml（伪造会使 boot 新增实例化行为，4/5 无 train_step，违背"运行时行为不变"）。
2. **脑区字段漂移**：规格书 CSV 标 real_time_vision_encoder=retina_v1、optimized_four_head_attention=thalamic_relay。实读 registry：real_time_vision_encoder 在 222 分片记 retina_v1（role=encoder）、123 分片另记 association（**双登记漂移**）；optimized_four_head_attention 记 attention（但 attention.yaml 指向另一占位组件 AttentionNetwork，非本组件）。两处脑区字段均无对应 brain_regions yaml。
3. **维度本身无漂移**：规格书 CSV 的 5 个维度（128/256/256/512/768）经源码 `__init__` 默认 + 探针实测**全部属实**，无需硬改（与 jepa 案的"规格书误记 512 vs 128"不同）。
4. **实例化真源漂移结论**：P691 教训"以 brain_region_loader cls(**params) 为真源"对本 5 组件不适用——它们不经 brain_region_loader；真源 = module_registry 无 default_params → 无参 `cls()` → `__init__` 默认。电池报维度=引擎真维度。

---

## 八、诚实边界（必读）

1. **feed_contract 段是声明式契约文档**：分片加载器不消费该段（仅消费 python_path/class_name/invoke 等）；作用是把"父装配阶段该喂什么键/几维"从源码提升为配置层契约，供电池适配与人工审查对齐。运行时行为不变（与 P691 同性质）。
2. **未让诊断电池真改喂法**：geometry_diagnose.py 仍无参 `cls()` 喂 [B,64]，本轮未改电池（属电池侧改造，P691 已留此面；改电池需读 brain_regions params，本轮不扩面）。本轮"修复"=契约声明化 + 探针实证正确维度可前向有限非 NaN。
3. **4/5 无 train_step**：image_decoder/video_decoder/optimized_four_head_attention/semantic_spike_encoder 无 `train_step(batch, global_step)`（叶/解码/注意力/脉冲编码子模块，由父装配阶段喂前向）；real_time_vision_encoder 有 trainable mixin 但无独立 train_step。故"有限非 NaN"以前向输出断言，非 unified train_step loss。
4. **video_decoder unmapped 原语**：primitives.yaml verdict=unmapped（规则表未命中待人工判定），不影响契约（按源码实义 fused_state→视频帧设计）；已如实标注，未替它强行归族。
5. **未触碰禁碰清单**：train_infer_loop.yaml / train_inference_loop_engine.py / 3 个他线视觉源码 / primitives.yaml / primitive_rules.yaml / assign_primitives.py / P690-P692 文档 / 任何 git status 在途文件——本轮一律未改。pre-commit change-impact 检测到的 train_infer_loop.yaml 与 engine.py 变更属他线在途，不在本次 pathspec。
6. **未补登记 trainable**：5 组件均为 pending_owner/infra_sink/active-invoke 子模块，非统一训练图 trainable 组件；本轮不补 trainable_components 登记（与 Tier 1 仅补 hippocampus 不同——本 5 组件无 train_step，登记无意义）。

---

## 九、改动文件清单（提交 pathspec 限定）

1. `configs/model/module_registry/common/123_common_L4_1_models_multimodal.yaml`（image_decoder + video_decoder）
2. `configs/model/module_registry/common/222_common_L4_1_models_whole_brain_components.yaml`（real_time_vision_encoder）
3. `configs/model/module_registry/common/116_common_L4_1_models_attention.yaml`（optimized_four_head_attention）
4. `configs/model/module_registry/common/086_common_L4_1_models_snn.yaml`（semantic_spike_encoder）
5. `docs/validation/P693_维度契约Tier2五组件修复专项.md`（本文档）

> 统一索引 `docs/validation/_P系列专项文档统一索引.md`（git status M 在途）：登记写工作区**不暂存**，交收口线（规则 M）。
> 临时探针脚本 `tmp/tier2_truth_probe.py` 为 P297 验证阶段产物，留 tmp/ 可复跑，不提交。
