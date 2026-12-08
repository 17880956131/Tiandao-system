# P694 维度契约 Tier 3 七组件必要性分级——叶单元/引擎router已对齐/空图退化兼容层（mind_map）

> **状态**：已完成（Tier 3 七组件源码级必要性分级 + mind_map 空图退化组件侧兼容层 + CPU 装配验证 + pytest 656 过 + 审计零新增 + pre-commit Passed）
> **侧别**：系统侧
> **类型**：专项治理
> **作者**：豆包 Doubao · 子智能体 s_000EVEcAZs2
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：已独立复核（CPU 探针负控 7/7 复现 geometry_report.csv 报错 + 正确契约 7/7 有限非NaN；mind_map 修复前后对照 + 同种子幂等两次一致；pytest 656 passed；架构审查零新增 WARNING；pre-commit 全 Passed）
> **生成日期**：2026-10-13
> **工具来源**：豆包

> 项目根：C:\Users\17880\Desktop\Tiandao-system
> 编号：`scripts/allocate_p_number.py --next` 实测输出 **694**（P693 Tier2 已提交占用，如实顺延）。
> 关联：规格书 `tmp/dimension_contract_gaps.csv` + `.md`（P689 裁决接续，15 组件 shape_mismatch 名单 Tier 3 段）、P145（禁独立模块/训练器/补丁脚本）、P363（配置化优先）、P371（接口变=适配器）、P596（module_registry 真源分片）、P689（7 缺参叶单元裁决）、P691/P693（Tier1/2 feed_contract 模式）、规则 Q（诚实与独立判断）、规则 U（文档溯源标注）。

---

## 一、本轮目标与方法论（先分级再动，盲改电池违反诚实原则）

规格书 Tier 3 序列 7 组件：`lif_neuron_array`、`adaptive_lif_neuron`、`neuro_vae`、`hybrid_vla_system_npu_vla`、`neuro_cross_modal_flow(XFM)`、`knowledge_transfer_engine`、`mind_map_enhanced_fusion`。规格书 §3.2 主方向给的是"电池侧改造 6 个 + 组件侧兼容 1 个"，但本线**不盲信规格书方向**——按规则 Q 与 jepa 教训（以真实引擎消费路径为真源，不猜），先逐个实读源码 + 实跑探针，再判定该不该喂、喂哪边。

**真实电池/管线定位（jepa 教训落地）**：
- 诊断电池 = `scripts/geometry_diagnose.py`（唯一存在；`create_synthetic_batch` 全仓无定义）。其 `try_capture` 按序试方法名 `encode_flat/encode/forward` × 固定单张量候选（`randn(B,64)/(B,128)/(B,80,100)/(B,12288)` 等），**无参 `cls()` 实例化、no_grad、不传 dict/多输入、不调 train_step**。
- 真实引擎数据路径 = `component_io_router.py`（`_detect_expected_input_dim` + pad/crop 对齐）+ `whole_brain_data_buffer.py`（在途禁碰）。**关键发现：诊断电池绕过 router 直喂 [B,64]，而真实引擎经 router 自动 pad/crop 到组件首 Linear 期望维。** 这解释了大量"诊断报错"实为电池假象。

---

## 二、必要性分级判定表（7 行全量，源码+探针实证）

| # | 组件 | 判定 | 证据（文件:行号） | 原语归属 | 负控→正确契约（探针实测） |
|---|------|------|------|----------|--------------------------|
| 1 | lif_neuron_array | **叶单元（不喂电池）** | `lif_neurons.py:40/53` forward(input_spikes) 需 (B,100,T)，无 train_step；父消费=`semantic_spike_encoder.py:101 self._lif=LIFNeuronArray()`；registry `222:1842` submodule/cortical_minicolumn **无 invoke 契约** | temporal_spiking/lif | 负控 (8,64)→`a(8) vs b(100)` ✓复现；正确 (8,100,16) finite=True |
| 2 | adaptive_lif_neuron | **叶单元（不喂电池）** | `lif_neurons.py:95/110` forward(input_spikes) 需 (B,neurons,T)，无 train_step；父消费=`spiking_rnn.py:36/38/222`+`spiking_cnn.py:25/159`+LIFLayer；registry `222:1865` 无 invoke | temporal_spiking/lif | 负控 (8,64)→`a(8) vs b(64)` ✓复现；正确 (8,64,16) finite=True |
| 3 | common_L4_1_models_neuro_vae | **已由引擎 router 对齐（不喂通用诊断电池）** | `neuro/vae.py:21/86` forward(x_voxel[B,32768])，仅 compute_loss 无 train_step；registry `203:23` invoke(forward/fused/association)；`component_io_router.py:617` `_detect_expected_input_dim`→首 Linear=32768 pad/crop | prediction_error/vae | 负控 (8,64)→`8x64 vs 32768x2048` ✓复现；正确 (4,32768) finite=True |
| 4 | hybrid_vla_system_npu_vla | **叶单元/pending_owner（不喂电池）** | `npu_vla.py:102/227` forward(x[B,512])，无 train_step；registry `086:448` submodule/brain_region=neural **status=pending_owner，无 invoke 无父消费** | fusion_encoding/vla | 负控 (8,64)→`8x64 vs 512x256` ✓复现；正确 (8,512)→(8,5) finite=True |
| 5 | common_L4_1_models_neuro_cross_modal_flow(XFM) | **已由引擎 router 对齐（不喂通用诊断电池）** | `flow.py:53/125` forward/encode(z_vis) 仅 compute_flow_loss 无 train_step；registry `203:8` invoke(encode/fused/association)；`router:668` `get_latent_dim`→256 对齐 | fusion_encoding/cross_modal_alignment | 负控 encode(8,64)→`(8x192) vs 384x512` ✓复现；正确 encode(8,256)→(8,256) finite=True |
| 6 | knowledge_transfer_engine | **待确认→已确认（router 对齐，不喂通用电池）** | `universal.py:297/397` forward(x[B,subspace_dim=512])，无 train_step；registry `124:214` invoke(forward/fused/association, active)；**消费链澄清**见 §四 | memory_consolidation/knowledge_transfer | 负控 (8,64)→`8x64 vs 512x1024` ✓复现；正确 (8,512)→(8,512) finite=True |
| 7 | mind_map_enhanced_fusion | **组件侧（空图退化兼容层）** | `fusion.py:96` forward(input_features[B,256]) 需已 seed 图；空图 next_node_id=0 致 `matmul(8,64)@(256,0)` 双错；registry `123:215` invoke(forward/fused/fusion) | fusion_encoding/multimodal_fusion | 负控→`8x64 vs 256x0` ✓复现；修复后空图 (8,64) finite + seeded (8,256) finite + 幂等一致 |

机器可读版：`tmp/tier3_classification.csv`。

---

## 三、判定结论：7 组件中 0 个"真需电池喂"，仅 1 个需组件侧兼容

**根因（诚实结论）**：规格书 §3.2 判这 6 个"需电池侧改造"是**基于修复前快照的推测**。源码+探针实证后，真相是：

1. **7 组件全部无 `train_step(batch, global_step)->TrainStepResult`**（逐个实读 `__init__/forward`），按"真需喂=有独立 train_step 且缺契约"的判据，**无一 qualify**。
2. **lif×2 / hybrid_vla = 叶单元**：神经元/待认领原语，被父 SNN 架构内部消费或 pending_owner，无 invoke 契约，通用单张量 2D 电池表达不了它们的 3D 脉冲/512 维域 → **零触碰，留证**。
3. **neuro_vae / XFM / knowledge_transfer = 真实引擎已由 router 对齐**：registry 已有 invoke(method/input_key/stage)，引擎侧 `_detect_expected_input_dim` 自动 pad/crop 融合特征到组件首 Linear 期望维（32768 / 256 / 512）。诊断电池绕过 router 直喂 [B,64] 的报错是**诊断层假象，非训练/装配路径缺陷** → 零触碰。
4. **唯一真缺陷 = mind_map 空图退化**：其崩溃独立于输入维度（空节点维 0），router 的 pad/crop 救不了；且它是状态化组件（须先 `add_node`），空图即崩是真鲁棒 bug → **加组件侧兼容层**。

---

## 四、消费链漂移澄清（knowledge_transfer_engine，规格书"待确认"项收口）

规格书 §五.2 标 knowledge_transfer_engine "消费链漂移待源码级确认"。本线实读三源澄清：

- `configs/model/brain_regions/knowledge.yaml:3` 实接 `local_knowledge_store`（LocalKnowledgeStore），**非 KnowledgeTransferEngine**——P689 "knowledge→knowledge_transfer_engine" 表述有误。
- B-system `configs/model/cognitive/cognitive_matrix_assembly.yaml:464` 的 `knowledge_transfer` 是 **UniversalSubspace 的 capability 标签**（该条 class_name=UniversalSubspace:465），**非引用 KnowledgeTransferEngine**。
- **真实消费路径 = module_registry 124 分片 invoke**：method=forward、input_key=fused、stage=association、output_key=knowledge_transfer、status=active。引擎经 router 把 fused pad/crop 到 `subspace_dim=512`（探针实测 `c.subspace.subspace_dim=512`）调 `forward(x:Tensor)`。
- CSV 证据行 universal.py:191 的 `forward(inputs: Dict[SubspaceType,Tensor])` 是 **UniversalSubspace.forward（父类），被误植为 KnowledgeTransferEngine 契约**；KnowledgeTransferEngine 自身 forward(universal.py:397) 是简单线性栈 `forward(x:Tensor [B,512])`，**不接 Dict**。

结论：knowledge_transfer_engine 契约已由 registry invoke + router pad 闭环，forward(x:Tensor) 非 Dict，无需电池/组件改动。

---

## 五、唯一代码改动：mind_map 空图退化组件侧兼容层（P371 接口兼容）

**为什么是组件侧而非电池侧**（规格书让判 组件侧/电池侧，本线裁决）：
- 电池侧先 seed `add_node` 属组件专属状态初始化，不该塞进通用诊断电池（破坏其泛化性）；
- router 的 pad/crop 只对齐输入维度，救不了"空节点维 0"的图传播崩溃；
- 组件侧入口降级语义诚实：**空图=尚无知识节点=不应叠加 mind_features=恒等透传输入特征**。

**diff**（`src/common/L4_1_models/multimodal/mind/map/enhanced/fusion.py` forward 入口）：

```python
def forward(self, input_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """前向传播:融合思维导图与输入特征"""
    # [P694 维度契约] 空图退化兼容：未 seed 节点(next_node_id==0)时，active_nodes=(0,embedding_dim)，
    #   下方注意力 matmul(input_features, fused.T) 会因空节点维 0 + 输入维不匹配而崩溃
    #   (matmul (B,d)@(embedding_dim,0))。空图=尚无知识节点，语义上应恒等透传输入特征
    #   (不叠加 mind_features)，使诊断/装配在未 seed 时不崩。已 seed 节点时走下方原图融合语义，行为不变。
    if self.next_node_id == 0:
        empty_fused = torch.zeros(
            0, self.embedding_dim, device=input_features.device,
            dtype=input_features.dtype)
        return input_features, empty_fused

    active_nodes = self.node_embeddings[:self.next_node_id]
    ...（原逻辑不变）
```

**为什么 neuro_vae 不做组件侧兼容**（规格书并列项，本线裁决为"两者都不做"）：voxel_dim=32768 是 fMRI 体素域硬结构，组件侧把 64→32768 投影=伪造体素数据（不诚实）；通用电池加 32768 候选=让每个组件都试一遍 32768 维（无原则）。且真实引擎 router 已 pad/crop 闭环——故 neuro_vae 维持叶单元/已对齐，零改动。

---

## 六、装配验证（CPU，CUDA_VISIBLE_DEVICES='' / TIANDAO_NO_GPU=1）

探针 `tmp/tier3_probe.py`（负控→正确契约对照，真前向断言打印数值）：

| 组件 | 负控（通用 [B,64]，复现 CSV） | 正确契约（修复/对齐后） |
|------|------|------|
| lif_neuron_array | `RuntimeError a(8) vs b(100)` | (8,100,16) finite=True |
| adaptive_lif | `RuntimeError a(8) vs b(64)` | (8,64,16) finite=True |
| neuro_vae | `matmul 8x64 vs 32768x2048` | (4,32768) finite=True |
| XFM | `matmul (8x192) vs 384x512` | encode(8,256)→(8,256) finite=True |
| hybrid_vla | `matmul 8x64 vs 512x256` | (8,512)→(8,5) finite=True |
| knowledge_transfer | `matmul 8x64 vs 512x1024` | (8,512)→(8,512) finite=True |
| mind_map(空图) | `matmul 8x64 vs 256x0`（修复前） | **修复后 (8,64) finite=True, fused=(0,256)** |
| mind_map(seeded) | — | (8,256) finite=True（原路径不变） |
| mind_map(幂等) | — | 同种子 7 两次 forward 输出 `torch.equal=True` |

叶单元（lif×2 / hybrid_vla）与 router 已对齐（neuro_vae / XFM / knowledge_transfer）：**不跑不改**，仅以上探针证明"正确契约可有限前向"作为契约真源留证。

---

## 七、回归与质量门

- **pytest**：`tests/test_smoke.py + tests/perf/test_verify_basic_loss_fix.py` → **656 passed**（55.59s，对齐 P693 基线 656）。
- **架构审查** `scripts/architecture_audit.py`：ERROR 2 + WARNING 3，全部既存（adb_sensor_bridge/xpu_worker_client 注册缺失、training_engine.py 1031 行、dashboard.py 1037 行、train_inference_loop_engine.py O3），**无一涉及 fusion.py → 零新增 WARNING**。
- **config_sync**：本轮**未改任何 registry 分片**（仅 1 个 .py 兼容层），故 `config_sync --ci` N/A；无 brain_regions/registry 写入。
- **py_compile**：fusion.py 改动后 `py_compile` exit=0。
- **pre-commit**：见提交记录（全钩子 Passed）。

---

## 八、诚实边界（必读）

1. **本线零电池代码改动**：geometry_diagnose.py 未改。诊断电池仍直喂 [B,64]，故 `tmp/geometry_report.csv` 对这 7 组件仍会记 shape 报错——这是**通用诊断电池的已知表达力边界**，非训练/装配路径缺陷。本线不伪造"电池已通过"，如实说明。
2. **mind_map 空图透传是降级非增强**：空图时恒等返回输入特征，未做图融合；seeded 后原融合语义完全不变。输出 (8,64) 是电池 [B,64] 的透传（真实引擎 fused 经 router pad 后透传），不虚标表示质量。
3. **"正确契约有限前向"≠"已接入统一训练图"**：7 组件均未登记 trainable_components（无 train_step），探针仅证明契约维度属实、可有限前向，不代表已入统一训练图。
4. **hybrid_vla 仍 pending_owner**：本线不擅自为其补 invoke 接线（待 owner 认领），仅留证。
5. **未跑全量 pytest**（环境长时易中断）：按 P693 同口径跑指定 smoke+basic_loss_fix=656 通过；零在途文件改动，基线不受影响。

---

## 九、改动清单（pathspec 限定）

| 文件 | 改动 |
|------|------|
| `src/common/L4_1_models/multimodal/mind/map/enhanced/fusion.py` | +10 行空图退化兼容（forward 入口 next_node_id==0 恒等透传） |
| `tmp/tier3_classification.csv` | 新增（7 行分级判定表，工作区留证） |
| `tmp/tier3_probe.py` / `tmp/tier3_probe_out*.txt` | 探针与输出（tmp/ 资产，不提交） |
| `docs/validation/P694_维度契约Tier3七组件必要性分级与mind_map空图兼容.md` | 本文档 |

统一索引（`_P系列专项文档统一索引.md`）为他线在途（git status M），**本线不暂存修改**，交收口线。
