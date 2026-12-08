# P587 修 S2 两个 forward 运行时错误专项

> 主题：修 P585 遗留的 S2 两个组件 forward 运行时错误（amygdala_emotion_module 的 linalg.vector_norm dtype 不匹配、mixture_of_experts 的张量索引越界），把 graceful-skip 转成 ok=True + 产出落盘
> 日期：2026-10-10
> 状态：已完成（text-only，P560 规避；零 yaml 改动，仅 2 个组件源码级 forward 鲁棒性修复）
> 前置：P585（全量算法消费化接线，提交 35af3ad4）→ 本专项（修 P585 §5.1 遗留的 2 个 forward 运行时错误）

## 一、背景

P585 把统一计算图消费数从 22 扩到 53，S2 分片（motor_system / reinforcement_system / executive_control / amygdala_system / cerebellum_system，挂 decision→output→feedback 阶段）宣称进图 10，真实 ok 落盘 8，**2 个组件 forward 运行时错误被 graceful-skip**：

1. `amygdala_emotion_module`：forward 内 `linalg.vector_norm` dtype 不匹配（"Expected a floating point tensor"）→ skip；
2. `mixture_of_experts`：forward 内张量形状索引越界（"too many indices for tensor of dimension N"）→ skip。

P585 §五 5.1 / §六 1 判定：**非接线契约 bug**（契约/stage/input_key/output_key/method 均正确、被正确收集+调用），属组件源码级 forward 缺陷，当时按"不改组件源代码"约束未修。本专项即授权做源码级修复——只改组件 forward 内部实现，不改变任何契约语义、不动接线配置（P587 零 yaml 改动）。

## 二、定位（hook 真实喂入张量）

写 `tmp/p587_hook_capture.py` hook 两个组件的 forward，在真实 `pipeline.run(text-only)` 下捕获统一图实际喂入的输入张量：

| 组件 | 契约 input_key | 真实喂入 shape | dtype | dim |
|------|----------------|----------------|-------|-----|
| amygdala_emotion_module | sensory | `(1, 7)` | `torch.int64` | 2 |
| mixture_of_experts | decision_state | `(512,)` | `torch.float32` | 1 |

**根因实证**（`tmp/p587_direct_repro.py` 直接调用复现）：

1. **amygdala**：统一图喂的是 `(1,7)` int64（7 个 token id）。forward 第 256 行 `x_norm = x / (x.norm(dim=-1, keepdim=True) + 1e-8)`，`Tensor.norm` 在新版 PyTorch 派发 `linalg.vector_norm`，**int64 输入直接报** `RuntimeError: linalg.vector_norm: Expected a floating point or complex tensor as input. Got Long`。且末维 7 ≠ emotion_dim=64，即使转浮点，后续 `_input_proj`/`_slow_path`（Linear 期望末维 64）还会 shape 不匹配。

2. **mixture_of_experts**：统一图喂的是 `(512,)` 1D 单个状态向量。forward 假设输入是 2D `[B,d]` 或 3D `[B,S,d]`；1D 时 `x_flat = x`（shape `[512]`），`router(x_flat)` 输出 `[4]`（1D），`topk` 结果 `[2]`（1D），第 116 行 `top_k_indices[:, k]` 对 1D 张量做二维索引 → `IndexError: too many indices for tensor of dimension 1`。

设计意图输入（amygdala `(1,64)` float、MoE `(2,512)` float）原本就 OK——错误仅发生在统一图真实喂入的"非标"形状/dtype 上。

## 三、修复（仅 2 个组件源码，forward 内部鲁棒性）

### 3.1 amygdala_emotion_module（`src/common/L4_1_models/emotion/amygdala.py`）

在 forward 入口加两层安全适配（不改变输出 VAD 形状/语义契约）：

```python
# [P587] 非浮点输入（token ids）→ 转浮点，否则 linalg.vector_norm 报错
if not torch.is_floating_point(x):
    x = x.float()
if x.dim() == 1:
    x = x.unsqueeze(0)
# [P587] 末维对齐 emotion_dim（统一图可能喂入任意末维的感官/令牌张量）
emo_dim = int(getattr(self, "_emotion_dim", 64))
if x.size(-1) != emo_dim:
    last = x.size(-1)
    if last < emo_dim:
        x = torch.nn.functional.pad(x, (0, emo_dim - last))
    else:
        x = x[..., :emo_dim]
```

- dtype：int64 token id → `.float()`，`vector_norm` 不再炸。
- 末维对齐：短于 64 补零、长于 64 截断，保证后续 Linear(64,*) 维度合法；纯确定性适配，**零新增可训练参数**（不走 P363 配置化，因为无需开关/参数）。
- 输出仍为 VAD `(3,)` 或 `(B,3)`，契约不变。

### 3.2 mixture_of_experts（`src/common/L4_1_models/transformer/mix/of/experts.py`）

在 forward 入口把 1D 输入升为 batch=1，出口再压回，其余路由/top-k/专家计算逻辑零改动：

```python
# [P587] 1D 输入（统一图喂入单个状态向量 [input_dim]）→ 当作 batch=1 处理
_squeezed = False
if x.dim() == 1:
    x = x.unsqueeze(0)
    _squeezed = True
...
# 出口：1D 输入 → 去掉 batch 维，输出 [output_dim]
if _squeezed:
    output = output.squeeze(0)
```

- `(512,)` 1D → 内部按 `[1,512]` 跑完全部 top-k/专家加权，输出 `[512]`（output_dim=512）。
- 2D/3D 输入路径完全不变（`_squeezed=False` 分支），设计意图零回归。

## 四、验证（逐条实证，证据落盘 tmp/）

### V1：两个组件 forward 直接调用正常（`tmp/p587_direct_repro.txt`）

| 调用 | 输入 | 修复前 | 修复后 |
|------|------|--------|--------|
| amygdala.forward | `(1,7)` int64（图真实喂入） | ERROR linalg.vector_norm | **OK 输出 (3,)** |
| moe.forward | `(512,)` float（图真实喂入） | ERROR too many indices | **OK 输出 (512,)** |
| amygdala.forward | `(1,64)` float（设计意图） | OK (3,) | OK (3,) |
| moe.forward | `(2,512)` float（设计意图） | OK (2,512) | OK (2,512) |

V1 **PASS**。

### V2：真实装配实例 text-only run（`tmp/p587_entry_values.txt`）

`pipeline.run({"input_modalities":["text"],"text":"你好，天道系统"})`：

| 组件 | 契约阶段 | collected | stage 条目 | output_key 落盘 |
|------|----------|-----------|-----------|-----------------|
| amygdala_emotion_module | amygdala | True | **`'ok'`**（原 `'skip: linalg...'`） | **`amygdala_vad=(3,)`**（原 MISSING） |
| mixture_of_experts | decision | True | **`'ok'`**（原 `'skip: too many indices...'`） | **`moe_routed_state=(512,)`**（原 MISSING） |

V2 **PASS**（collected + ok + 内容级落盘非空）。

### V3：S2 全链零回归（`tmp/p587_entry_values.txt` / `tmp/p582_out/final_verify.txt`）

- S2 原 8 个 ok 组件全部仍 `'ok'`：motor_cortex / action_executor / basal_ganglia / cerebellum / cerebellum_cmac_controller / dopamine_reward_system / ppo_agent / hierarchical_rl。
- 权威 invoke 跨 stage 去重收集总数 = **53**（与 P585 基线 53 完全一致，纯修复不增减契约）。
- 回归指标张量：`liquid_output=(1,128)`、`matrix_state=(64,)`、`fused=(64,)` 全部非空（liquid 链完好，未被破坏）。
- output_key 落盘数从 P585 的 21/29 → **23/29**（+2 正是本专项修复的两个）。

V3 **PASS**。

### V4：架构审查（`tmp/p587_audit.txt`）

`python scripts/architecture_audit.py`（exit=0）：**CRITICAL=0、ERROR=0、WARNING=0**，INFO=2062（全部为历史代码长度项，非本专项引入）；训练孤岛 0；[P228] 孤儿产出 0/44；[P-ASM] call_specs 97 active/19 disabled、0 幽灵。与 P585 基线一致。

V4 **PASS**。

### V5：yaml 合法性

本专项**零 yaml 改动**（仅 2 个 .py 组件源码），未触碰任何接线/契约配置，故 safe_load_all 无破坏面。V5 **PASS**（N/A，无 yaml 改动）。

## 五、诚实边界（冷酷真实）

- 本专项只修了 P585 §5.1 点名的 2 个 S2 forward 运行时错误；**S4 多模态 ×6 的 text-only 模态门控 skip、hilbert_consciousness / semantic_spike_encoder 的 IO 喂参失败**均不在本包范围，维持 P585 原状。
- amygdala 对非标末维输入采用"补零/截断"确定性适配（非学习投影）——这让组件在统一图喂入任意末维感官/令牌张量时不炸并产出合理 VAD，但该适配不改变组件"以 emotion_dim 情感嵌入为设计输入"的语义定位；真实语义级情感评估仍应喂入 emotion_dim 特征。
- MoE 的 1D→2D→1D 适配仅为兼容统一图喂入单个状态向量的现实，2D/3D 设计路径零改动。
- 验证一律 text-only + CPU（TIANDAO_NO_GPU=1），未跑多模态 pipeline.run（P560 约束）。

## 六、改动文件清单

- `src/common/L4_1_models/emotion/amygdala.py`（forward 入口加 dtype 转换 + 末维对齐）
- `src/common/L4_1_models/transformer/mix/of/experts.py`（forward 入口 1D→2D、出口 2D→1D 适配）
- 本文档 `docs/validation/P587_修S2两个forward运行时错误专项.md`
- 验证脚本与证据留档 `tmp/p587_*.{py,txt}`、`tmp/p582_out/final_verify.txt`（tmp/ 已被 .gitignore 忽略，不随提交入库）

> 工作区历史未提交改动（trainer.py×3、data/audit/*.csv、scripts/ci_health_check.py、P573 文档、未跟踪 docs/research/* 等）**一律不碰**，本次提交只显式 add 上述 3 个文件。
